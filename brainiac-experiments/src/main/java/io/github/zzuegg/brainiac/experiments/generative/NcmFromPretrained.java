package io.github.zzuegg.brainiac.experiments.generative;

import io.github.zzuegg.brainiac.autograd.Var;
import io.github.zzuegg.brainiac.experimental.llm.ConceptTokenizer;
import io.github.zzuegg.brainiac.experimental.llm.NextConceptModel;
import io.github.zzuegg.brainiac.experimental.llm.PretrainedConceptTrunk;
import io.github.zzuegg.brainiac.io.PretrainedTokenizer;
import io.github.zzuegg.brainiac.llm.Llama;
import io.github.zzuegg.brainiac.tensor.DType;
import io.github.zzuegg.brainiac.tensor.Device;
import io.github.zzuegg.brainiac.tensor.Tensor;
import io.github.zzuegg.brainiac.train.Optimizer;

import java.io.IOException;
import java.io.PrintStream;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;

/**
 * Next-Concept Modeling started from a pretrained language model: does an autoregressive
 * checkpoint (such as Qwen2.5 0.5B) make a better NCM generator than the same network from
 * random weights?
 *
 * <p>The run: tokenize a text file with the model's own tokenizer and cut it into windows of
 * {@code length} tokens; keep the {@code vocab} most frequent token ids (the rest become one
 * unknown id) so the concept tokenizer stays small; train a {@link ConceptTokenizer}; then
 * train two {@link NextConceptModel} generators on the same batches, one whose trunk is the
 * pretrained model ({@link PretrainedConceptTrunk}) and, with {@code --baseline}, one whose
 * trunk has the same shape but random weights. It prints and appends to
 * {@code <out>/report.txt} the validation loss of both and a few decoded samples.
 *
 * <p>Arguments ({@code --name value}): {@code model} (a Hugging Face model folder, required),
 * {@code text} (a UTF-8 text file, required), {@code out} (default {@code ncm-run}),
 * {@code length} (64), {@code levels} ({@code 4,16,64}), {@code codes} (1024), {@code dim}
 * (32), {@code vocab} (8192), {@code tokenizer-steps} (3000), {@code steps} (3000),
 * {@code batch} (16), {@code lr} (1e-4, the model's own blocks), {@code lr-new} (1e-3, the new
 * input, level and output layers), {@code train-blocks} (true), {@code baseline}
 * (true), {@code dtype} ({@code float32} or {@code bfloat16}), {@code max-chars} (50000000),
 * {@code eval-every} (500), {@code device} ({@code best}, {@code cpu} or {@code gpu}),
 * {@code seed} (1), {@code full-share} (0.5: how often the tokenizer trains on all levels
 * rather than a random prefix), {@code tokenizer-width} (256), {@code trim-every} (10: how
 * many generator steps between handing pooled device memory back, so the pool does not
 * fragment until the device runs out; 0 never). With {@code steps 0} only the tokenizer is
 * trained and measured.
 */
public final class NcmFromPretrained {
    private NcmFromPretrained() {
    }

    /**
     * Turns {@code --name value} pairs into a map.
     *
     * @param args the arguments
     * @return the values by name
     */
    static Map<String, String> parse(String[] args) {
        Map<String, String> out = new HashMap<>();
        for (int i = 0; i < args.length; i++) {
            if (!args[i].startsWith("--")) {
                throw new IllegalArgumentException("expected --name, got " + args[i]);
            }
            String name = args[i].substring(2);
            int eq = name.indexOf('=');
            if (eq >= 0) {
                out.put(name.substring(0, eq), name.substring(eq + 1));
            } else if (i + 1 < args.length && !args[i + 1].startsWith("--")) {
                out.put(name, args[++i]);
            } else {
                out.put(name, "true");
            }
        }
        return out;
    }

    /**
     * A token stream cut into windows, with the model's ids mapped to a compact vocabulary.
     *
     * @param windows the windows in compact ids, {@code [count][length]}
     * @param toModel compact id to model id; the last compact id is "unknown" and maps to -1
     */
    record Corpus(int[][] windows, int[] toModel) {
        int vocabulary() {
            return toModel.length;
        }
    }

    /**
     * Builds the corpus from model token ids.
     *
     * @param ids the token stream
     * @param length the window length
     * @param vocab the compact vocabulary size, the unknown id included
     * @return the corpus
     */
    static Corpus corpus(int[] ids, int length, int vocab) {
        Map<Integer, Integer> counts = new HashMap<>();
        for (int id : ids) {
            counts.merge(id, 1, Integer::sum);
        }
        List<Map.Entry<Integer, Integer>> byCount = new ArrayList<>(counts.entrySet());
        byCount.sort((a, b) -> b.getValue() != a.getValue().intValue() ? b.getValue() - a.getValue()
                : a.getKey() - b.getKey());
        int kept = Math.min(vocab - 1, byCount.size());
        int[] toModel = new int[kept + 1];
        Map<Integer, Integer> toCompact = new HashMap<>();
        for (int i = 0; i < kept; i++) {
            toModel[i] = byCount.get(i).getKey();
            toCompact.put(toModel[i], i);
        }
        toModel[kept] = -1;
        int count = ids.length / length;
        int[][] windows = new int[count][length];
        for (int w = 0; w < count; w++) {
            for (int t = 0; t < length; t++) {
                windows[w][t] = toCompact.getOrDefault(ids[w * length + t], kept);
            }
        }
        return new Corpus(windows, toModel);
    }

    private static int[][] batch(int[][] windows, int from, int to, int n, SplittableRandom r) {
        int[][] out = new int[n][];
        for (int i = 0; i < n; i++) {
            out[i] = windows[from + r.nextInt(to - from)];
        }
        return out;
    }

    private static String text(PretrainedTokenizer tokenizer, Corpus corpus, int[] compact) {
        int[] ids = Arrays.stream(compact).map(c -> corpus.toModel()[c]).filter(id -> id >= 0).toArray();
        return tokenizer.decode(ids).replace("\n", "\\n");
    }

    /**
     * Runs the experiment.
     *
     * @param args see the class description
     */
    public static void main(String[] args) {
        Map<String, String> a = parse(args);
        Path modelDir = Path.of(require(a, "model"));
        Path textFile = Path.of(require(a, "text"));
        Path out = Path.of(a.getOrDefault("out", "ncm-run"));
        int length = Integer.parseInt(a.getOrDefault("length", "64"));
        int[] levels = Arrays.stream(a.getOrDefault("levels", "4,16,64").split(",")).mapToInt(Integer::parseInt)
                .toArray();
        int codes = Integer.parseInt(a.getOrDefault("codes", "1024"));
        int dim = Integer.parseInt(a.getOrDefault("dim", "32"));
        int vocab = Integer.parseInt(a.getOrDefault("vocab", "8192"));
        int tokenizerSteps = Integer.parseInt(a.getOrDefault("tokenizer-steps", "3000"));
        int steps = Integer.parseInt(a.getOrDefault("steps", "3000"));
        int batchSize = Integer.parseInt(a.getOrDefault("batch", "16"));
        float lr = Float.parseFloat(a.getOrDefault("lr", "1e-4"));
        float lrNew = Float.parseFloat(a.getOrDefault("lr-new", "1e-3"));
        boolean trainBlocks = Boolean.parseBoolean(a.getOrDefault("train-blocks", "true"));
        boolean baseline = Boolean.parseBoolean(a.getOrDefault("baseline", "true"));
        DType dtype = a.getOrDefault("dtype", "float32").equals("bfloat16") ? DType.BFLOAT16 : DType.FLOAT32;
        long maxChars = Long.parseLong(a.getOrDefault("max-chars", "50000000"));
        int evalEvery = Integer.parseInt(a.getOrDefault("eval-every", "500"));
        long seed = Long.parseLong(a.getOrDefault("seed", "1"));
        float fullShare = Float.parseFloat(a.getOrDefault("full-share", "0.5"));
        int tokenizerWidth = Integer.parseInt(a.getOrDefault("tokenizer-width", "256"));
        int trimEvery = Integer.parseInt(a.getOrDefault("trim-every", "10"));
        String deviceName = a.getOrDefault("device", "best");
        Device device = deviceName.equals("cpu") ? Device.cpu() : deviceName.equals("gpu") ? Device.gpu() : Device.best();
        Device.setDefault(device);
        try {
            Files.createDirectories(out);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        try (PrintStream report = new PrintStream(Files.newOutputStream(out.resolve("report.txt"),
                java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND), true,
                java.nio.charset.StandardCharsets.UTF_8)) {
            java.util.function.Consumer<String> log = line -> {
                System.out.println(line);
                report.println(line);
            };
            log.accept("== NCM from " + modelDir.getFileName() + " on " + textFile.getFileName() + ", device " + device
                    + ", args " + a);

            PretrainedTokenizer tokenizer = PretrainedTokenizer.load(modelDir);
            String raw = Files.readString(textFile);
            if (raw.length() > maxChars) {
                raw = raw.substring(0, (int) maxChars);
            }
            int[] ids = tokenizer.encode(raw, false);
            Corpus corpus = corpus(ids, length, vocab);
            int count = corpus.windows().length;
            int split = count - Math.max(64, count / 50);
            log.accept(String.format("%,d model tokens, %,d windows of %d (%,d held out), compact vocabulary %d",
                    ids.length, count, length, count - split, corpus.vocabulary()));
            int[][] heldBatch = Arrays.copyOfRange(corpus.windows(), split, Math.min(count, split + 64));

            SplittableRandom r = new SplittableRandom(seed);
            ConceptTokenizer concepts = ConceptTokenizer.of(corpus.vocabulary(), length, levels, codes, dim, tokenizerWidth, 2,
                    4, seed).fullShare(fullShare);
            Optimizer tokOpt = Optimizer.adam(1e-3f);
            long t0 = System.nanoTime();
            for (int s = 1; s <= tokenizerSteps; s++) {
                ConceptTokenizer.Step step = concepts.loss(batch(corpus.windows(), 0, split, batchSize, r), r);
                train(step.loss(), tokOpt, concepts.parameters());
                if (s % 100 == 0) {
                    concepts.restartDeadCodes(batch(corpus.windows(), 0, split, Math.max(batchSize, 64), r));
                }
                if (s % evalEvery == 0 || s == tokenizerSteps) {
                    log.accept(String.format("tokenizer step %d: loss %.3f, held-out accuracy %.3f (coarser levels %.3f), %.0fs",
                            s, step.reconstruction(), concepts.accuracy(heldBatch, levels.length),
                            concepts.accuracy(heldBatch, levels.length - 1), (System.nanoTime() - t0) / 1e9) + memory(device));
                }
            }
            log.accept("tokenizer round trip: " + text(tokenizer, corpus,
                    concepts.decode(concepts.encode(new int[][] {heldBatch[0]}), levels.length)[0]));

            if (steps == 0) {
                return;
            }
            Map<String, NextConceptModel> models = new LinkedHashMap<>();
            Map<String, Optimizer> optimizers = new LinkedHashMap<>();
            Llama pretrained = Llama.load(modelDir, device, dtype);
            PretrainedConceptTrunk trunk = PretrainedConceptTrunk.of(pretrained, concepts, trainBlocks, seed);
            models.put("pretrained", NextConceptModel.pretrained(concepts, trunk, 0, 0.1f));
            // the new layers start from nothing and learn faster than the pretrained blocks
            optimizers.put("pretrained", Optimizer.groups(Optimizer.adamW(lr, 0.01f),
                    Optimizer.Group.of(trunk.newParameters(), Optimizer.adamW(lrNew, 0.01f))));
            if (baseline) {
                Llama random = Llama.random(pretrained.config(), seed, device, dtype);
                PretrainedConceptTrunk randomTrunk = PretrainedConceptTrunk.of(random, concepts, true, seed);
                models.put("random init", NextConceptModel.pretrained(concepts, randomTrunk, 0, 0.1f));
                optimizers.put("random init", Optimizer.groups(Optimizer.adamW(lr, 0.01f),
                        Optimizer.Group.of(randomTrunk.newParameters(), Optimizer.adamW(lrNew, 0.01f))));
            }
            log.accept("models loaded" + memory(device));
            t0 = System.nanoTime();
            for (int s = 1; s <= steps; s++) {
                int[][] x = batch(corpus.windows(), 0, split, batchSize, r);
                for (Map.Entry<String, NextConceptModel> m : models.entrySet()) {
                    train(m.getValue().loss(x, r), optimizers.get(m.getKey()), m.getValue().parameters());
                }
                if (trimEvery > 0 && s % trimEvery == 0) {
                    device.trim();
                }
                if (s % evalEvery == 0 || s == steps) {
                    StringBuilder line = new StringBuilder("generator step " + s + ":");
                    for (Map.Entry<String, NextConceptModel> m : models.entrySet()) {
                        line.append(String.format(" %s val %.3f;", m.getKey(), m.getValue().validationLoss(heldBatch)));
                    }
                    log.accept(line.append(String.format(" %.0fs", (System.nanoTime() - t0) / 1e9)).append(memory(device)).toString());
                }
            }
            for (Map.Entry<String, NextConceptModel> m : models.entrySet()) {
                int[][] samples = m.getValue().sample(4, 0.8f, new SplittableRandom(seed + 7));
                for (int[] smp : samples) {
                    log.accept("sample (" + m.getKey() + "): " + text(tokenizer, corpus, smp));
                }
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /**
     * One optimizer step that frees the step's device memory at once, as the core trainer
     * does: the intermediate values of the forward and backward passes and the parameter
     * values the step replaced. Without it, GPU memory is only returned when the garbage
     * collector happens to run.
     */
    private static void train(Var loss, Optimizer optimizer, List<Var> params) {
        loss.backward();
        List<Tensor> replaced = new ArrayList<>(params.size());
        for (Var p : params) {
            replaced.add(p.value());
        }
        optimizer.step(params);
        loss.release();
        List<Tensor> kept = new ArrayList<>(params.size());
        for (Var p : params) {
            kept.add(p.value());
        }
        Tensor.release(replaced, kept);
    }

    private static String memory(Device device) {
        return device.memory().map(m -> String.format(" [device memory %,d MB in use, peak %,d MB, reserved %,d MB]",
                m.inUse() >> 20, m.peak() >> 20, m.reserved() >> 20)).orElse("");
    }

    private static String require(Map<String, String> a, String name) {
        String v = a.get(name);
        if (v == null) {
            throw new IllegalArgumentException("missing --" + name);
        }
        return v;
    }
}
