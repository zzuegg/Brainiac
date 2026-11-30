package io.github.zzuegg.brainiac.examples;

import io.github.zzuegg.brainiac.io.PretrainedTokenizer;
import io.github.zzuegg.brainiac.llm.Benchmark;
import io.github.zzuegg.brainiac.llm.Generator;
import io.github.zzuegg.brainiac.llm.LanguageModel;
import io.github.zzuegg.brainiac.llm.Llama;
import io.github.zzuegg.brainiac.llm.Qwen35;
import io.github.zzuegg.brainiac.tensor.DType;
import io.github.zzuegg.brainiac.tensor.Device;
import io.github.zzuegg.brainiac.tensor.Tensor;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.function.Function;

/**
 * Measures a language model's speed and knowledge from the command line, in numbers that
 * line up with llama.cpp's tools:
 *
 * <pre>
 * llmbench model.gguf speed [--pp 512] [--tg 128] [--reps 3] [--threads N]
 * llmbench model.gguf knowledge [--mmlu mmlu.jsonl] [--arc arc.jsonl] [--hellaswag hs.jsonl]
 *                               [--limit 300] [--ppl wiki.test.raw] [--ctx 512] [--chunks 40]
 * llmbench model.gguf draft [--draft 3] [--tg 128] [--reps 3] [--prompt text.txt]
 * llmbench model.gguf steps [--draft 4] [--tg 32] [--only n]
 * llmbench - matmuls [--tg 200]
 * llmbench model.gguf sweep [--widths 17408,5120] [--tg 32] [--reps 3]
 * </pre>
 *
 * <p>{@code steps} times the parts of a speculative step, each {@code --tg} times after a
 * 64-token prompt: the model reading 1 to {@code --draft} + 1 tokens at once (and going back),
 * the draft block starting after 1 to {@code --draft} + 1 kept tokens, and one more guess;
 * with {@code --only n} only the model reading {@code n} tokens at once, as a profile of it needs.
 *
 * <p>{@code matmuls} (no model) times products of 1 to 8 rows by ternary matrices of a 27B
 * model's shapes, {@code --tg} times each, in the backend's settings that choose the kernel;
 * the products go through copies of the matrix larger than the GPU's caches together.
 *
 * <p>{@code sweep} (Vulkan) times generation, {@code --tg} tokens the best of {@code --reps},
 * with the one-row packed products of each width in {@code --widths} read by each kernel (four
 * or sixteen columns per invocation) in each number of pieces, the others as tuned.
 *
 * <p>{@code draft} compares greedy generation after a text prompt with and without the
 * model's own draft block ({@link Generator#speculative(int[], int, Generator.Options,
 * Generator.Listener)}, up to {@code --draft} guesses per step): tokens per second of both,
 * how many guesses were kept, and whether both wrote the same tokens.
 *
 * <p>{@code speed} is llama-bench's {@code pp} (one prompt of random tokens, read at once)
 * and {@code tg} (tokens generated one at a time after a one-token prompt), each repeated
 * after a warm-up, as the mean and standard deviation of tokens per second.
 *
 * <p>{@code knowledge} scores multiple-choice benchmarks zero-shot by the log-likelihood of
 * each answer ({@link Benchmark#multipleChoice}, as lm-evaluation-harness does) on a fixed
 * random sample of {@code --limit} questions, and perplexity as llama-perplexity computes it:
 * the text in windows of {@code --ctx} tokens, each scoring the tokens in its second half.
 */
public final class LlmBenchExample {

    private LlmBenchExample() {
    }

    /**
     * Runs the benchmark.
     *
     * @param args the model, {@code speed} or {@code knowledge}, then options
     */
    public static void main(String[] args) {
        if (args.length < 2) {
            System.out.println("Usage: llmbench <model dir or .gguf> speed|knowledge [options]; see the class docs");
            return;
        }
        Path path = Path.of(args[0]);
        String what = args[1];
        String deviceName = "cpu";
        int[] pp = {512};
        int tg = 128;
        int reps = 3;
        int limit = 300;
        int ctx = 512;
        int chunks = 40;
        List<String[]> sets = new ArrayList<>();
        Path ppl = null;
        int draft = 3;
        Path promptFile = null;
        int only = 0;
        int[] widths = {17408};
        for (int i = 2; i < args.length; i++) {
            switch (args[i]) {
                case "--device" -> deviceName = args[++i];
                case "--threads" -> System.setProperty("brainiac.cpu.threads", args[++i]);
                case "--pp" -> pp = java.util.Arrays.stream(args[++i].split(",")).mapToInt(Integer::parseInt).toArray();
                case "--tg" -> tg = Integer.parseInt(args[++i]);
                case "--reps" -> reps = Integer.parseInt(args[++i]);
                case "--limit" -> limit = Integer.parseInt(args[++i]);
                case "--mmlu", "--arc", "--hellaswag" -> sets.add(new String[] {args[i].substring(2), args[++i]});
                case "--ppl" -> ppl = Path.of(args[++i]);
                case "--ctx" -> ctx = Integer.parseInt(args[++i]);
                case "--chunks" -> chunks = Integer.parseInt(args[++i]);
                case "--draft" -> draft = Integer.parseInt(args[++i]);
                case "--prompt" -> promptFile = Path.of(args[++i]);
                case "--only" -> only = Integer.parseInt(args[++i]);
                case "--widths" -> widths = java.util.Arrays.stream(args[++i].split(",")).mapToInt(Integer::parseInt)
                        .toArray();
                default -> throw new IllegalArgumentException("unknown option " + args[i]);
            }
        }
        String want = deviceName.toLowerCase(Locale.ROOT);
        Device device = want.equals("cpu") ? Device.cpu() : Device.available().stream()
                .filter(d -> d.name().toLowerCase(Locale.ROOT).contains(want)).findFirst()
                .orElseThrow(() -> new IllegalArgumentException("no device matches " + want + "; there are " + Device.available()));
        if (what.equals("matmuls")) {
            matmuls(device, tg);
            return;
        }
        long start = System.nanoTime();
        LanguageModel model = Qwen35.reads(path) ? Qwen35.load(path, device)
                : Llama.load(path, device, device.kind() == Device.Kind.GPU ? DType.FLOAT16 : DType.FLOAT32);
        System.out.printf(Locale.ROOT, "%s on %s, %d threads, loaded in %.1f s%n", model, device,
                Integer.getInteger("brainiac.cpu.threads", Runtime.getRuntime().availableProcessors()),
                (System.nanoTime() - start) / 1e9);
        switch (what) {
            case "speed" -> speed(model, pp, tg, reps);
            case "knowledge" -> knowledge(model, path, sets, limit, ppl, ctx, chunks);
            case "draft" -> draft(model, path, draft, tg, reps, promptFile);
            case "steps" -> steps(model, draft, tg, only);
            case "sweep" -> sweep(model, widths, tg, reps);
            default -> throw new IllegalArgumentException("speed, knowledge, draft or steps, not " + what);
        }
    }

    // ---------------------------------------------------------------- speed

    private static void speed(LanguageModel model, int[] pp, int tg, int reps) {
        Random random = new Random(1);
        int vocab = model.vocabSize();
        // warm-up: the JIT compiler and the kernels' first allocations
        prompt(model, randomTokens(random, vocab, 64));
        generate(model, randomTokens(random, vocab, 1)[0], 8);
        System.out.println("| test   |           t/s     |");
        System.out.println("| ------ | ------------------ |");
        for (int n : pp) {
            double[] rates = new double[reps];
            for (int r = 0; r < reps; r++) {
                rates[r] = n / prompt(model, randomTokens(random, vocab, n));
            }
            row("pp" + n, rates);
        }
        double[] rates = new double[reps];
        for (int r = 0; r < reps; r++) {
            rates[r] = tg / generate(model, randomTokens(random, vocab, 1)[0], tg);
        }
        row("tg" + tg, rates);
    }

    /** Seconds to read a prompt at once. */
    private static double prompt(LanguageModel model, int[] ids) {
        LanguageModel.State state = model.newState(1);
        long t0 = System.nanoTime();
        model.next(state, new int[][] {ids}, null).toArray();
        return (System.nanoTime() - t0) / 1e9;
    }

    /** Seconds to generate {@code n} tokens one at a time after a one-token prompt, greedily. */
    private static double generate(LanguageModel model, int first, int n) {
        LanguageModel.State state = model.newState(1);
        float[] logits = model.next(state, new int[][] {{first}}, null).toArray();
        long t0 = System.nanoTime();
        for (int i = 0; i < n; i++) {
            logits = model.next(state, new int[][] {{argmax(logits)}}, null).toArray();
        }
        return (System.nanoTime() - t0) / 1e9;
    }

    private static int[] randomTokens(Random random, int vocab, int n) {
        int[] ids = new int[n];
        for (int i = 0; i < n; i++) {
            ids[i] = random.nextInt(Math.min(vocab, 100_000));   // ordinary tokens, not the special ones at the end
        }
        return ids;
    }

    private static void row(String test, double[] rates) {
        double mean = 0;
        for (double r : rates) {
            mean += r;
        }
        mean /= rates.length;
        double var = 0;
        for (double r : rates) {
            var += (r - mean) * (r - mean);
        }
        double sd = rates.length > 1 ? Math.sqrt(var / (rates.length - 1)) : 0;
        System.out.printf(Locale.ROOT, "| %-6s | %8.2f +- %6.2f |%n", test, mean, sd);
    }

    private static int argmax(float[] x) {
        int best = 0;
        for (int i = 1; i < x.length; i++) {
            if (x[i] > x[best]) {
                best = i;
            }
        }
        return best;
    }

    // ---------------------------------------------------------------- drafting

    private static final String PROMPT = "The history of computing begins long before electronic machines. "
            + "In the seventeenth century, mechanical calculators could add and subtract, and in the nineteenth "
            + "century Charles Babbage designed an engine that could be programmed with punched cards. Explain how "
            + "these ideas led to the modern computer, step by step:";

    private static void draft(LanguageModel model, Path path, int lookahead, int n, int reps, Path promptFile) {
        PretrainedTokenizer tok = PretrainedTokenizer.load(path);
        String text;
        try {
            text = promptFile == null ? PROMPT : Files.readString(promptFile, StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        int[] prompt = tok.encode(text, false);
        Generator generator = new Generator(model, tok);
        Generator.Options o = Generator.Options.greedy(n).withStopTokens(java.util.Set.of());
        // warm-up of both
        generator.generate(new int[][] {prompt}, Generator.Options.greedy(8).withStopTokens(java.util.Set.of()), null);
        generator.speculative(prompt, lookahead, Generator.Options.greedy(8).withStopTokens(java.util.Set.of()), null);
        double[] plain = new double[reps];
        double[] drafted = new double[reps];
        int[] expected = null;
        boolean same = true;
        Generator.Speculation last = null;
        for (int r = 0; r < reps; r++) {
            long t0 = System.nanoTime();
            expected = generator.generate(new int[][] {prompt}, o, null).getFirst().tokens();
            plain[r] = expected.length / ((System.nanoTime() - t0) / 1e9);
            t0 = System.nanoTime();
            last = generator.speculative(prompt, lookahead, o, null);
            drafted[r] = last.output().tokens().length / ((System.nanoTime() - t0) / 1e9);
            same &= java.util.Arrays.equals(expected, last.output().tokens());
        }
        System.out.printf(Locale.ROOT, "prompt of %d tokens, %d generated, up to %d guesses per step%n", prompt.length,
                n, lookahead);
        System.out.println("| test   |           t/s     |");
        System.out.println("| ------ | ------------------ |");
        row("plain", plain);
        row("draft" + lookahead, drafted);
        System.out.printf(Locale.ROOT, "kept %d of %d guesses (%.0f%%), %d model steps for %d tokens; same tokens: %s%n",
                last.accepted(), last.proposed(), 100.0 * last.accepted() / Math.max(1, last.proposed()),
                last.modelSteps(), last.output().tokens().length, same);
        System.out.println("text: " + tok.decode(last.output().tokens(), true).replace('\n', ' '));
    }

    private static void steps(LanguageModel model, int most, int times, int only) {
        if (!(model instanceof io.github.zzuegg.brainiac.llm.SelfDrafting self) || !self.drafts()) {
            throw new IllegalArgumentException("the model has no draft block");
        }
        Random random = new Random(1);
        int vocab = model.vocabSize();
        int[] prompt = randomTokens(random, vocab, 64);
        System.out.println("| part            |   ms  |");
        System.out.println("| --------------- | ----- |");
        if (only > 0) {
            // one size of read only, as a device profile of it needs
            LanguageModel.State state = self.draftingState();
            model.next(state, new int[][] {prompt}, null).toArray();
            int base = state.length();
            long t0 = 0;
            for (int r = -4; r < times; r++) {
                if (r == 0) {
                    t0 = System.nanoTime();
                }
                if (only == 1) {
                    model.next(state, new int[][] {{random.nextInt(vocab)}}, null).toArray();
                } else {
                    model.nextAll(state, new int[][] {randomTokens(random, vocab, only)}).toArray();
                    state = state.truncate(base);
                }
            }
            System.out.printf(Locale.ROOT, "| read %d          | %5.2f |%n", only, (System.nanoTime() - t0) / 1e6 / times);
            state.close();
            return;
        }
        for (int round = 0; round < 2; round++) {   // the first round warms up
            LanguageModel.State state = self.draftingState();
            model.next(state, new int[][] {prompt}, null).toArray();
            long t0 = System.nanoTime();
            for (int r = 0; r < times; r++) {
                model.next(state, new int[][] {{random.nextInt(vocab)}}, null).toArray();
            }
            if (round == 1) {
                System.out.printf(Locale.ROOT, "| read 1          | %5.2f |%n", (System.nanoTime() - t0) / 1e6 / times);
            }
            int base = state.length();
            for (int n = 2; n <= most + 1; n++) {
                t0 = System.nanoTime();
                for (int r = 0; r < times; r++) {
                    model.nextAll(state, new int[][] {randomTokens(random, vocab, n)}).toArray();
                    state = state.truncate(base);
                }
                if (round == 1) {
                    System.out.printf(Locale.ROOT, "| read %d (+back)  | %5.2f |%n", n,
                            (System.nanoTime() - t0) / 1e6 / times);
                }
            }
            state.close();
            // the draft block after a step: reads the step's pairs, then guesses on
            state = self.draftingState();
            model.next(state, new int[][] {prompt}, null).toArray();
            self.draftStart(state, prompt);
            model.next(state, new int[][] {{random.nextInt(vocab)}}, null).toArray();
            self.draftStart(state, new int[] {random.nextInt(vocab)});
            base = state.length();
            for (int n = 2; n <= most + 1; n++) {
                long start = 0;
                long guess = 0;
                for (int r = 0; r < times; r++) {
                    model.nextAll(state, new int[][] {randomTokens(random, vocab, n)}).toArray();
                    long t1 = System.nanoTime();
                    self.draftStart(state, randomTokens(random, vocab, n));
                    long t2 = System.nanoTime();
                    self.draftNext(state, random.nextInt(vocab));
                    long t3 = System.nanoTime();
                    self.draftRewind(state);
                    start += t2 - t1;
                    guess += t3 - t2;
                    state = state.truncate(base);
                }
                if (round == 1) {
                    System.out.printf(Locale.ROOT, "| draft start %d   | %5.2f |%n", n, start / 1e6 / times);
                    System.out.printf(Locale.ROOT, "| draft guess     | %5.2f |%n", guess / 1e6 / times);
                }
            }
            state.close();
        }
    }

    private static void sweep(LanguageModel model, int[] widths, int tg, int reps) {
        Random random = new Random(1);
        int vocab = model.vocabSize();
        System.setProperty("brainiac.vulkan.packedPerWidth", "true");
        generate(model, randomTokens(random, vocab, 1)[0], 8);
        double base = Double.MAX_VALUE;
        for (int r = 0; r < reps; r++) {
            base = Math.min(base, generate(model, randomTokens(random, vocab, 1)[0], tg) / tg * 1e3);
        }
        System.out.printf(Locale.ROOT, "as tuned: %.2f ms per token%n", base);
        int[] pieceCounts = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
        for (int n : widths) {
            System.out.printf(Locale.ROOT, "width %d, ms per token (columns per invocation x pieces):%n", n);
            for (int wide = 0; wide < 2; wide++) {
                StringBuilder line = new StringBuilder(String.format(Locale.ROOT, "  %2d:", wide == 1 ? 16 : 4));
                System.setProperty("brainiac.vulkan.packedWide." + n, Integer.toString(wide));
                for (int pieces : pieceCounts) {
                    System.setProperty("brainiac.vulkan.packedPieces." + n, Integer.toString(pieces));
                    generate(model, randomTokens(random, vocab, 1)[0], 4);
                    double best = Double.MAX_VALUE;
                    for (int r = 0; r < reps; r++) {
                        best = Math.min(best, generate(model, randomTokens(random, vocab, 1)[0], tg) / tg * 1e3);
                    }
                    line.append(String.format(Locale.ROOT, " %d:%.2f", pieces, best));
                }
                System.out.println(line);
            }
            System.clearProperty("brainiac.vulkan.packedWide." + n);
            System.clearProperty("brainiac.vulkan.packedPieces." + n);
        }
    }

    private static void matmuls(Device device, int times) {
        int[][] shapes = {{5120, 17408}, {17408, 5120}, {5120, 10240}, {5120, 6144}, {6144, 5120}, {5120, 12288}};
        // four columns per invocation, or sixteen (for 1, 3 and 4 rows), each from 256 and 512 work groups
        String[][] settings = {{"256", "1000000000", "1000000000"}, {"512", "1000000000", "1000000000"},
                {"256", "0", "0"}, {"512", "0", "0"}};
        System.out.println("microseconds per product; settings: packedGroups/packedCrumbsWide/packedCrumbsWideRows");
        StringBuilder head = new StringBuilder("| k x n         | m |");
        for (String[] s : settings) {
            head.append(String.format(Locale.ROOT, " %-22s |", String.join("/", s)));
        }
        System.out.println(head);
        for (int[] shape : shapes) {
            int k = shape[0];
            int n = shape[1];
            java.util.SplittableRandom r = new java.util.SplittableRandom(k + n);
            byte[] levels = new byte[k * n];
            for (int i = 0; i < levels.length; i++) {
                levels[i] = (byte) r.nextInt(-1, 2);
            }
            float[] scales = new float[k / 128 * n];
            java.util.Arrays.fill(scales, 0.01f);
            // copies enough to pass through 256 MB, so that the weights come from memory as in a
            // model, not from the last-level cache (64 MB on an RX 9070 XT)
            Tensor packed = Tensor.packed(io.github.zzuegg.brainiac.tensor.spi.PackedMatrix.of(levels, scales, k, n, 2,
                    128), Device.cpu());
            int copies = (int) Math.max(2, (256L << 20) / ((long) k * n / 4));
            Tensor[] ws = new Tensor[copies];
            for (int i = 0; i < copies; i++) {
                ws[i] = packed.to(device);
            }
            for (int m = 1; m <= 8; m++) {
                Tensor x = Tensor.uniform(io.github.zzuegg.brainiac.tensor.Shape.of(m, k), -1, 1, r).to(device);
                StringBuilder line = new StringBuilder(String.format(Locale.ROOT, "| %5d x %5d | %d |", k, n, m));
                for (String[] s : settings) {
                    System.setProperty("brainiac.vulkan.packedGroups", s[0]);
                    System.setProperty("brainiac.vulkan.packedCrumbsWide", s[1]);
                    System.setProperty("brainiac.vulkan.packedCrumbsWideRows", s[2]);
                    double best = Double.MAX_VALUE;
                    for (int rep = 0; rep < 3; rep++) {
                        List<Tensor> outs = new ArrayList<>();
                        x.matmul(ws[0]).toArray();
                        long t0 = System.nanoTime();
                        for (int i = 0; i < times; i++) {
                            outs.add(x.matmul(ws[i % copies]));
                        }
                        Tensor.evaluate(outs);
                        outs.getLast().toArray();
                        best = Math.min(best, (System.nanoTime() - t0) / 1e3 / times);
                        outs.forEach(Tensor::release);
                    }
                    line.append(String.format(Locale.ROOT, " %22.1f |", best));
                }
                System.out.println(line);
                x.release();
            }
            for (Tensor w : ws) {
                w.release();
            }
        }
        System.clearProperty("brainiac.vulkan.packedGroups");
    }

    // ---------------------------------------------------------------- knowledge

    private static void knowledge(LanguageModel model, Path path, List<String[]> sets, int limit, Path ppl, int ctx,
            int chunks) {
        PretrainedTokenizer tok = PretrainedTokenizer.load(path);
        Generator generator = new Generator(model, tok);
        for (String[] set : sets) {
            Function<java.util.Map<String, Object>, Benchmark.Example> reader = switch (set[0]) {
                case "mmlu" -> Benchmark::mmlu;
                case "arc" -> Benchmark::arc;
                default -> Benchmark::hellaswag;
            };
            List<Benchmark.Example> all;
            try {
                all = new ArrayList<>(Benchmark.load(Path.of(set[1]), reader));
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
            Collections.shuffle(all, new Random(1234));
            List<Benchmark.Example> sample = all.subList(0, Math.min(limit, all.size()));
            long t0 = System.nanoTime();
            Benchmark.Result r = Benchmark.multipleChoice(generator, sample, List.of());
            System.out.printf(Locale.ROOT,
                    "%-10s acc %.1f%% +- %.1f, acc_norm %.1f%% +- %.1f (%d of %d questions, %.0f s)%n", set[0],
                    100 * r.accuracy(), 100 * r.stderr(), 100 * r.normalizedAccuracy(), 100 * r.normalizedStderr(), r.total(), all.size(), (System.nanoTime() - t0) / 1e9);
        }
        if (ppl != null) {
            perplexity(model, tok, ppl, ctx, chunks);
        }
    }

    /** As llama-perplexity: windows of {@code ctx} tokens, each scoring its second half. */
    private static void perplexity(LanguageModel model, PretrainedTokenizer tok, Path file, int ctx, int chunks) {
        String text;
        try {
            text = Files.readString(file, StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        int[] tokens = tok.encode(text, false);
        int vocab = model.vocabSize();
        int windows = Math.min(chunks, tokens.length / ctx);
        double nll = 0;
        long count = 0;
        long t0 = System.nanoTime();
        for (int w = 0; w < windows; w++) {
            int[] part = java.util.Arrays.copyOfRange(tokens, w * ctx, (w + 1) * ctx);
            float[] logits = model.nextAll(model.newState(1), new int[][] {part}).to(DType.FLOAT32).toArray();
            for (int t = ctx / 2; t < ctx - 1; t++) {
                int row = t * vocab;   // the logits after token t predict token t + 1
                double max = Double.NEGATIVE_INFINITY;
                for (int v = 0; v < vocab; v++) {
                    max = Math.max(max, logits[row + v]);
                }
                double sum = 0;
                for (int v = 0; v < vocab; v++) {
                    sum += Math.exp(logits[row + v] - max);
                }
                nll -= logits[row + part[t + 1]] - max - Math.log(sum);
                count++;
            }
            System.out.printf(Locale.ROOT, "[%d]%.4f ", w + 1, Math.exp(nll / count));
        }
        System.out.printf(Locale.ROOT, "%nperplexity %.4f over %d windows of %d tokens (%d scored, %.0f s)%n",
                Math.exp(nll / count), windows, ctx, count, (System.nanoTime() - t0) / 1e9);
    }
}
