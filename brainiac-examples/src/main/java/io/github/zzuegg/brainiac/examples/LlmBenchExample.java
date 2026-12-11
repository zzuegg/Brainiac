package io.github.zzuegg.brainiac.examples;

import io.github.zzuegg.brainiac.io.Json;
import io.github.zzuegg.brainiac.io.PretrainedTokenizer;
import io.github.zzuegg.brainiac.llm.Agent;
import io.github.zzuegg.brainiac.llm.Benchmark;
import io.github.zzuegg.brainiac.llm.FunctionCalling;
import io.github.zzuegg.brainiac.llm.Generator;
import io.github.zzuegg.brainiac.llm.InstructionFollowing;
import io.github.zzuegg.brainiac.llm.LanguageModel;
import io.github.zzuegg.brainiac.llm.Llama;
import io.github.zzuegg.brainiac.llm.Qwen35;
import io.github.zzuegg.brainiac.llm.Qwen4;
import io.github.zzuegg.brainiac.llm.bfcl.MultiTurn;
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
 * llmbench model.gguf draft [--draft 3] [--tg 128] [--reps 3] [--prompt text.txt] [--raw]
 * llmbench model.gguf steps [--draft 4] [--tg 32] [--only n]
 * llmbench - matmuls [--tg 200]
 * llmbench model.gguf sweep [--widths 17408,5120] [--tg 32] [--reps 3]
 * llmbench model.gguf context [--ctx 32768] [--chunk 2048] [--tg 32] [--kv8|--no-kv8] [--reserve n]
 * llmbench model.gguf bfcl --data bfcl-v3-dir [--categories simple,multiple,parallel,parallel_multiple]
 *                          [--limit n] [--max 512] [--think] [--mtp 1] [--show 3] [--out results.jsonl]
 *                          [--template chat.jinja] [--prefix-mb 1280]
 * llmbench model.gguf ifeval --data ifeval_input_data.jsonl [--limit n] [--max 1536] [--think] [--mtp 1]
 *                            [--show 3] [--out results.jsonl]
 * llmbench claude-opus-5-5 bfcl|ifeval --api anthropic [--effort low] [--parallel 8] (same options)
 * </pre>
 *
 * <p>{@code context} reads {@code --ctx} random tokens {@code --chunk} at a time, then
 * generates {@code --tg}: whether a context fits, and how fast it is read and continued. Any
 * mode takes {@code --kv8}, the attention cache in 8 bits ({@code --no-kv8}: full; by default
 * 8 bits for Qwen3.5 on Vulkan), and (Qwen3.5) {@code --reserve n},
 * room for {@code n} positions in the cache from the start.
 *
 * <p>{@code bfcl} scores tool calls on the Berkeley Function Calling Leaderboard's single-turn
 * categories ({@link FunctionCalling}): each question with its functions goes through the
 * model's chat template as {@code tools}, greedily, and the calls the model writes are
 * checked against the possible answers. {@code ifeval} scores following verifiable
 * instructions ({@link InstructionFollowing}) as prompt- and instruction-level accuracy,
 * strict and loose. Both turn thinking off ({@code enable_thinking} false) unless
 * {@code --think}, and with {@code --mtp n} write with the model's own draft block;
 * {@code --template} replaces the model's chat template. With {@code --api anthropic} the
 * first argument is a Claude model, asked through Anthropic's Messages API with the key in
 * {@code ANTHROPIC_API_KEY}, {@code --parallel} requests at a time, at {@code --effort}
 * (thinking cannot be turned off on the newest models; {@code low} is the least of it), with
 * the tools offered natively and checked as the local models' calls are.
 *
 * <p>The categories {@code multi_turn_base}, {@code multi_turn_miss_func},
 * {@code multi_turn_miss_param} and {@code multi_turn_long_context} of {@code bfcl} are
 * agentic ({@link MultiTurn}): the model works BFCL's simulated file system, trading account,
 * travel agency and messengers over several user turns, calling functions and reading their
 * results until it answers without a call, and passes a test when every turn leaves the APIs
 * in the expected state with the expected results seen. They need {@code multi_turn_func_doc}
 * in the data directory; a test stops at its first failed turn.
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

    /**
     * The most megabytes of conversation states a local model's prefix cache keeps ({@code
     * --prefix-mb}): an agent's states fill a GPU's memory otherwise, and running at its limit
     * slows every step. 1280 kept a 16 GB card's agent runs 45% faster than no bound, reusing as much.
     */
    private static long prefixMb = 1280;
    /** draft: the prompt as it is, not as a user's message in the chat template ({@code --raw}). */
    private static boolean rawPrompt;

    private LlmBenchExample() {
    }

    /**
     * Runs the benchmark.
     *
     * @param args the model, {@code speed} or {@code knowledge}, then options
     */
    public static void main(String[] args) {
        if (args.length < 2) {
            System.out.println("Usage: llmbench <model dir or .gguf> speed|knowledge|draft|steps|sweep|bfcl|ifeval [options]; see the class docs");
            return;
        }
        Path path = Path.of(args[0]);
        String what = args[1];
        String deviceName = "cpu";
        int[] pp = {512};
        int tg = 128;
        int reps = 3;
        int limit = -1;
        int ctx = -1;
        int chunks = 40;
        List<String[]> sets = new ArrayList<>();
        Path ppl = null;
        int draft = 3;
        Path promptFile = null;
        int only = 0;
        int[] widths = {17408};
        Path data = null;
        List<String> categories = List.of("simple", "multiple", "parallel", "parallel_multiple");
        int max = -1;
        boolean think = false;
        int mtp = 0;
        int show = 0;
        Path out = null;
        Path template = null;
        Boolean kv8 = null;   // the model's default
        int reserve = 0;
        int chunk = 2048;
        String api = null;
        String effort = "low";
        int parallel = 8;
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
                case "--raw" -> rawPrompt = true;
                case "--prompt" -> promptFile = Path.of(args[++i]);
                case "--only" -> only = Integer.parseInt(args[++i]);
                case "--widths" -> widths = java.util.Arrays.stream(args[++i].split(",")).mapToInt(Integer::parseInt)
                        .toArray();
                case "--data" -> data = Path.of(args[++i]);
                case "--categories" -> categories = List.of(args[++i].split(","));
                case "--max" -> max = Integer.parseInt(args[++i]);
                case "--think" -> think = true;
                case "--mtp" -> mtp = Integer.parseInt(args[++i]);
                case "--show" -> show = Integer.parseInt(args[++i]);
                case "--out" -> out = Path.of(args[++i]);
                case "--template" -> template = Path.of(args[++i]);
                case "--prefix-mb" -> prefixMb = Long.parseLong(args[++i]);
                case "--kv8" -> kv8 = true;
                case "--no-kv8" -> kv8 = false;
                case "--reserve" -> reserve = Integer.parseInt(args[++i]);
                case "--chunk" -> chunk = Integer.parseInt(args[++i]);
                case "--api" -> api = args[++i];
                case "--effort" -> effort = args[++i];
                case "--parallel" -> parallel = Integer.parseInt(args[++i]);
                default -> throw new IllegalArgumentException("unknown option " + args[i]);
            }
        }
        String want = deviceName.toLowerCase(Locale.ROOT);
        Device device = want.equals("cpu") ? Device.cpu() : Device.available().stream()
                .filter(d -> d.name().toLowerCase(Locale.ROOT).contains(want)).findFirst()
                .orElseThrow(() -> new IllegalArgumentException("no device matches " + want + "; there are " + Device.available()));
        if (api != null) {
            if (!api.equals("anthropic")) {
                throw new IllegalArgumentException("--api takes anthropic, not " + api);
            }
            Chat chat = new AnthropicChat(args[0], effort, show, parallel, out);
            switch (what) {
                case "bfcl" -> bfcl(chat, data, categories, limit, max < 0 ? 4096 : max);
                case "ifeval" -> ifeval(chat, data, limit, max < 0 ? 8192 : max);
                default -> throw new IllegalArgumentException("--api runs bfcl or ifeval, not " + what);
            }
            return;
        }
        if (what.equals("matmuls")) {
            matmuls(device, tg);
            return;
        }
        long start = System.nanoTime();
        LanguageModel model = Qwen35.reads(path) ? Qwen35.load(path, device)
                : Qwen4.reads(path) ? Qwen4.load(path, device)
                : Llama.load(path, device, device.kind() == Device.Kind.GPU ? DType.FLOAT16 : DType.FLOAT32);
        if (model instanceof Qwen35 qwen) {
            if (kv8 != null) {
                qwen.quantizeCache(kv8);
            }
            // a context run's reservation holds what it generates after the text too: past it
            // the caches grow, copying themselves while generation is timed
            qwen.reserveContext(what.equals("context") && reserve > 0
                    ? Math.max(reserve, (ctx < 0 ? 32768 : ctx) + tg) : reserve);
        } else if (Boolean.TRUE.equals(kv8) && model instanceof Llama llama) {
            llama.quantizeCache(true);
        }
        System.out.printf(Locale.ROOT, "%s on %s, %d threads, loaded in %.1f s%n", model, device,
                Integer.getInteger("brainiac.cpu.threads", Runtime.getRuntime().availableProcessors()),
                (System.nanoTime() - start) / 1e9);
        switch (what) {
            case "speed" -> speed(model, pp, tg, reps);
            case "knowledge" -> knowledge(model, path, sets, limit < 0 ? 300 : limit, ppl, ctx < 0 ? 512 : ctx, chunks);
            case "draft" -> draft(model, path, draft, tg, reps, promptFile);
            case "steps" -> steps(model, draft, tg, only);
            case "sweep" -> sweep(model, widths, tg, reps);
            case "context" -> context(model, ctx < 0 ? 32768 : ctx, chunk, tg);
            case "bfcl" -> bfcl(new LocalChat(model, path, template, think, mtp, show, out), data, categories, limit,
                    max < 0 ? 512 : max);
            case "ifeval" -> ifeval(new LocalChat(model, path, template, think, mtp, show, out), data, limit, max < 0 ? 1536 : max);
            default -> throw new IllegalArgumentException(
                    "speed, knowledge, draft, steps, sweep, bfcl or ifeval, not " + what);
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

    /**
     * A long context: {@code ctx} random tokens read {@code chunk} at a time, reporting the
     * reading rate as it goes, then {@code tg} tokens generated one at a time after them.
     */
    private static void context(LanguageModel model, int ctx, int chunk, int tg) {
        Random random = new Random(1);
        int vocab = model.vocabSize();
        LanguageModel.State state = model.newState(1);
        float[] logits = null;
        long t0 = System.nanoTime();
        for (int at = 0; at < ctx; at += chunk) {
            long t1 = System.nanoTime();
            int n = Math.min(chunk, ctx - at);
            logits = model.next(state, new int[][] {randomTokens(random, vocab, n)}, null).toArray();
            System.out.printf(Locale.ROOT, "read %d tokens, %.1f t/s for the last %d, %.0f s in all%n", at + n,
                    n / ((System.nanoTime() - t1) / 1e9), n, (System.nanoTime() - t0) / 1e9);
        }
        long t1 = System.nanoTime();
        for (int i = 0; i < tg; i++) {
            logits = model.next(state, new int[][] {{argmax(logits)}}, null).toArray();
        }
        System.out.printf(Locale.ROOT, "then %d tokens generated at %.1f t/s after %d%n", tg,
                tg / ((System.nanoTime() - t1) / 1e9), ctx);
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
        if (!rawPrompt) {
            // as a user's message: a bare text can make the model end its turn at once and then
            // repeat end-of-turn tokens, which the draft block guesses all but trivially
            text = tok.applyChatTemplate(List.of(java.util.Map.of("role", "user", "content", text)), true,
                    java.util.Map.of("enable_thinking", false));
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

    // ---------------------------------------------------------------- agentic

    /** A reply: its text without thinking, and its calls when the model wrote them as such (else null). */
    private record Reply(String text, List<java.util.Map<String, Object>> calls) {
    }

    /** Chat turns, written greedily (local) or by a remote model, and where results go. */
    private abstract static class Chat {
        final int show;
        final int parallel;
        final java.io.PrintWriter out;
        final java.util.concurrent.atomic.AtomicLong tokens = new java.util.concurrent.atomic.AtomicLong();
        final java.util.concurrent.atomic.AtomicLong nanos = new java.util.concurrent.atomic.AtomicLong();

        Chat(int show, int parallel, Path out) {
            this.show = show;
            this.parallel = parallel;
            try {
                this.out = out == null ? null : new java.io.PrintWriter(Files.newBufferedWriter(out, StandardCharsets.UTF_8));
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        }

        /** The model's turn after {@code messages}, offered {@code tools} (null for none). */
        abstract Reply ask(List<java.util.Map<String, Object>> messages, List<java.util.Map<String, Object>> tools,
                int max);

        /** What the model reads, to show. */
        abstract String shown(List<java.util.Map<String, Object>> messages, List<java.util.Map<String, Object>> tools);

        void record(java.util.Map<String, Object> row) {
            if (out != null) {
                out.println(Json.write(row));
                out.flush();
            }
        }

        void close() {
            if (out != null) {
                out.close();
            }
        }

        String rate() {
            return String.format(Locale.ROOT, "%d tokens written, %.1f t/s including prompts", tokens.get(),
                    tokens.get() / Math.max(1e-9, nanos.get() / 1e9) * parallel);
        }

        /** {@code f} of each item, {@code parallel} at a time, in order. */
        <T, R> List<R> each(List<T> items, java.util.function.Function<T, R> f) {
            if (parallel <= 1) {
                return items.stream().map(f).toList();
            }
            try (var pool = java.util.concurrent.Executors.newFixedThreadPool(parallel)) {
                List<java.util.concurrent.Future<R>> futures = items.stream().map(t -> pool.submit(() -> f.apply(t))).toList();
                List<R> results = new ArrayList<>();
                for (var fu : futures) {
                    results.add(fu.get());
                }
                return results;
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException(e);
            } catch (java.util.concurrent.ExecutionException e) {
                throw new IllegalStateException(e.getCause());
            }
        }
    }

    /** A local model through its chat template, with or without thinking and its draft block. */
    private static final class LocalChat extends Chat {
        final PretrainedTokenizer tok;
        final io.github.zzuegg.brainiac.io.ChatTemplate template;
        final Generator generator;
        final java.util.Set<Integer> stops;
        final boolean think;
        final int mtp;

        LocalChat(LanguageModel model, Path path, Path template, boolean think, int mtp, int show, Path out) {
            super(show, 1, out);
            this.tok = PretrainedTokenizer.load(path);
            try {
                this.template = template == null ? null
                        : io.github.zzuegg.brainiac.io.ChatTemplate.of(Files.readString(template, StandardCharsets.UTF_8));
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
            if (template == null && tok.chatTemplate() == null) {
                throw new IllegalArgumentException("the model has no chat template; give one with --template");
            }
            this.generator = new Generator(model, tok);
            this.stops = Generator.stopTokens(path, tok);
            this.think = think;
            this.mtp = mtp;
            if (mtp == 0) {
                // an agent's next step repeats the whole conversation: read only what is new
                generator.cachePrefixes(4, prefixMb << 20);
            }
        }

        @Override
        String shown(List<java.util.Map<String, Object>> messages, List<java.util.Map<String, Object>> tools) {
            return rendered(messages, tools, true);
        }

        @Override
        String rate() {
            io.github.zzuegg.brainiac.llm.PrefixCache cache = generator.prefixCache();
            if (cache == null) {
                return super.rate();
            }
            long reused = cache.reusedTokens();
            long read = cache.computedTokens();
            return super.rate() + String.format(Locale.ROOT, "; prompts: %d tokens taken from the cache, %d read (%.0f%%"
                    + " reused), %d states of %d MB kept; time in templates %.1f s, tokenizing %.1f s, caching the conversation %.1f s,"
                    + " generating %.1f s", reused, read, 100.0 * reused / Math.max(1, reused + read), cache.size(), cache.bytes() >> 20, renderNanos / 1e9,
                    encodeNanos / 1e9, cacheNanos / 1e9, generateNanos / 1e9);
        }

        private String rendered(List<java.util.Map<String, Object>> messages, List<java.util.Map<String, Object>> tools,
                boolean generationPrompt) {
            java.util.Map<String, Object> vars = new java.util.HashMap<>();
            vars.put("enable_thinking", think);
            if (tools != null) {
                vars.put("tools", tools);
            }
            if (template == null) {
                return tok.applyChatTemplate(messages, generationPrompt, vars);
            }
            vars.put("bos_token", tok.bos().isPresent() ? tok.token(tok.bos().getAsInt()) : "");
            vars.put("eos_token", tok.eos().isPresent() ? tok.token(tok.eos().getAsInt()) : "");
            return template.render(messages, generationPrompt, vars);
        }

        /** Where the time of the steps went: templates, tokenizing, caching the conversation, generating. */
        private long renderNanos;
        private long encodeNanos;
        private long cacheNanos;
        private long generateNanos;

        @Override
        Reply ask(List<java.util.Map<String, Object>> messages, List<java.util.Map<String, Object>> tools, int max) {
            long r0 = System.nanoTime();
            String prompt = shown(messages, tools);
            renderNanos += System.nanoTime() - r0;
            Generator.Options o = Generator.Options.greedy(max).withStopTokens(stops);
            long t0 = System.nanoTime();
            if (generator.prefixCache() != null) {
                // cache the conversation without the generation prompt: the next step's prompt
                // continues it, while the template may write this step's answer differently
                long a = System.nanoTime();
                String text = rendered(messages, tools, false);
                long b = System.nanoTime();
                int[] base = generator.encode(text);
                long c = System.nanoTime();
                if (base.length > 0) {
                    generator.prefixCache().prefill(base).state().close();
                }
                renderNanos += b - a;
                encodeNanos += c - b;
                cacheNanos += System.nanoTime() - c;
            }
            long e0 = System.nanoTime();
            int[] ids = generator.encode(prompt);
            long g0 = System.nanoTime();
            encodeNanos += g0 - e0;
            Generator.Output r = mtp > 0 ? generator.speculative(ids, mtp, o, null).output()
                    : generator.generate(new int[][] {ids}, o, null).getFirst();
            generateNanos += System.nanoTime() - g0;
            nanos.addAndGet(System.nanoTime() - t0);
            tokens.addAndGet(r.tokens().length);
            String text = r.text();
            int end = text.lastIndexOf("</think>");
            return new Reply((end >= 0 ? text.substring(end + "</think>".length()) : text).strip(), null);
        }
    }

    /**
     * A Claude model through Anthropic's Messages API (key from {@code ANTHROPIC_API_KEY}), with
     * the tools offered natively (names with {@code .} as {@code _}, as BFCL renames them) and
     * the least thinking each model takes: effort {@code low}.
     */
    private static final class AnthropicChat extends Chat {
        final String model;
        final String key;
        final String effort;
        final java.net.http.HttpClient http = java.net.http.HttpClient.newBuilder()
                .connectTimeout(java.time.Duration.ofSeconds(30)).build();

        AnthropicChat(String model, String effort, int show, int parallel, Path out) {
            super(show, parallel, out);
            this.model = model;
            this.effort = effort;
            this.key = System.getenv("ANTHROPIC_API_KEY");
            if (key == null || key.isBlank()) {
                throw new IllegalArgumentException("set ANTHROPIC_API_KEY for --api anthropic");
            }
        }

        private java.util.Map<String, Object> body(List<java.util.Map<String, Object>> messages,
                List<java.util.Map<String, Object>> tools, int max) {
            java.util.Map<String, Object> body = new java.util.LinkedHashMap<>();
            body.put("model", model);
            body.put("max_tokens", max);
            StringBuilder system = new StringBuilder();
            List<java.util.Map<String, Object>> turns = new ArrayList<>();
            for (java.util.Map<String, Object> m : messages) {
                String role = String.valueOf(m.get("role"));
                String content = m.get("content") == null ? "" : String.valueOf(m.get("content"));
                if (role.equals("system")) {
                    system.append(system.isEmpty() ? "" : "\n\n").append(content);
                    continue;
                }
                // every turn as content blocks: text, the assistant's tool_use and the results' tool_result
                List<Object> blocks = new ArrayList<>();
                if (role.equals("tool")) {
                    java.util.Map<String, Object> r = new java.util.LinkedHashMap<>();
                    r.put("type", "tool_result");
                    r.put("tool_use_id", String.valueOf(m.get("tool_call_id")));
                    r.put("content", content.isEmpty() ? "(empty)" : content);
                    blocks.add(r);
                } else {
                    if (!content.isBlank()) {
                        blocks.add(java.util.Map.of("type", "text", "text", content));
                    }
                    if (m.get("tool_calls") instanceof List<?> calls) {
                        for (Object c : calls) {
                            java.util.Map<String, Object> call = Json.object(c);
                            java.util.Map<String, Object> f = Json.object(call.get("function"));
                            java.util.Map<String, Object> use = new java.util.LinkedHashMap<>();
                            use.put("type", "tool_use");
                            use.put("id", String.valueOf(call.get("id")));
                            use.put("name", String.valueOf(f.get("name")).replaceAll("[^A-Za-z0-9_-]", "_"));
                            use.put("input", keyed(f.get("arguments") == null ? java.util.Map.of() : f.get("arguments")));
                            blocks.add(use);
                        }
                    }
                    if (blocks.isEmpty()) {
                        blocks.add(java.util.Map.of("type", "text", "text", "(empty)"));
                    }
                }
                String apiRole = role.equals("assistant") ? "assistant" : "user";
                if (!turns.isEmpty() && turns.getLast().get("role").equals(apiRole)) {
                    @SuppressWarnings("unchecked")
                    List<Object> last = (List<Object>) turns.getLast().get("content");
                    last.addAll(blocks);
                } else {
                    java.util.Map<String, Object> t = new java.util.LinkedHashMap<>();
                    t.put("role", apiRole);
                    t.put("content", blocks);
                    turns.add(t);
                }
            }
            if (!system.isEmpty()) {
                body.put("system", system.toString());
            }
            body.put("messages", turns);
            if (tools != null) {
                List<java.util.Map<String, Object>> defs = new ArrayList<>();
                for (java.util.Map<String, Object> t : tools) {
                    java.util.Map<String, Object> f = Json.object(t.get("function"));
                    java.util.Map<String, Object> d = new java.util.LinkedHashMap<>();
                    d.put("name", String.valueOf(f.get("name")).replaceAll("[^A-Za-z0-9_-]", "_"));
                    d.put("description", f.get("description"));
                    d.put("input_schema", renamed(f.get("parameters"), null));
                    defs.add(d);
                }
                body.put("tools", defs);
            }
            body.put("output_config", java.util.Map.of("effort", effort));
            return body;
        }

        /** A property name as the API takes it: {@code [a-zA-Z0-9_.-]{1,64}} (BFCL's live functions have others). */
        private static String key(String name) {
            String k = name.replaceAll("[^a-zA-Z0-9_.-]", "_");
            return k.isEmpty() ? "_" : k.length() > 64 ? k.substring(0, 64) : k;
        }

        /**
         * A schema with its property names (at every depth) as {@link #key} makes them,
         * noting in {@code back}, when given, each changed name's original.
         */
        @SuppressWarnings("unchecked")
        private static Object renamed(Object schema, java.util.Map<String, String> back) {
            if (schema instanceof java.util.Map<?, ?> m) {
                java.util.Map<String, Object> out = new java.util.LinkedHashMap<>();
                for (var e : ((java.util.Map<String, Object>) m).entrySet()) {
                    Object value = e.getValue();
                    if (e.getKey().equals("properties") && value instanceof java.util.Map<?, ?> props) {
                        java.util.Map<String, Object> p = new java.util.LinkedHashMap<>();
                        for (var pe : ((java.util.Map<String, Object>) props).entrySet()) {
                            String k = key(pe.getKey());
                            if (back != null && !k.equals(pe.getKey())) {
                                back.put(k, pe.getKey());
                            }
                            p.put(k, renamed(pe.getValue(), back));
                        }
                        out.put("properties", p);
                    } else if (e.getKey().equals("required") && value instanceof List<?> names) {
                        out.put("required", names.stream().map(n -> key(String.valueOf(n))).toList());
                    } else {
                        out.put(e.getKey(), renamed(value, back));
                    }
                }
                return out;
            }
            if (schema instanceof List<?> l) {
                return l.stream().map(x -> renamed(x, back)).toList();
            }
            return schema;
        }

        /** Arguments with their names as {@link #key} makes them, at every depth (calls written earlier). */
        private static Object keyed(Object value) {
            if (value instanceof java.util.Map<?, ?> m) {
                java.util.Map<String, Object> out = new java.util.LinkedHashMap<>();
                m.forEach((k, v) -> out.put(key(String.valueOf(k)), keyed(v)));
                return out;
            }
            if (value instanceof List<?> l) {
                return l.stream().map(AnthropicChat::keyed).toList();
            }
            return value;
        }

        /** Arguments with the names {@link #renamed} changed given back, at every depth. */
        private static Object restored(Object value, java.util.Map<String, String> back) {
            if (value instanceof java.util.Map<?, ?> m) {
                java.util.Map<String, Object> out = new java.util.LinkedHashMap<>();
                m.forEach((k, v) -> out.put(back.getOrDefault(String.valueOf(k), String.valueOf(k)), restored(v, back)));
                return out;
            }
            if (value instanceof List<?> l) {
                return l.stream().map(x -> restored(x, back)).toList();
            }
            return value;
        }

        @Override
        String shown(List<java.util.Map<String, Object>> messages, List<java.util.Map<String, Object>> tools) {
            return Json.write(body(messages, tools, 0));
        }

        @Override
        Reply ask(List<java.util.Map<String, Object>> messages, List<java.util.Map<String, Object>> tools, int max) {
            String json = Json.write(body(messages, tools, max));
            long t0 = System.nanoTime();
            for (int attempt = 0; ; attempt++) {
                java.net.http.HttpRequest request = java.net.http.HttpRequest.newBuilder(
                                java.net.URI.create("https://api.anthropic.com/v1/messages"))
                        .timeout(java.time.Duration.ofMinutes(10))
                        .header("x-api-key", key).header("anthropic-version", "2026-10-21")
                        .header("content-type", "application/json")
                        .POST(java.net.http.HttpRequest.BodyPublishers.ofString(json)).build();
                int status;
                String text;
                try {
                    var response = http.send(request, java.net.http.HttpResponse.BodyHandlers.ofString());
                    status = response.statusCode();
                    text = response.body();
                } catch (IOException e) {
                    status = -1;
                    text = e.toString();
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    throw new IllegalStateException(e);
                }
                if (status == 200) {
                    nanos.addAndGet(System.nanoTime() - t0);
                    java.util.Map<String, String> back = new java.util.HashMap<>();
                    if (tools != null) {
                        for (java.util.Map<String, Object> t : tools) {
                            renamed(Json.object(t.get("function")).get("parameters"), back);
                        }
                    }
                    return reply(Json.object(Json.parse(text)), back);
                }
                boolean retry = status == -1 || status == 429 || status == 529 || status >= 500;
                if (!retry || attempt >= 8) {
                    throw new IllegalStateException("Anthropic API " + status + ": " + text);
                }
                try {
                    Thread.sleep(Math.min(60_000, 2_000L << attempt));
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    throw new IllegalStateException(e);
                }
            }
        }

        private Reply reply(java.util.Map<String, Object> message, java.util.Map<String, String> back) {
            StringBuilder text = new StringBuilder();
            List<java.util.Map<String, Object>> calls = new ArrayList<>();
            for (Object o : Json.array(message.get("content"))) {
                java.util.Map<String, Object> block = Json.object(o);
                switch (String.valueOf(block.get("type"))) {
                    case "text" -> text.append(block.get("text"));
                    case "tool_use" -> {
                        java.util.Map<String, Object> c = new java.util.LinkedHashMap<>();
                        c.put("name", block.get("name"));
                        c.put("arguments", block.get("input") == null ? java.util.Map.of() : restored(block.get("input"), back));
                        calls.add(c);
                    }
                    default -> {
                    }
                }
            }
            if (message.get("usage") instanceof java.util.Map<?, ?> u && u.get("output_tokens") instanceof Number n) {
                tokens.addAndGet(n.longValue());
            }
            return new Reply(text.toString().strip(), calls);
        }
    }

    private static <T> List<T> sample(List<T> all, int limit) {
        if (limit < 0 || limit >= all.size()) {
            return all;
        }
        List<T> copy = new ArrayList<>(all);
        Collections.shuffle(copy, new Random(1234));
        return copy.subList(0, limit);
    }

    private static void bfcl(Chat chat, Path dir, List<String> categories, int limit, int max) {
        if (dir == null) {
            throw new IllegalArgumentException("bfcl needs --data, the directory of BFCL_v3_*.json");
        }
        System.out.println("| category | correct | of | accuracy | seconds |");
        System.out.println("| -------- | ------: | -: | -------: | ------: |");
        double sum = 0;
        for (String category : categories) {
            if (category.startsWith("multi_turn")) {
                sum += multiTurn(chat, dir, category, limit, max);
                continue;
            }
            Path questions = dir.resolve("BFCL_v3_" + category + ".json");
            Path answers = dir.resolve("possible_answer").resolve("BFCL_v3_" + category + ".json");
            List<FunctionCalling.Case> cases;
            try {
                cases = FunctionCalling.load(questions, Files.isRegularFile(answers) ? answers : null);
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
            cases = sample(cases, limit);
            if (chat.show > 0 && !cases.isEmpty()) {
                FunctionCalling.Case c = cases.getFirst();
                System.out.println("--- prompt of " + c.id() + ":\n" + chat.shown(c.messages(), FunctionCalling.tools(c)));
            }
            long t0 = System.nanoTime();
            List<Reply> replies = chat.each(cases, c -> chat.ask(c.messages(), FunctionCalling.tools(c), max));
            int correct = 0;
            for (int i = 0; i < cases.size(); i++) {
                FunctionCalling.Case c = cases.get(i);
                Reply r = replies.get(i);
                List<java.util.Map<String, Object>> calls = r.calls() != null ? r.calls()
                        : Agent.read(r.text(), c.names()).calls();
                FunctionCalling.Verdict v = FunctionCalling.check(c, calls);
                correct += v.correct() ? 1 : 0;
                if (i < chat.show) {
                    System.out.println("--- " + c.id());
                    System.out.println("--- answer: " + r.text() + (r.calls() != null ? " " + Json.write(calls) : ""));
                    System.out.println("--- " + (v.correct() ? "correct" : "wrong: " + v.reason()));
                }
                java.util.Map<String, Object> row = new java.util.LinkedHashMap<>();
                row.put("id", c.id());
                row.put("correct", v.correct());
                row.put("reason", v.reason());
                row.put("answer", r.text());
                if (r.calls() != null) {
                    row.put("calls", calls);
                }
                chat.record(row);
            }
            double acc = 100.0 * correct / Math.max(1, cases.size());
            sum += acc;
            System.out.printf(Locale.ROOT, "| %s | %d | %d | %.1f%% | %.0f |%n", category, correct, cases.size(), acc,
                    (System.nanoTime() - t0) / 1e9);
        }
        System.out.printf(Locale.ROOT, "mean of the categories %.1f%%; %s%n", sum / categories.size(), chat.rate());
        chat.close();
    }

    /**
     * A BFCL multi-turn category: the model works BFCL's simulated APIs over several turns,
     * each checked by the APIs' state and the results it got (see {@link MultiTurn}). A test
     * stops at its first failed turn.
     */
    private static double multiTurn(Chat chat, Path dir, String category, int limit, int max) {
        List<MultiTurn.Case> cases;
        try (var files = Files.list(dir)) {
            Path questions = files.filter(p -> p.getFileName().toString().matches("BFCL_v\\d+_" + category + "\\.json"))
                    .findFirst().orElseThrow(() -> new IllegalArgumentException("no BFCL_v*_" + category + ".json in " + dir));
            cases = MultiTurn.load(questions, dir.resolve("possible_answer").resolve(questions.getFileName()),
                    dir.resolve("multi_turn_func_doc"));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        cases = sample(cases, limit);
        int total = cases.size();
        long t0 = System.nanoTime();
        java.util.concurrent.atomic.AtomicInteger done = new java.util.concurrent.atomic.AtomicInteger();
        List<MultiTurn.Result> results = chat.each(cases, c -> {
            MultiTurn.Result r = MultiTurn.run(c, (messages, tools) -> {
                Reply reply = chat.ask(messages, tools, max);
                java.util.Set<String> names = new java.util.LinkedHashSet<>();
                for (java.util.Map<String, Object> t : tools) {
                    names.add(String.valueOf(Json.object(t.get("function")).get("name")));
                }
                if (reply.calls() != null) {
                    return new MultiTurn.Step(reply.text(), reply.calls());
                }
                Agent.Parsed parsed = Agent.read(reply.text(), names);
                return new MultiTurn.Step(parsed.content(), parsed.calls());
            }, true);
            int n = done.incrementAndGet();
            if (chat.show > 0 && n <= chat.show) {
                System.out.println("--- " + r.id() + ": " + (r.correct() ? "correct" : "wrong: " + r.reason()));
            }
            if (n % 10 == 0) {
                System.err.printf(Locale.ROOT, "%s: %d of %d%n", category, n, total);
            }
            return r;
        });
        int correct = 0;
        long steps = 0;
        for (MultiTurn.Result r : results) {
            correct += r.correct() ? 1 : 0;
            steps += r.steps();
            java.util.Map<String, Object> row = new java.util.LinkedHashMap<>();
            row.put("id", r.id());
            row.put("correct", r.correct());
            row.put("reason", r.reason());
            row.put("turns", r.turns());
            row.put("steps", r.steps());
            List<Object> messages = new ArrayList<>();
            for (java.util.Map<String, Object> m : r.messages()) {
                java.util.Map<String, Object> copy = new java.util.LinkedHashMap<>(m);
                if (copy.get("content") instanceof String text && text.length() > 2000) {
                    copy.put("content", text.substring(0, 2000) + "... (" + text.length() + " characters)");
                }
                messages.add(copy);
            }
            row.put("messages", messages);
            chat.record(row);
        }
        double acc = 100.0 * correct / Math.max(1, cases.size());
        System.out.printf(Locale.ROOT, "| %s | %d | %d | %.1f%% | %.0f |  (%.1f steps a test)%n", category, correct,
                cases.size(), acc, (System.nanoTime() - t0) / 1e9, steps / (double) Math.max(1, cases.size()));
        return acc;
    }

    private static void ifeval(Chat chat, Path file, int limit, int max) {
        if (file == null) {
            throw new IllegalArgumentException("ifeval needs --data, IFEval's input_data.jsonl");
        }
        List<InstructionFollowing.Prompt> prompts;
        try {
            prompts = sample(InstructionFollowing.load(file), limit);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        int promptStrict = 0;
        int promptLoose = 0;
        int instStrict = 0;
        int instLoose = 0;
        int insts = 0;
        long t0 = System.nanoTime();
        java.util.Map<String, int[]> byKind = new java.util.TreeMap<>();
        List<Reply> replies = chat.each(prompts, p -> chat.ask(
                List.of(new java.util.HashMap<>(java.util.Map.of("role", "user", "content", p.prompt()))), null, max));
        for (int j = 0; j < prompts.size(); j++) {
            InstructionFollowing.Prompt p = prompts.get(j);
            String text = replies.get(j).text();
            boolean[] strict = InstructionFollowing.check(p, text, false);
            boolean[] loose = InstructionFollowing.check(p, text, true);
            boolean allStrict = true;
            boolean allLoose = true;
            for (int i = 0; i < strict.length; i++) {
                allStrict &= strict[i];
                allLoose &= loose[i];
                instStrict += strict[i] ? 1 : 0;
                instLoose += loose[i] ? 1 : 0;
                int[] k = byKind.computeIfAbsent(p.instructions().get(i).replaceAll(":.*", ""), x -> new int[2]);
                k[0] += strict[i] ? 1 : 0;
                k[1]++;
            }
            insts += strict.length;
            promptStrict += allStrict ? 1 : 0;
            promptLoose += allLoose ? 1 : 0;
            if (j < chat.show) {
                System.out.println("--- " + p.key() + " " + p.instructions() + ": " + p.prompt());
                System.out.println("--- answer: " + text);
                System.out.println("--- strict " + java.util.Arrays.toString(strict));
            }
            java.util.Map<String, Object> row = new java.util.LinkedHashMap<>();
            row.put("key", p.key());
            row.put("instructions", p.instructions());
            row.put("strict", java.util.stream.IntStream.range(0, strict.length).mapToObj(i -> strict[i]).toList());
            row.put("loose", java.util.stream.IntStream.range(0, loose.length).mapToObj(i -> loose[i]).toList());
            row.put("answer", text);
            chat.record(row);
        }
        int n = Math.max(1, prompts.size());
        System.out.printf(Locale.ROOT, "IFEval, %d prompts, %d instructions, %.0f s%n", prompts.size(), insts,
                (System.nanoTime() - t0) / 1e9);
        System.out.printf(Locale.ROOT, "prompt-level strict %.1f%%, loose %.1f%%; instruction-level strict %.1f%%, loose %.1f%%%n",
                100.0 * promptStrict / n, 100.0 * promptLoose / n, 100.0 * instStrict / Math.max(1, insts),
                100.0 * instLoose / Math.max(1, insts));
        byKind.forEach((k, v) -> System.out.printf(Locale.ROOT, "  %-20s %d/%d%n", k, v[0], v[1]));
        System.out.println(chat.rate());
        chat.close();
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

    /** Positions whose logits perplexity reads at once. */
    private static final int PERPLEXITY_PIECE = 256;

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
            // the first half only gives context; the logits of the second half come back a
            // piece at a time, since all of them at once outgrow the device (4096 x 248K floats)
            LanguageModel.State state = model.newState(1);
            try {
                int from = ctx / 2;
                model.next(state, new int[][] {java.util.Arrays.copyOfRange(part, 0, from)}, null);
                for (int at = from; at < ctx - 1; at += PERPLEXITY_PIECE) {
                    int to = Math.min(ctx - 1, at + PERPLEXITY_PIECE);
                    float[] logits = model.nextAll(state, new int[][] {java.util.Arrays.copyOfRange(part, at, to)})
                            .to(DType.FLOAT32).toArray();
                    for (int t = at; t < to; t++) {
                        int row = (t - at) * vocab;   // the logits after token t predict token t + 1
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
                }
            } finally {
                state.close();
            }
            System.out.printf(Locale.ROOT, "[%d]%.4f ", w + 1, Math.exp(nll / count));
        }
        System.out.printf(Locale.ROOT, "%nperplexity %.4f over %d windows of %d tokens (%d scored, %.0f s)%n",
                Math.exp(nll / count), windows, ctx, count, (System.nanoTime() - t0) / 1e9);
    }
}
