package io.github.zzuegg.brainiac.llm;

import static io.github.zzuegg.brainiac.llm.LlamaTest.resource;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.zzuegg.brainiac.io.Gguf;
import io.github.zzuegg.brainiac.tensor.Device;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.util.Arrays;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Qwen3.5 and Qwen3.5-MoE against tiny random models (qwen35/make_qwen35.py): transformers'
 * logits for the GGUF llama.cpp's converter writes, and for a copy with PrismML's Hadamard
 * rotation folded into every matrix. They cover three gated delta net layers with two value
 * heads per key head, the gated attention layer with partial rotary positions, the joined
 * (dense) and separate (MoE) qkv-gate and beta-alpha matrices, top-2 of 8 experts with a gated
 * shared expert, and the tied output.
 */
class Qwen35Test {

    static final Device DEVICE = LlamaTest.DEVICE;

    /** The model with a full cache, as Transformers keeps it (Vulkan defaults to 8 bits). */
    static Qwen35 full(Qwen35 model) {
        return model.quantizeCache(false);
    }
    static final int[] TOKENS = {3, 17, 42, 5, 9, 60, 1, 33, 33, 12};

    static float[] expected(String file) throws IOException {
        byte[] b = Files.readAllBytes(resource(file.substring(0, file.indexOf('/')) + "/logits.f32"));
        float[] f = new float[b.length / 4];
        ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(f);
        return f;
    }

    @ParameterizedTest
    @ValueSource(strings = {"qwen35/model.gguf", "qwen35/hadamard.gguf", "qwen35moe/model.gguf",
        "qwen35moe/hadamard.gguf"})
    void stepByStepMatchesTransformers(String file) throws IOException {
        float[] expected = expected(file);
        try (Qwen35 model = full(Qwen35.load(resource(file), DEVICE))) {
            int v = model.vocabSize();
            assertEquals(64, v);
            float[] logits = model.nextAll(model.newState(1), new int[][] {TOKENS}).toArray();
            assertArrayEquals(expected, logits, 2e-4f, file);
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"qwen35/model.gguf", "qwen35/hadamard.gguf", "qwen35moe/model.gguf",
        "qwen35moe/hadamard.gguf"})
    void aWholePromptMatchesTransformers(String file) throws IOException {
        float[] expected = expected(file);
        try (Qwen35 model = full(Qwen35.load(resource(file), DEVICE))) {
            int v = model.vocabSize();
            LanguageModel.State state = model.newState(1);
            float[] last = model.next(state, new int[][] {Arrays.copyOf(TOKENS, 6)}, null).toArray();
            assertArrayEquals(Arrays.copyOfRange(expected, 5 * v, 6 * v), last, 2e-4f, "prompt");
            // the rest one at a time, from a copy of the state
            LanguageModel.State copy = state.fork();
            for (int t = 6; t < TOKENS.length; t++) {
                float[] next = model.next(copy, new int[][] {{TOKENS[t]}}, null).toArray();
                assertArrayEquals(Arrays.copyOfRange(expected, t * v, (t + 1) * v), next, 2e-4f, "token " + t);
            }
            assertEquals(6, state.length());
            assertEquals(TOKENS.length, copy.length());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"qwen35/model.gguf", "qwen35/hadamard.gguf", "qwen35moe/model.gguf",
        "qwen35moe/hadamard.gguf"})
    void aWholePassOnTheDeviceMatchesTransformers(String file) throws IOException {
        float[] expected = expected(file);
        try (Qwen35 model = full(Qwen35.load(resource(file), DEVICE, true))) {
            int v = model.vocabSize();
            float[] all = model.nextAll(model.newState(1), new int[][] {TOKENS}).toArray();
            assertArrayEquals(expected, all, 2e-4f, "all at once");
            LanguageModel.State state = model.newState(1);
            float[] last = model.next(state, new int[][] {Arrays.copyOf(TOKENS, 6)}, null).toArray();
            assertArrayEquals(Arrays.copyOfRange(expected, 5 * v, 6 * v), last, 2e-4f, "prompt");
            LanguageModel.State copy = state.fork();
            for (int t = 6; t < TOKENS.length; t++) {
                float[] next = model.next(copy, new int[][] {{TOKENS[t]}}, null).toArray();
                assertArrayEquals(Arrays.copyOfRange(expected, t * v, (t + 1) * v), next, 2e-4f, "token " + t);
            }
            // the fork left the original where it was
            float[] again = model.next(state, new int[][] {{TOKENS[6]}}, null).toArray();
            assertArrayEquals(Arrays.copyOfRange(expected, 6 * v, 7 * v), again, 2e-4f, "original");
        }
    }

    @ParameterizedTest
    @ValueSource(ints = {0, 2})
    void expertsOnCpuMatchesTransformers(int gpuExpertLayers) throws IOException {
        for (String file : new String[] {"qwen35moe/model.gguf", "qwen35moe/hadamard.gguf"}) {
            float[] expected = expected(file);
            try (Qwen35 model = full(Qwen35.loadExpertsOnCpu(resource(file), DEVICE, gpuExpertLayers))) {
                int v = model.vocabSize();
                float[] all = model.nextAll(model.newState(1), new int[][] {TOKENS}).toArray();
                assertArrayEquals(expected, all, 2e-4f, file + " gpuExpertLayers=" + gpuExpertLayers + " all");
                LanguageModel.State state = model.newState(1);
                float[] last = model.next(state, new int[][] {Arrays.copyOf(TOKENS, 6)}, null).toArray();
                assertArrayEquals(Arrays.copyOfRange(expected, 5 * v, 6 * v), last, 2e-4f,
                        file + " gpuExpertLayers=" + gpuExpertLayers + " prompt");
                for (int t = 6; t < TOKENS.length; t++) {
                    float[] next = model.next(state, new int[][] {{TOKENS[t]}}, null).toArray();
                    assertArrayEquals(Arrays.copyOfRange(expected, t * v, (t + 1) * v), next, 2e-4f,
                            file + " gpuExpertLayers=" + gpuExpertLayers + " token " + t);
                }
            }
        }
    }

    @Test
    void expertsOnCpuWithCacheMatchesTransformers() throws IOException {
        for (String file : new String[] {"qwen35moe/model.gguf", "qwen35moe/hadamard.gguf"}) {
            float[] expected = expected(file);
            try (Qwen35 model = full(Qwen35.loadExpertsOnCpu(resource(file), DEVICE, 0))
                    .cacheExperts(DEVICE, 1 << 20)) {
                int v = model.vocabSize();
                float[] all = model.nextAll(model.newState(1), new int[][] {TOKENS}).toArray();
                assertArrayEquals(expected, all, 2e-4f, file + " cached all");
                LanguageModel.State state = model.newState(1);
                float[] last = model.next(state, new int[][] {Arrays.copyOf(TOKENS, 6)}, null).toArray();
                assertArrayEquals(Arrays.copyOfRange(expected, 5 * v, 6 * v), last, 2e-4f, file + " cached prompt");
                for (int t = 6; t < TOKENS.length; t++) {
                    float[] next = model.next(state, new int[][] {{TOKENS[t]}}, null).toArray();
                    assertArrayEquals(Arrays.copyOfRange(expected, t * v, (t + 1) * v), next, 2e-4f,
                            file + " cached token " + t);
                }
            }
        }
    }

    /** Caches that grow from 2 positions, and 8-bit ones, read as the default cache does. */
    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void cachesThatGrowOrAreQuantizedMatchTransformers(boolean quantized) throws IOException {
        String file = "qwen35/model.gguf";
        float[] expected = expected(file);
        float tolerance = quantized ? 3e-2f : 2e-4f;
        try (Qwen35 model = full(Qwen35.load(resource(file), DEVICE, true))) {
            model.reserveContext(2).quantizeCache(quantized);
            int v = model.vocabSize();
            LanguageModel.State state = model.newState(1);
            float[] last = model.next(state, new int[][] {Arrays.copyOf(TOKENS, 3)}, null).toArray();
            assertArrayEquals(Arrays.copyOfRange(expected, 2 * v, 3 * v), last, tolerance, "prompt");
            LanguageModel.State copy = state.fork();
            for (int t = 3; t < TOKENS.length; t++) {
                float[] next = model.next(copy, new int[][] {{TOKENS[t]}}, null).toArray();
                assertArrayEquals(Arrays.copyOfRange(expected, t * v, (t + 1) * v), next, tolerance, "token " + t);
            }
            float[] again = model.next(state, new int[][] {{TOKENS[3]}}, null).toArray();
            assertArrayEquals(Arrays.copyOfRange(expected, 3 * v, 4 * v), again, tolerance, "original");
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"qwen35/model.gguf", "qwen35/hadamard.gguf"})
    void goesBackOverRejectedGuessesOnTheDevice(String file) throws IOException {
        float[] expected = expected(file);
        try (Qwen35 model = full(Qwen35.load(resource(file), DEVICE, true))) {
            int v = model.vocabSize();
            for (int keep = 0; keep <= 3; keep++) {
                LanguageModel.State state = model.newState(1);
                model.next(state, new int[][] {Arrays.copyOf(TOKENS, 5)}, null);
                // the right tokens up to keep, then wrong guesses
                int[] guesses = {TOKENS[5], TOKENS[6], TOKENS[7], 0};
                for (int i = keep; i < guesses.length; i++) {
                    guesses[i] = (TOKENS[5 + i] + 1) % v;
                }
                model.nextAll(state, new int[][] {guesses});
                state = state.truncate(5 + keep);
                assertEquals(5 + keep, state.length());
                float[] next = model.next(state, new int[][] {{TOKENS[5 + keep]}}, null).toArray();
                assertArrayEquals(Arrays.copyOfRange(expected, (5 + keep) * v, (6 + keep) * v), next, 2e-4f,
                        "kept " + keep);
                float[] after = model.next(state, new int[][] {{TOKENS[6 + keep]}}, null).toArray();
                assertArrayEquals(Arrays.copyOfRange(expected, (6 + keep) * v, (7 + keep) * v), after, 2e-4f,
                        "after keeping " + keep);
            }
        }
    }

    /**
     * The tiny model with a multi-token-prediction block made of its last block's weights and
     * random projections: its guesses are poor, but greedy decoding must not change.
     */
    @ParameterizedTest
    @ValueSource(ints = {1, 3})
    void selfSpeculativeDecodingWritesWhatGreedyDecodingWrites(int lookahead, @org.junit.jupiter.api.io.TempDir
            java.nio.file.Path dir) throws IOException {
        java.nio.file.Path file = mtpModel(dir);
        try (Qwen35 model = full(Qwen35.load(file, DEVICE, true))) {
            assertTrue(model.drafts());
            assertEquals(4, model.config().layers());
            Generator gen = new Generator(model, null);
            Generator.Options o = Generator.Options.greedy(24).withStopTokens(java.util.Set.of());
            int[] prompt = Arrays.copyOf(TOKENS, 6);
            int[] expected = gen.generate(new int[][] {prompt}, o, null).getFirst().tokens();
            Generator.Speculation s = gen.speculative(prompt, lookahead, o, null);
            assertArrayEquals(expected, s.output().tokens(), s.toString());
        }
    }

    /** The tiny model with a draft block made of its last block's weights and a random projection. */
    private static java.nio.file.Path mtpModel(java.nio.file.Path dir) throws IOException {
        java.nio.file.Path file = dir.resolve("mtp.gguf");
        try (Gguf g = Gguf.open(resource("qwen35/model.gguf"), true)) {
            java.util.Map<String, Object> meta = new java.util.LinkedHashMap<>(g.metadata());
            int layers = ((Number) meta.get("qwen35.block_count")).intValue();
            meta.put("qwen35.block_count", layers + 1);
            meta.put("qwen35.nextn_predict_layers", 1);
            java.util.Map<String, io.github.zzuegg.brainiac.tensor.Tensor> tensors = new java.util.LinkedHashMap<>();
            for (String name : g.names()) {
                tensors.put(name, g.tensor(name, Device.cpu(), io.github.zzuegg.brainiac.tensor.DType.FLOAT32));
            }
            String last = "blk." + (layers - 1) + ".";
            String mtp = "blk." + layers + ".";
            for (String part : new String[] {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                "attn_q_norm.weight", "attn_k_norm.weight", "attn_norm.weight", "post_attention_norm.weight",
                "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
                tensors.put(mtp + part, tensors.get(last + part));
            }
            int d = ((Number) meta.get("qwen35.embedding_length")).intValue();
            java.util.Random r = new java.util.Random(7);
            float[] eh = new float[d * 2 * d];
            for (int i = 0; i < eh.length; i++) {
                eh[i] = (float) (r.nextGaussian() / Math.sqrt(2 * d));
            }
            float[] ones = new float[d];
            Arrays.fill(ones, 1);
            tensors.put(mtp + "nextn.eh_proj.weight", io.github.zzuegg.brainiac.tensor.Tensor.of(
                    io.github.zzuegg.brainiac.tensor.Shape.of(d, 2 * d), eh));
            tensors.put(mtp + "nextn.enorm.weight", io.github.zzuegg.brainiac.tensor.Tensor.of(ones));
            tensors.put(mtp + "nextn.hnorm.weight", io.github.zzuegg.brainiac.tensor.Tensor.of(ones));
            tensors.put(mtp + "nextn.shared_head_norm.weight", tensors.get("output_norm.weight"));
            io.github.zzuegg.brainiac.io.GgufWriter.write(file, meta, tensors, false);
        }
        return file;
    }

    /**
     * Chained guesses: the draft block's guesses after its first, from its own last state, are
     * the same on the device as on the CPU, and each step's differs from the step before.
     */
    @org.junit.jupiter.api.Test
    void chainedDraftsMatchTheCpu(@org.junit.jupiter.api.io.TempDir java.nio.file.Path dir) throws IOException {
        java.nio.file.Path file = mtpModel(dir);
        float[][] cpu = drafts(file, Device.cpu());
        float[][] device = drafts(file, DEVICE);
        for (int i = 0; i < cpu.length; i++) {
            assertArrayEquals(cpu[i], device[i], 2e-3f, "draft step " + i);
            if (i > 0) {
                assertTrue(!Arrays.equals(cpu[i], cpu[i - 1]), "draft step " + i + " repeats the step before");
            }
        }
    }

    /** The draft block's logits: after the prompt, three chained steps, then again after a verified step. */
    private static float[][] drafts(java.nio.file.Path file, Device device) {
        try (Qwen35 model = full(Qwen35.load(file, device, true))) {
            LanguageModel.State state = model.draftingState();
            int[] prompt = Arrays.copyOf(TOKENS, 6);
            model.next(state, new int[][] {prompt}, null);
            int[] pairs = Arrays.copyOfRange(TOKENS, 1, 7);
            java.util.List<float[]> out = new java.util.ArrayList<>();
            out.add(model.draftStart(state, pairs));
            out.add(model.draftNext(state, TOKENS[7]));
            out.add(model.draftNext(state, TOKENS[8]));
            model.draftRewind(state);
            int base = state.length();
            model.nextAll(state, new int[][] {{TOKENS[6], TOKENS[7], TOKENS[8]}});
            state = state.truncate(base + 2);
            out.add(model.draftStart(state, new int[] {TOKENS[7], TOKENS[8]}));
            out.add(model.draftNext(state, TOKENS[9]));
            return out.toArray(float[][]::new);
        }
    }

    /** A cached state stays whole while the state it was copied from reads on (an agent's next step). */
    @ParameterizedTest
    @ValueSource(strings = {"qwen35/model.gguf", "qwen35/hadamard.gguf"})
    void cachedPrefixesOutliveTheStatesTheyCameFrom(String file) {
        try (Qwen35 model = full(Qwen35.load(resource(file), DEVICE, true))) {
            PrefixCache cache = new PrefixCache(model, 4);
            PrefixCache.Prefill p = cache.prefill(Arrays.copyOf(TOKENS, 4));
            LanguageModel.State s = p.state();
            model.next(s, new int[][] {{TOKENS[4], TOKENS[5]}}, null);   // replaces, and releases, what it read
            cache.insert(Arrays.copyOf(TOKENS, 6), s);
            model.next(s, new int[][] {{TOKENS[6]}}, null);
            model.next(s, new int[][] {{TOKENS[7]}}, null);
            s.close();
            PrefixCache.Prefill q = cache.prefill(TOKENS);
            assertEquals(6, q.reused());
            LanguageModel.State fresh = model.newState(1);
            float[] expected = model.next(fresh, new int[][] {TOKENS}, null).toArray();
            assertArrayEquals(expected, q.logits().toArray(), 1e-3f);
            q.state().close();
            fresh.close();
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"qwen35/model.gguf", "qwen35moe/model.gguf"})
    void scoresContinuationsFromACopiedState(String file) throws IOException {
        float[] expected = expected(file);
        try (Qwen35 model = full(Qwen35.load(resource(file), DEVICE))) {
            int v = model.vocabSize();
            int[] context = Arrays.copyOf(TOKENS, 4);
            int[] rest = Arrays.copyOfRange(TOKENS, 4, TOKENS.length);
            double[][] lp = Evaluation.continuationLogProbs(model, context, rest, new int[] {TOKENS[4]});
            for (int t = 0; t < rest.length; t++) {
                // transformers' log-softmax after token 3 + t
                int row = (3 + t) * v;
                double max = Double.NEGATIVE_INFINITY;
                for (int i = 0; i < v; i++) {
                    max = Math.max(max, expected[row + i]);
                }
                double sum = 0;
                for (int i = 0; i < v; i++) {
                    sum += Math.exp(expected[row + i] - max);
                }
                assertEquals(expected[row + rest[t]] - max - Math.log(sum), lp[0][t], 1e-3, "token " + t);
            }
            assertEquals(lp[0][0], lp[1][0], 1e-6);
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"qwen35/model.gguf", "qwen35/hadamard.gguf", "qwen35moe/model.gguf",
        "qwen35moe/hadamard.gguf"})
    void readsTheConfiguration(String file) {
        try (Gguf g = Gguf.open(resource(file), true)) {
            assertTrue(Qwen35.reads(g));
        }
        try (Qwen35 model = full(Qwen35.load(resource(file), DEVICE))) {
            Qwen35.Config c = model.config();
            assertEquals(4, c.layers());
            assertArrayEquals(new boolean[] {true, true, true, false}, c.recurrent());
            assertEquals(4, c.ropeDim());
            assertEquals(2, c.keyHeads());
            assertEquals(4, c.valueHeads());
            assertEquals(file.startsWith("qwen35moe") ? 8 : 0, c.experts());
            assertEquals(file.startsWith("qwen35moe") ? 2 : 0, c.expertsUsed());
        }
    }

    @Test
    void stepsAfterALongPassContinueItsStates() throws IOException {
        // a pass over more than COMPACT_AFTER tokens moves its delta nets' states into buffers of their own
        try (Qwen35 model = full(Qwen35.load(resource("qwen35/model.gguf"), DEVICE, true))) {
            int v = model.vocabSize();
            int[] tokens = new int[48];
            for (int t = 0; t < tokens.length; t++) {
                tokens[t] = (t * 37 + 11) % v;
            }
            float[] all = model.nextAll(model.newState(1), new int[][] {tokens}).toArray();
            LanguageModel.State state = model.newState(1);
            model.next(state, new int[][] {Arrays.copyOf(tokens, 40)}, null);
            for (int t = 40; t < tokens.length; t++) {
                float[] next = model.next(state, new int[][] {{tokens[t]}}, null).toArray();
                assertArrayEquals(Arrays.copyOfRange(all, t * v, (t + 1) * v), next, 1e-3f, "token " + t);
            }
            state.close();
        }
    }

    @Test
    void speculativeWithQwen35DraftMatchesPlain() {
        try (Qwen35 target = full(Qwen35.load(resource("qwen35moe/model.gguf"), DEVICE, true));
                Qwen35 draft = full(Qwen35.load(resource("qwen35/model.gguf"), DEVICE, true))) {
            Generator gen = new Generator(target, null);
            int[] prompt = Arrays.copyOf(TOKENS, 4);
            Generator.Options greedy = Generator.Options.greedy(12).withStopTokens(java.util.Set.of());
            int[] plain = gen.generate(new int[][] {prompt}, greedy, null).getFirst().tokens();
            Generator.Speculation spec = gen.speculative(prompt, draft, 4, greedy, null);
            assertArrayEquals(plain, spec.output().tokens());
            // sampled path with a recurrent Qwen35 draft also completes cleanly
            Generator.Options sampled = new Generator.Options(8, new Sampling(0.8f, 0, 1.0f, 0f, 1.0f),
                    42L, java.util.Set.of(), java.util.List.of());
            Generator.Speculation sampledSpec = gen.speculative(prompt, draft, 4, sampled, null);
            assertEquals(8, sampledSpec.output().tokens().length);
        }
    }
}
