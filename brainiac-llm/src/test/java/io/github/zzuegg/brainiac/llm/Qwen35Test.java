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
        try (Qwen35 model = Qwen35.load(resource(file), DEVICE)) {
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
        try (Qwen35 model = Qwen35.load(resource(file), DEVICE)) {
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
    @ValueSource(strings = {"qwen35/model.gguf", "qwen35/hadamard.gguf"})
    void aWholePassOnTheDeviceMatchesTransformers(String file) throws IOException {
        float[] expected = expected(file);
        try (Qwen35 model = Qwen35.load(resource(file), DEVICE, true)) {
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
    @ValueSource(strings = {"qwen35/model.gguf", "qwen35moe/model.gguf"})
    void scoresContinuationsFromACopiedState(String file) throws IOException {
        float[] expected = expected(file);
        try (Qwen35 model = Qwen35.load(resource(file), DEVICE)) {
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
        try (Qwen35 model = Qwen35.load(resource(file), DEVICE)) {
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
}
