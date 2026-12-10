package io.github.zzuegg.brainiac.llm;

import static io.github.zzuegg.brainiac.llm.LlamaTest.resource;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import io.github.zzuegg.brainiac.io.Gguf;
import io.github.zzuegg.brainiac.tensor.Device;
import io.github.zzuegg.brainiac.tensor.Shape;
import io.github.zzuegg.brainiac.tensor.Tensor;
import io.github.zzuegg.brainiac.tensor.spi.ActivationOp;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Set;

import org.junit.jupiter.api.Test;

/**
 * Qwen4 against a tiny random model (qwen4/make_qwen4.py): transformers' logits for the GGUF
 * llama.cpp's converter writes. It covers three gated delta net layers with two value heads per
 * key head and a sigmoid output gate, the gated attention layer with partial rotary positions,
 * four hyper-connection streams with merged down and inject matrices, the n-gram embeddings
 * (reset by an end of text in the middle of the tokens), and top-2 of 8 experts with a gated
 * shared expert. With {@code -PtestDevice} the products run on that device; the float model's
 * routed experts stay on the CPU, the quantized one's go to the device too.
 */
class Qwen4Test {

    static final int[] TOKENS = {3, 17, 42, 5, 9, 60, 1, 33, 33, 12};
    static final String FILE = "qwen4/model.gguf";
    static final Device DEVICE = TestDevice.get();
    static final float TOLERANCE = DEVICE.equals(Device.cpu()) ? 2e-4f : 2e-3f;

    static float[] expected() throws IOException {
        byte[] b = Files.readAllBytes(resource("qwen4/logits.f32"));
        float[] f = new float[b.length / 4];
        ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(f);
        return f;
    }

    @Test
    void readsOnlyItsArchitecture() {
        assertTrue(Qwen4.reads(resource(FILE)));
        assertFalse(Qwen4.reads(resource("qwen35/model.gguf")));
        assertFalse(Qwen35.reads(resource(FILE)));
    }

    @Test
    void readsTheHyperparameters() {
        try (Qwen4 model = Qwen4.load(resource(FILE), Device.cpu())) {
            Qwen4.Config c = model.config();
            assertEquals(4, c.layers());
            assertEquals(4, c.streams());
            assertEquals(8, c.rank());
            assertEquals(1, c.pleLayer());
            assertEquals(4, c.pleHeads());
            assertEquals(8, c.pleHeadDim());
            assertEquals(1, c.pleEos());
            assertEquals(8, c.experts());
            assertEquals(2, c.expertsUsed());
            assertArrayEquals(new boolean[] {true, true, true, false}, c.recurrent());
        }
    }

    @Test
    void stepByStepMatchesTransformers() throws IOException {
        float[] expected = expected();
        try (Qwen4 model = Qwen4.load(resource(FILE), DEVICE)) {
            assertEquals(64, model.vocabSize());
            float[] logits = model.nextAll(model.newState(1), new int[][] {TOKENS}).toArray();
            assertArrayEquals(expected, logits, TOLERANCE);
        }
    }

    @Test
    void aWholePromptThenOneAtATimeMatchesTransformers() throws IOException {
        float[] expected = expected();
        try (Qwen4 model = Qwen4.load(resource(FILE), DEVICE)) {
            int v = model.vocabSize();
            LanguageModel.State state = model.newState(1);
            float[] last = model.next(state, new int[][] {Arrays.copyOf(TOKENS, 6)}, null).toArray();
            assertArrayEquals(Arrays.copyOfRange(expected, 5 * v, 6 * v), last, TOLERANCE, "prompt");
            // the rest one at a time, from a copy of the state: the n-gram windows and the
            // convolutions read back across the passes
            LanguageModel.State copy = state.fork();
            for (int t = 6; t < TOKENS.length; t++) {
                float[] next = model.next(copy, new int[][] {{TOKENS[t]}}, null).toArray();
                assertArrayEquals(Arrays.copyOfRange(expected, t * v, (t + 1) * v), next, TOLERANCE, "token " + t);
            }
            assertEquals(6, state.length());
            assertEquals(TOKENS.length, copy.length());
            // the fork left the original where it was
            float[] again = model.next(state, new int[][] {{TOKENS[6]}}, null).toArray();
            assertArrayEquals(Arrays.copyOfRange(expected, 6 * v, 7 * v), again, TOLERANCE, "original");
        }
    }

    @Test
    void expertsOnTheGpuGiveWhatExpertsOnTheCpuGive() {
        assumeFalse(DEVICE.equals(Device.cpu()), "needs -PtestDevice with a GPU");
        float[] onCpu = quantized(0, "false");
        float[] onGpu = quantized(4, "false");
        assertArrayEquals(onCpu, onGpu, 0.05f);
    }

    @Test
    void cachedExpertsOnTheGpuGiveWhatExpertsOnTheCpuGive() throws InterruptedException {
        assumeFalse(DEVICE.equals(Device.cpu()), "needs -PtestDevice with a GPU");
        float[] onCpu = quantized(0, "false");
        String key = "brainiac.llm.gpuExpertLayers";
        String before = System.getProperty(key);
        System.setProperty(key, "0");
        try (Qwen4 model = Qwen4.load(resource("qwen4/model-q8.gguf"), DEVICE)) {
            assumeTrue(model.cachedExperts() != null, "no cache on this device");
            // the cache fills after the first pass, on another thread
            for (int pass = 0; pass < 20 && model.cachedExperts().hitRate() == 0; pass++) {
                assertArrayEquals(onCpu, model.nextAll(model.newState(1), new int[][] {TOKENS}).toArray(), 0.05f);
                Thread.sleep(100);
            }
            assertTrue(model.cachedExperts().hitRate() > 0, "no expert came from the cache");
            // a long pass runs the cached experts one after another, from views of the stacks
            assertArrayEquals(onCpu, model.nextAll(model.newState(1), new int[][] {TOKENS}).toArray(), 0.05f);
            assertTrue(model.cachesInStacks(), "no stacks");
            // short passes run a block's cached experts together: one token, then three
            int vocab = model.vocabSize();
            LanguageModel.State state = model.newState(1);
            int at = 0;
            for (int n : new int[] {1, 1, 1, 3, 3, 1}) {
                float[] got = model.nextAll(state, new int[][] {Arrays.copyOfRange(TOKENS, at, at + n)}).toArray();
                assertArrayEquals(Arrays.copyOfRange(onCpu, at * vocab, (at + n) * vocab), got, 0.05f,
                        "tokens " + at + " to " + (at + n));
                at += n;
            }
        } finally {
            restore(key, before);
        }
    }

    @Test
    void aPassInTwoPiecesGivesWhatOnePassGives() {
        assumeFalse(DEVICE.equals(Device.cpu()), "needs -PtestDevice with a GPU");
        String key = "brainiac.llm.pipelineFrom";
        String before = System.getProperty(key);
        try {
            for (int blocks : new int[] {0, 4}) {
                System.setProperty(key, "1000000");
                float[] whole = quantized(blocks, "false");
                System.setProperty(key, "2");
                assertArrayEquals(whole, quantized(blocks, "false"), 0.01f);
            }
        } finally {
            restore(key, before);
        }
    }

    private static void restore(String key, String value) {
        if (value == null) {
            System.clearProperty(key);
        } else {
            System.setProperty(key, value);
        }
    }

    /** The quantized model's logits, with the experts of {@code blocks} blocks on the test device. */
    private static float[] quantized(int blocks, String cache) {
        String key = "brainiac.llm.gpuExpertLayers";
        String before = System.getProperty(key);
        System.setProperty(key, Integer.toString(blocks));
        String cached = System.getProperty("brainiac.llm.expertCache");
        System.setProperty("brainiac.llm.expertCache", cache);
        try (Qwen4 model = Qwen4.load(resource("qwen4/model-q8.gguf"), DEVICE)) {
            assumeTrue(blocks == 0 || model.expertBlocksOnDevice() == blocks, "no indexed products on this device");
            return model.nextAll(model.newState(1), new int[][] {TOKENS}).toArray();
        } finally {
            restore(key, before);
            restore("brainiac.llm.expertCache", cached);
        }
    }

    @Test
    void goingBackOverAPassLeavesAStateThatNeverReadWhatWasDropped() {
        try (Qwen4 model = drafting()) {
            int[] prompt = Arrays.copyOf(TOKENS, 4);
            int[] guesses = Arrays.copyOfRange(TOKENS, 4, TOKENS.length);
            int[] rest = {7, 1, 25, 8};
            for (int kept = 0; kept <= guesses.length; kept++) {
                LanguageModel.State state = model.draftingState();
                model.next(state, new int[][] {prompt}, null);
                model.draftStart(state, guesses(prompt.length));
                model.nextAll(state, new int[][] {guesses});
                state = state.truncate(prompt.length + kept);
                assertEquals(prompt.length + kept, state.length());
                if (kept > 0) {
                    model.draftStart(state, guesses(kept));   // the states that stayed
                }
                float[] after = model.nextAll(state, new int[][] {rest}).toArray();

                LanguageModel.State fresh = model.newState(1);
                model.next(fresh, new int[][] {prompt}, null);
                if (kept > 0) {
                    model.nextAll(fresh, new int[][] {Arrays.copyOf(guesses, kept)});
                }
                float[] expected = model.nextAll(fresh, new int[][] {rest}).toArray();
                assertArrayEquals(expected, after, TOLERANCE, "kept " + kept);
            }
        }
    }

    @Test
    void speculativeGreedyDecodingWritesWhatGreedyDecodingWrites() {
        try (Qwen4 model = drafting()) {
            Generator gen = new Generator(model, null);
            Generator.Options o = Generator.Options.greedy(24).withStopTokens(Set.of());
            int[] prompt = Arrays.copyOf(TOKENS, 6);
            int[] expected = gen.generate(new int[][] {prompt}, o, null).getFirst().tokens();
            for (int lookahead = 1; lookahead <= 3; lookahead++) {
                Generator.Speculation s = gen.speculative(prompt, lookahead, o, null);
                assertArrayEquals(expected, s.output().tokens(), s.toString());
            }
        }
    }

    @Test
    void draftsOnlyWithADraftBlock() {
        try (Qwen4 model = Qwen4.load(resource(FILE), Device.cpu())) {
            assertFalse(model.drafts());
        }
    }

    /** The quantized model with the random draft block, its experts on the test device. */
    private static Qwen4 drafting() {
        return Qwen4.load(resource("qwen4/model-q8.gguf"), resource("qwen4/draft.gguf"), DEVICE);
    }

    /** Any {@code n} tokens to pair states with. */
    private static int[] guesses(int n) {
        return Arrays.copyOf(TOKENS, n);
    }

    @Test
    void severalExpertsAtOnceGiveWhatOneAtATimeGives() {
        try (Gguf g = Gguf.open(resource("qwen4/model-q8.gguf"), true)) {
            List<Tensor> inputs = new ArrayList<>();
            List<Tensor> gates = new ArrayList<>();
            List<Tensor> ups = new ArrayList<>();
            for (int x = 0; x < 3; x++) {
                Tensor gate = g.blocks(g.slice("blk.0.ffn_gate_exps.weight", x));
                gates.add(gate);
                ups.add(g.blocks(g.slice("blk.0.ffn_up_exps.weight", x)));
                int k = gate.shape().dim(0);
                float[] values = new float[(x + 1) * k];
                for (int i = 0; i < values.length; i++) {
                    values[i] = (float) Math.sin(i + x);
                }
                inputs.add(Tensor.of(Shape.of(x + 1, k), values, Device.cpu()));
            }
            List<Tensor> plain = Tensor.matmulPackedEach(inputs, gates, null);
            List<Tensor> gated = Tensor.matmulPackedEach(inputs, gates, ups);
            for (int x = 0; x < 3; x++) {
                Tensor gate = inputs.get(x).matmul(gates.get(x));
                assertArrayEquals(gate.toArray(), plain.get(x).toArray(), 1e-5f, "plain " + x);
                Tensor one = gate.activation(ActivationOp.SILU, 0).mul(inputs.get(x).matmul(ups.get(x)));
                assertArrayEquals(one.toArray(), gated.get(x).toArray(), 1e-5f, "gated " + x);
            }
        }
    }

    @Test
    void theNgramHashResetsAtTheEndOfText() {
        try (Qwen4 model = Qwen4.load(resource(FILE), Device.cpu())) {
            Qwen4.Config c = model.config();
            LanguageModel.State state = model.newState(1);
            // after the end of text (token 1), the window holds it in place of everything older
            long[] afterEos = rowsOf(model, state, new int[] {7, 1, 9});
            long[] fresh = rowsOf(model, model.newState(1), new int[] {9});
            int heads = c.pleHeads();
            assertArrayEquals(Arrays.copyOfRange(fresh, 0, heads), Arrays.copyOfRange(afterEos, 2 * heads, 3 * heads));
        }
    }

    private static long[] rowsOf(Qwen4 model, LanguageModel.State state, int[] ids) {
        return model.ngramRows(state, ids);
    }
}
