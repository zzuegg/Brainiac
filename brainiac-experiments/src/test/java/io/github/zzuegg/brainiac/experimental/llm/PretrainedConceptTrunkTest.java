package io.github.zzuegg.brainiac.experimental.llm;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.zzuegg.brainiac.autograd.Var;
import io.github.zzuegg.brainiac.llm.Llama;
import io.github.zzuegg.brainiac.llm.LlamaConfig;
import io.github.zzuegg.brainiac.tensor.DType;
import io.github.zzuegg.brainiac.tensor.Device;
import io.github.zzuegg.brainiac.train.Optimizer;

import java.util.SplittableRandom;

import org.junit.jupiter.api.Test;

class PretrainedConceptTrunkTest {

    private static int[][] batch(SplittableRandom r, int n) {
        int[][] x = new int[n][8];
        for (int i = 0; i < n; i++) {
            int a = r.nextInt(4);
            int b = r.nextInt(4);
            for (int j = 0; j < 8; j++) {
                x[i][j] = j < 4 ? a : b;
            }
        }
        return x;
    }

    private static ConceptTokenizer tokenizer() {
        ConceptTokenizer t = ConceptTokenizer.of(4, 8, new int[] {2, 8}, 8, 4, 16, 1, 2, 3);
        Optimizer opt = Optimizer.adam(5e-3f);
        SplittableRandom r = new SplittableRandom(3);
        for (int s = 0; s < 100; s++) {
            t.loss(batch(r, 16), r).loss().backward();
            opt.step(t.parameters());
        }
        return t;
    }

    @Test
    void aLlamaShapedTrunkLearnsToWriteConcepts() {
        ConceptTokenizer t = tokenizer();
        Llama base = Llama.random(LlamaConfig.small(16, 32, 2, 4, 2), 5, Device.cpu(), DType.FLOAT32);
        NextConceptModel ncm = NextConceptModel.pretrained(t, PretrainedConceptTrunk.of(base, t, true, 7), 0, 0.1f);
        int[][] held = batch(new SplittableRandom(11), 32);
        double before = ncm.validationLoss(held);
        Optimizer opt = Optimizer.adam(3e-3f);
        SplittableRandom r = new SplittableRandom(5);
        for (int s = 0; s < 60; s++) {
            ncm.loss(batch(r, 16), r).backward();
            opt.step(ncm.parameters());
        }
        double after = ncm.validationLoss(held);
        assertTrue(after < 0.7 * before, "validation loss " + before + " -> " + after);
        int[][] samples = ncm.sample(5, 0.7f, new SplittableRandom(2));
        assertEquals(5, samples.length);
        assertEquals(8, samples[0].length);
    }

    @Test
    void frozenBlocksLeaveOnlyTheNewLayersToTrain() {
        ConceptTokenizer t = ConceptTokenizer.of(4, 8, new int[] {2, 8}, 8, 4, 16, 1, 2, 3);
        Llama base = Llama.random(LlamaConfig.small(16, 32, 2, 4, 2), 5, Device.cpu(), DType.FLOAT32);
        PretrainedConceptTrunk frozen = PretrainedConceptTrunk.of(base, t, false, 7);
        PretrainedConceptTrunk full = PretrainedConceptTrunk.of(base, t, true, 7);
        // input weight and bias, level embedding, head weight and bias
        assertEquals(5, frozen.parameters().size());
        assertTrue(full.parameters().size() > 5 + 2 * 9);
        for (Var v : frozen.parameters()) {
            assertTrue(v.requiresGrad());
        }
    }
}
