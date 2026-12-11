package io.github.zzuegg.brainiac.experimental.llm;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.zzuegg.brainiac.train.Optimizer;

import java.util.SplittableRandom;

import org.junit.jupiter.api.Test;

class ConceptTokenizerTest {

    private static int[][] batch(SplittableRandom r, int n) {
        // two halves, each a repeated symbol: the coarse level can describe it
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

    @Test
    void rejectsLevelsThatDoNotDivideTheLength() {
        assertThrows(IllegalArgumentException.class, () -> ConceptTokenizer.of(4, 8, new int[] {3, 8}, 8, 4, 16, 1, 2, 1));
        assertThrows(IllegalArgumentException.class, () -> ConceptTokenizer.of(4, 8, new int[] {2, 4}, 8, 4, 16, 1, 2, 1));
    }

    @Test
    void learnsToReconstructAndCodesHaveTheLevelShapes() {
        ConceptTokenizer t = ConceptTokenizer.of(4, 8, new int[] {2, 8}, 16, 4, 16, 1, 2, 3);
        Optimizer opt = Optimizer.adam(5e-3f);
        SplittableRandom r = new SplittableRandom(3);
        ConceptTokenizer.Step last = null;
        for (int s = 0; s < 150; s++) {
            last = t.loss(batch(r, 16), r);
            last.loss().backward();
            opt.step(t.parameters());
        }
        int[][] x = batch(new SplittableRandom(9), 32);
        int[][][] codes = t.encode(x);
        assertEquals(2, codes[0][0].length);
        assertEquals(8, codes[0][1].length);
        int[][] back = t.decode(codes, 2);
        int right = 0;
        for (int i = 0; i < x.length; i++) {
            for (int j = 0; j < 8; j++) {
                right += back[i][j] == x[i][j] ? 1 : 0;
            }
        }
        assertTrue(right > 0.9 * 32 * 8, "accuracy " + right / 256.0 + ", last loss " + last.reconstruction());
    }

    @Test
    void contextOfTheFirstLevelIsEmptyAndLaterOnesPoolTheReconstruction() {
        ConceptTokenizer t = ConceptTokenizer.of(4, 8, new int[] {2, 8}, 8, 4, 16, 1, 2, 5);
        int[][] codes = {{1, 2}, {0, 0, 0, 0, 0, 0, 0, 0}};
        assertArrayEquals(new float[2 * 4], t.context(codes, 0));
        float[] ctx = t.context(codes, 1);
        float[] rec = t.reconstruction(codes, 1);
        assertEquals(8 * 4, ctx.length);
        assertArrayEquals(rec, ctx, 1e-6f);   // level 1 has full length: pooling is the identity
    }
}
