package io.github.zzuegg.brainiac.llm;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

class PromptLookupTest {

    private static int argmax(float[] row) {
        int best = 0;
        for (int i = 1; i < row.length; i++) {
            if (row[i] > row[best]) {
                best = i;
            }
        }
        return best;
    }

    @Test
    void guessesWhatFollowedTheLatestLongestMatch() {
        PromptLookup draft = new PromptLookup(10, 2, 1);
        // "1 2" was followed by 3; the later lone "2" by 4, but longer matches win
        assertEquals(3, draft.guess(new int[] {1, 2, 3, 9, 2, 4, 1, 2}, 8));
        assertEquals(4, new PromptLookup(10, 1, 1).guess(new int[] {1, 2, 3, 9, 2, 4, 1, 2}, 8));
        assertEquals(-1, draft.guess(new int[] {1, 2, 3}, 3));
    }

    @Test
    void readsGuessesAndGoesBack() {
        PromptLookup draft = new PromptLookup(10);
        LanguageModel.State s = draft.newState(1);
        float[] l = draft.next(s, new int[][] {{5, 6, 7, 8, 5, 6}}, null).toArray();
        assertEquals(7, argmax(l));
        l = draft.next(s, new int[][] {{7}}, null).toArray();
        assertEquals(8, argmax(l));
        assertEquals(7, s.length());
        s = s.truncate(6);
        l = draft.next(s, new int[][] {{9}}, null).toArray();
        // no earlier 9: every token equally likely
        assertArrayEquals(new float[10], l);
    }

    @Test
    void hashIndexMatchesLinearScanAcrossLongSequencesTruncateAndSelect() {
        int vocab = 12;
        PromptLookup draft = new PromptLookup(vocab, 4, 1);
        LanguageModel.State state = draft.newState(1);
        java.util.Random rng = new java.util.Random(42);
        int[] hist = new int[2000];
        int len = 0;

        // 1. Long sequence with repeated n-grams, checking every step against brute-force guess()
        for (int step = 0; step < 600; step++) {
            int tok = step > 20 && rng.nextInt(3) == 0 ? hist[step - 17] : rng.nextInt(vocab);
            hist[len++] = tok;
            int got = draft.draftNext(state, tok);
            int want = draft.guess(hist, len);
            assertEquals(want, got, "mismatch at step " + step);
        }

        // 2. Small LIFO truncations (speculative rejection pattern) interleaved with appends
        for (int round = 0; round < 40; round++) {
            int drop = 1 + rng.nextInt(6);
            len -= drop;
            state = state.truncate(len);
            int add = 1 + rng.nextInt(5);
            for (int a = 0; a < add; a++) {
                int tok = rng.nextInt(vocab);
                hist[len++] = tok;
                int got = draft.draftNext(state, tok);
                int want = draft.guess(hist, len);
                assertEquals(want, got, "mismatch after small truncate round " + round);
            }
        }

        // 3. Large truncation triggering full index rebuild
        len = 50;
        state = state.truncate(len);
        for (int a = 0; a < 30; a++) {
            int tok = a < 10 ? hist[a] : rng.nextInt(vocab);
            hist[len++] = tok;
            assertEquals(draft.guess(hist, len), draft.draftNext(state, tok), "mismatch after large truncate");
        }

        // 4. select() clones index independently
        LanguageModel.State copy = state.select(new int[] {0});
        int g1 = draft.draftNext(state, hist[0]);
        int g2 = draft.draftNext(copy, hist[0]);
        assertEquals(g1, g2);
    }
}
