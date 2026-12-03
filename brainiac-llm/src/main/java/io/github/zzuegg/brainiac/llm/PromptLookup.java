package io.github.zzuegg.brainiac.llm;

import io.github.zzuegg.brainiac.tensor.Shape;
import io.github.zzuegg.brainiac.tensor.Tensor;
import java.util.Arrays;

/**
 * A draft for {@linkplain Generator#speculative speculative decoding} that costs nothing to
 * run (prompt lookup decoding, Saxena 2023): it finds the latest earlier place where the last
 * few tokens appeared, in the prompt or in the text written so far, and guesses the token that
 * followed there. Text that copies from its prompt (summaries, code edits, answers that quote
 * a document, extraction) is guessed many tokens at a time; elsewhere the guess is uniform and
 * almost always rejected, which costs about one ordinary step of the model.
 *
 * <p>Its guesses are certain, so the result still follows the model exactly: greedy decoding
 * gives the same tokens as without a draft.
 */
public final class PromptLookup implements LanguageModel {

    private static final float UNLIKELY = -1e4f;

    private final int vocab;
    private final int longest;
    private final int shortest;

    /**
     * A draft matching up to 3 tokens and at least 1.
     *
     * @param vocab the vocabulary size, the model's
     */
    public PromptLookup(int vocab) {
        this(vocab, 3, 1);
    }

    /**
     * @param vocab the vocabulary size, the model's
     * @param longest the most tokens to match; longer matches are tried first
     * @param shortest the fewest tokens to match
     */
    public PromptLookup(int vocab, int longest, int shortest) {
        if (vocab < 1) {
            throw new IllegalArgumentException("vocab must be positive, got " + vocab);
        }
        if (shortest < 1 || longest < shortest) {
            throw new IllegalArgumentException("need 1 <= shortest <= longest, got " + shortest + " and " + longest);
        }
        this.vocab = vocab;
        this.longest = longest;
        this.shortest = shortest;
    }

    @Override
    public int vocabSize() {
        return vocab;
    }

    @Override
    public State newState(int batch) {
        if (batch < 1) {
            throw new IllegalArgumentException("batch must be positive, got " + batch);
        }
        int[][] rows = new int[batch][16];
        NgramIndex[][] indices = new NgramIndex[batch][longest - shortest + 1];
        for (int b = 0; b < batch; b++) {
            for (int k = 0; k < indices[b].length; k++) {
                indices[b][k] = new NgramIndex();
            }
        }
        return new Text(rows, new int[batch], indices, shortest);
    }

    @Override
    public Tensor next(State state, int[][] tokens, boolean[][] padding) {
        Text text = (Text) state;
        int batch = text.rows.length;
        if (tokens.length != batch) {
            throw new IllegalArgumentException("expected " + batch + " sequences, got " + tokens.length);
        }
        float[] logits = new float[batch * vocab];
        for (int b = 0; b < batch; b++) {
            for (int t = 0; t < tokens[b].length; t++) {
                if (padding == null || !padding[b][t]) {
                    text.append(b, tokens[b][t]);
                }
            }
            int guess = text.guess(b, longest, shortest, vocab);
            if (guess >= 0) {
                Arrays.fill(logits, b * vocab, (b + 1) * vocab, UNLIKELY);
                logits[b * vocab + guess] = 0;
            }
        }
        text.steps += tokens[0].length;
        return Tensor.of(Shape.of(batch, vocab), logits);
    }

    /** Appends {@code tokens} to a single-sequence state and returns the guessed token id, or -1 if none. */
    int draftNext(State state, int[] tokens) {
        Text text = (Text) state;
        for (int token : tokens) {
            text.append(0, token);
        }
        text.steps += tokens.length;
        return text.guess(0, longest, shortest, vocab);
    }

    /** Appends one token to a single-sequence state and returns the guessed token id, or -1 if none. */
    int draftNext(State state, int token) {
        Text text = (Text) state;
        text.append(0, token);
        text.steps++;
        return text.guess(0, longest, shortest, vocab);
    }

    /** The token after the latest earlier copy of the text's end, or -1 if there is none. */
    int guess(int[] text, int size) {
        for (int n = Math.min(longest, size - 1); n >= shortest; n--) {
            int tail = size - n;
            for (int start = tail - 1; start >= 0; start--) {
                if (Arrays.equals(text, start, start + n, text, tail, size)) {
                    int token = text[start + n];
                    return token < vocab ? token : -1;
                }
            }
        }
        return -1;
    }

    /** Open-addressed hash table mapping an n-gram to its latest start position, with O(1) LIFO undo. */
    private static final class NgramIndex {
        int[] table = new int[32];      // stores start + 1 (0 = empty)
        int[] prev = new int[16];       // prev[start] = earlier occurrence of the same n-gram, or -1
        int count;

        private static int hash(int[] text, int start, int n) {
            int h = 0x9e3779b9;
            for (int i = 0; i < n; i++) {
                h = (h * 0x85ebca6b) ^ (text[start + i] * 0xc2b2ae35);
            }
            h ^= h >>> 16;
            return h;
        }

        void put(int[] text, int n, int start) {
            if (start >= prev.length) {
                prev = Arrays.copyOf(prev, Math.max(start + 1, prev.length * 2));
            }
            if ((count + 1) * 2 > table.length) {
                rehash(text, n, table.length * 2);
            }
            int mask = table.length - 1;
            int slot = hash(text, start, n) & mask;
            while (table[slot] != 0) {
                int existing = table[slot] - 1;
                if (Arrays.equals(text, existing, existing + n, text, start, start + n)) {
                    prev[start] = existing;
                    table[slot] = start + 1;
                    return;
                }
                slot = (slot + 1) & mask;
            }
            prev[start] = -1;
            table[slot] = start + 1;
            count++;
        }

        void remove(int[] text, int n, int start) {
            int mask = table.length - 1;
            int slot = hash(text, start, n) & mask;
            while (table[slot] != 0) {
                if (table[slot] - 1 == start) {
                    int p = prev[start];
                    if (p >= 0) {
                        table[slot] = p + 1;
                        return;
                    }
                    count--;
                    int cur = slot;
                    int next = (cur + 1) & mask;
                    while (table[next] != 0) {
                        int entry = table[next] - 1;
                        int ideal = hash(text, entry, n) & mask;
                        if (((cur - ideal) & mask) < ((next - ideal) & mask)) {
                            table[cur] = table[next];
                            cur = next;
                        }
                        next = (next + 1) & mask;
                    }
                    table[cur] = 0;
                    return;
                }
                slot = (slot + 1) & mask;
            }
        }

        int find(int[] text, int tail, int n) {
            int mask = table.length - 1;
            int slot = hash(text, tail, n) & mask;
            while (table[slot] != 0) {
                int cand = table[slot] - 1;
                if (Arrays.equals(text, cand, cand + n, text, tail, tail + n)) {
                    return cand;
                }
                slot = (slot + 1) & mask;
            }
            return -1;
        }

        void rebuild(int[] text, int size, int n) {
            int cap = Math.max(32, Integer.highestOneBit(Math.max(16, size * 4)));
            table = new int[cap];
            count = 0;
            if (prev.length < size) {
                prev = new int[Math.max(size, 16)];
            }
            for (int s = n + 1; s <= size; s++) {
                put(text, n, s - 1 - n);
            }
        }

        private void rehash(int[] text, int n, int newCap) {
            int[] old = table;
            int[] next = new int[newCap];
            int mask = newCap - 1;
            for (int v : old) {
                if (v != 0) {
                    int entry = v - 1;
                    int slot = hash(text, entry, n) & mask;
                    while (next[slot] != 0) {
                        slot = (slot + 1) & mask;
                    }
                    next[slot] = v;
                }
            }
            table = next;
        }

        NgramIndex copy() {
            NgramIndex c = new NgramIndex();
            c.table = table.clone();
            c.prev = prev.clone();
            c.count = count;
            return c;
        }
    }

    /** The tokens read so far, per sequence, with an O(1) n-gram index per match length. */
    private static final class Text implements State {

        int[][] rows;
        int[] sizes;
        NgramIndex[][] indices;
        final int shortest;
        /** Steps read, padding included, as {@link State#length} counts them. */
        int steps;

        Text(int[][] rows, int[] sizes, NgramIndex[][] indices, int shortest) {
            this.rows = rows;
            this.sizes = sizes;
            this.indices = indices;
            this.shortest = shortest;
        }

        void append(int b, int token) {
            if (sizes[b] == rows[b].length) {
                rows[b] = Arrays.copyOf(rows[b], rows[b].length * 2);
            }
            rows[b][sizes[b]++] = token;
            int s = sizes[b];
            for (int k = 0; k < indices[b].length; k++) {
                int n = shortest + k;
                if (s > n) {
                    indices[b][k].put(rows[b], n, s - 1 - n);
                }
            }
        }

        int guess(int b, int longest, int shortest, int vocab) {
            int size = sizes[b];
            int[] row = rows[b];
            for (int n = Math.min(longest, size - 1); n >= shortest; n--) {
                int cand = indices[b][n - shortest].find(row, size - n, n);
                if (cand >= 0) {
                    int token = row[cand + n];
                    return token < vocab ? token : -1;
                }
            }
            return -1;
        }

        @Override
        public int length() {
            return steps;
        }

        @Override
        public State select(int[] keep) {
            int[][] r = new int[keep.length][];
            int[] s = new int[keep.length];
            NgramIndex[][] idx = new NgramIndex[keep.length][];
            for (int i = 0; i < keep.length; i++) {
                int src = keep[i];
                r[i] = rows[src].clone();
                s[i] = sizes[src];
                idx[i] = new NgramIndex[indices[src].length];
                for (int k = 0; k < idx[i].length; k++) {
                    idx[i][k] = indices[src][k].copy();
                }
            }
            Text t = new Text(r, s, idx, shortest);
            t.steps = steps;
            return t;
        }

        @Override
        public State truncate(int length) {
            if (length < 0 || length > steps) {
                throw new IllegalArgumentException("cannot keep " + length + " of " + steps + " steps");
            }
            // without padding every step is one token per sequence; padded rows were
            // shorter, by the same amount at every step after their padding
            int drop = steps - length;
            for (int b = 0; b < sizes.length; b++) {
                int oldSize = sizes[b];
                int newSize = Math.max(0, oldSize - drop);
                if (newSize < oldSize) {
                    if (oldSize - newSize <= (newSize >> 2) + 8) {
                        for (int s = oldSize; s > newSize; s--) {
                            for (int k = 0; k < indices[b].length; k++) {
                                int n = shortest + k;
                                if (s > n) {
                                    indices[b][k].remove(rows[b], n, s - 1 - n);
                                }
                            }
                        }
                    } else {
                        for (int k = 0; k < indices[b].length; k++) {
                            indices[b][k].rebuild(rows[b], newSize, shortest + k);
                        }
                    }
                    sizes[b] = newSize;
                }
            }
            steps = length;
            return this;
        }
    }
}
