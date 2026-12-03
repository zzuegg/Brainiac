package io.github.zzuegg.brainiac.llm;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.zzuegg.brainiac.data.CharacterTokenizer;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import org.junit.jupiter.api.Test;

class PrefixCacheTest {

    private static final String SYSTEM = "youareahelpfulassistant";
    private static final String[] PROMPTS = {SYSTEM + "hello", SYSTEM + "howareyou", SYSTEM + "hello", "other",
        SYSTEM + "helloagain"};

    private static Generator.Options options() {
        return Generator.Options.greedy(10).withStopTokens(Set.of());
    }

    private static List<int[]> plain(Generator gen) {
        List<int[]> out = new ArrayList<>();
        for (String p : PROMPTS) {
            out.add(gen.generate(List.of(p), options(), null).getFirst().tokens());
        }
        return out;
    }

    @Test
    void cachedPromptsWriteWhatUncachedOnesDo() {
        Generator gen = new Generator(GeneratorTest.letters(5), new CharacterTokenizer(GeneratorTest.LETTERS));
        List<int[]> expected = plain(gen);
        gen.cachePrefixes(4);
        for (int round = 0; round < 2; round++) {
            for (int i = 0; i < PROMPTS.length; i++) {
                int[] got = gen.generate(List.of(PROMPTS[i]), options(), null).getFirst().tokens();
                assertArrayEquals(expected.get(i), got, PROMPTS[i] + " round " + round);
            }
        }
        PrefixCache cache = gen.prefixCache();
        assertTrue(cache.size() <= 4);
        // every prompt after the first reuses at least the system prompt, repeats all but the last token
        assertTrue(cache.reusedTokens() >= 6L * SYSTEM.length(), cache.toString());
        gen.cachePrefixes(0);
        assertEquals(0, cache.size());
    }

    @Test
    void theBatcherUsesTheCache() throws Exception {
        Generator gen = new Generator(GeneratorTest.letters(6), new CharacterTokenizer(GeneratorTest.LETTERS));
        List<int[]> expected = plain(gen);
        gen.cachePrefixes(8);
        try (Generator.Batcher batcher = gen.batcher(3)) {
            for (int round = 0; round < 2; round++) {
                List<CompletableFuture<Generator.Output>> futures = new ArrayList<>();
                for (String p : PROMPTS) {
                    futures.add(batcher.submit(p, options(), null));
                }
                for (int i = 0; i < PROMPTS.length; i++) {
                    assertArrayEquals(expected.get(i), futures.get(i).get().tokens(), PROMPTS[i]);
                }
            }
        }
        assertTrue(gen.prefixCache().reusedTokens() > 0);
    }

    @Test
    void forkedStatesReadOnSeparately() {
        Llama model = GeneratorTest.letters(7);
        LanguageModel.State a = model.newState(1);
        model.next(a, new int[][] {{1, 2, 3}}, null);
        LanguageModel.State b = a.fork();
        float[] fromA = model.next(a, new int[][] {{4}}, null).toArray();
        float[] fromB = model.next(b, new int[][] {{5}}, null).toArray();
        LanguageModel.State c = model.newState(1);
        float[] fresh = model.next(c, new int[][] {{1, 2, 3, 5}}, null).toArray();
        assertArrayEquals(fresh, fromB, 1e-4f);
        LanguageModel.State d = model.newState(1);
        assertArrayEquals(model.next(d, new int[][] {{1, 2, 3, 4}}, null).toArray(), fromA, 1e-4f);
        a.close();
        b.close();
    }

    /** Delegates to a model whose states can be copied but never go back, as Qwen3.5's delta nets mostly can't. */
    private record NoWayBack(LanguageModel model) implements LanguageModel {
        record S(LanguageModel.State inner) implements LanguageModel.State {
            @Override
            public int length() {
                return inner.length();
            }

            @Override
            public LanguageModel.State select(int[] rows) {
                return new S(inner.select(rows));
            }

            @Override
            public LanguageModel.State fork() {
                return new S(inner.fork());
            }

            @Override
            public void close() {
                inner.close();
            }
        }

        @Override
        public int vocabSize() {
            return model.vocabSize();
        }

        @Override
        public LanguageModel.State newState(int batch) {
            return new S(model.newState(batch));
        }

        @Override
        public io.github.zzuegg.brainiac.tensor.Tensor next(LanguageModel.State state, int[][] tokens, boolean[][] padding) {
            return model.next(((S) state).inner(), tokens, padding);
        }
    }

    @Test
    void statesThatCannotGoBackStartFromAShorterOne() {
        Llama llama = GeneratorTest.letters(8);
        PrefixCache cache = new PrefixCache(new NoWayBack(llama), 8);
        int[] base = {1, 2, 3, 4, 5, 6};
        int[] longer = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        int[] other = {1, 2, 3, 4, 5, 6, 7, 2, 2, 2};
        cache.prefill(base).state().close();
        cache.prefill(longer).state().close();
        PrefixCache.Prefill p = cache.prefill(other);   // longer can't go back to 7 tokens: base is used
        assertEquals(base.length, p.reused());
        LanguageModel.State fresh = llama.newState(1);
        float[] expected = llama.next(fresh, new int[][] {other}, null).toArray();
        assertArrayEquals(expected, p.logits().toArray(), 1e-4f);
        p.state().close();
    }

    /** Delegates to a model whose states count 100 bytes a token. */
    private record Sized(LanguageModel model) implements LanguageModel {
        record S(LanguageModel.State inner) implements LanguageModel.State {
            @Override
            public int length() {
                return inner.length();
            }

            @Override
            public LanguageModel.State select(int[] rows) {
                return new S(inner.select(rows));
            }

            @Override
            public LanguageModel.State truncate(int length) {
                return new S(inner.truncate(length));
            }

            @Override
            public LanguageModel.State fork() {
                return new S(inner.fork());
            }

            @Override
            public void close() {
                inner.close();
            }

            @Override
            public long bytes() {
                return 100L * length();
            }
        }

        @Override
        public int vocabSize() {
            return model.vocabSize();
        }

        @Override
        public LanguageModel.State newState(int batch) {
            return new S(model.newState(batch));
        }

        @Override
        public io.github.zzuegg.brainiac.tensor.Tensor next(LanguageModel.State state, int[][] tokens, boolean[][] padding) {
            return model.next(((S) state).inner(), tokens, padding);
        }
    }

    @Test
    void theOldestStatesGoPastTheBytesKept() {
        PrefixCache cache = new PrefixCache(new Sized(GeneratorTest.letters(9)), 8, 1000);
        cache.prefill(new int[] {1, 2, 3, 4, 5, 6}).state().close();
        assertEquals(600, cache.bytes());
        cache.prefill(new int[] {7, 8, 9, 1, 2, 3, 4, 5, 6}).state().close();
        assertEquals(1, cache.size());
        assertEquals(900, cache.bytes());
        PrefixCache.Prefill p = cache.prefill(new int[] {7, 8, 9, 1, 2});
        assertEquals(4, p.reused());
        p.state().close();
        assertTrue(cache.bytes() <= 1000, cache.toString());
        cache.clear();
        assertEquals(0, cache.bytes());
    }

    @Test
    void evictedLeavesArePrunedAndLlamaReportsCacheBytes() {
        Llama llama = GeneratorTest.letters(10);
        // Llama.Cache reports non-zero KV bytes once allocated
        LanguageModel.State s = llama.newState(1);
        llama.next(s, new int[][] {{1, 2, 3}}, null).release();
        assertTrue(s.bytes() > 0, "expected Llama cache bytes > 0");
        s.close();

        // A state larger than maxBytes is skipped cleanly without bloating cache
        PrefixCache tiny = new PrefixCache(new Sized(llama), 4, 250);
        tiny.prefill(new int[] {1, 2, 3}).state().close();
        assertEquals(0, tiny.size());
        assertEquals(0, tiny.bytes());

        // Evicting a longer descendant prunes its dead leaf so the live ancestor is still reused
        PrefixCache cache = new PrefixCache(llama, 2);
        cache.prefill(new int[] {1, 2, 3, 4, 5, 6}).state().close(); // oldest -> will be evicted
        cache.prefill(new int[] {1, 2, 3}).state().close();          // live ancestor (newer)
        cache.prefill(new int[] {9, 8, 7}).state().close();          // evicts {1,2,3,4,5,6}
        assertEquals(2, cache.size());
        PrefixCache.Prefill p = cache.prefill(new int[] {1, 2, 3, 4, 9});
        assertEquals(3, p.reused());
        p.state().close();
    }
}
