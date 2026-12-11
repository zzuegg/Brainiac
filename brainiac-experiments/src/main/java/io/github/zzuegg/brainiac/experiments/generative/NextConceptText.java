package io.github.zzuegg.brainiac.experiments.generative;

import io.github.zzuegg.brainiac.experimental.llm.BlockDiffusionLm;
import io.github.zzuegg.brainiac.experimental.llm.ConceptTokenizer;
import io.github.zzuegg.brainiac.experimental.llm.MaskedDiffusion;
import io.github.zzuegg.brainiac.experimental.llm.NextConceptModel;
import io.github.zzuegg.brainiac.llm.Sampling;
import io.github.zzuegg.brainiac.nn.Model;
import io.github.zzuegg.brainiac.nn.TransformerBlock;
import io.github.zzuegg.brainiac.train.Optimizer;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.SplittableRandom;

/**
 * Next-Concept Modeling (NCM, <a href="https://arxiv.org/abs/2610.14162">arXiv:2610.14162</a>)
 * against masked diffusion and an autoregressive model on sentences of a small grammar
 * ("owl saw big rat", 576 sentences of up to 15 characters, padded to 16 with an end token).
 * All models train on three quarters of the sentences; the rest are held out, so a sample
 * that is grammatical but not in the training set shows the model composes rather than
 * copies.
 *
 * <p>NCM is a {@link ConceptTokenizer} with levels of 2, 4 and 16 codes and a
 * {@link NextConceptModel} on top: 4 network calls per batch of samples. It is compared
 * with a {@link MaskedDiffusion} of the same width given the same 4 calls and given 16, and
 * with the {@link BlockDiffusionLm} at block size 1 (exactly autoregressive, 16 calls).
 * Reported per model: network calls, the share of samples that are grammatical, the share
 * that are grammatical and held out, and the number of distinct samples.
 */
public final class NextConceptText {
    /** The sequence length. */
    public static final int LENGTH = 16;
    private static final String ALPHABET = " abcdefghijklmnopqrstuvwxyz";
    private static final int EOS = ALPHABET.length();
    private static final int MASK = EOS + 1;
    private static final int VOCAB = MASK + 1;
    private static final int[] LEVELS = {2, 4, 16};
    private static final int WIDTH = 32;
    private static final int SAMPLES = 64;

    private NextConceptText() {
    }

    /**
     * One model's outcome.
     *
     * @param calls network calls per batch of samples
     * @param valid the share of samples that are sentences of the grammar
     * @param novel the share of samples that are sentences of the grammar not in the training set
     * @param distinct the number of distinct samples
     */
    public record Outcome(int calls, double valid, double novel, int distinct) {
    }

    /**
     * The whole run.
     *
     * @param tokenizerAccuracy the tokenizer's token accuracy on held-out sentences, all levels
     * @param coarseAccuracy the same from the first two levels only
     * @param outcomes per model
     */
    public record Report(double tokenizerAccuracy, double coarseAccuracy, Map<String, Outcome> outcomes) {
    }

    /** @return every sentence of the grammar */
    public static List<String> sentences() {
        List<String> out = new ArrayList<>();
        for (String s : new String[] {"cat", "dog", "owl", "fox", "hen", "ant"}) {
            for (String v : new String[] {"saw", "ate", "hid", "met"}) {
                for (String a : new String[] {"", "big ", "odd ", "shy "}) {
                    for (String o : new String[] {"eel", "rat", "bug", "elk", "yak", "cod"}) {
                        out.add(s + " " + v + " " + a + o);
                    }
                }
            }
        }
        return out;
    }

    private static int[] encode(String s) {
        int[] ids = new int[LENGTH];
        Arrays.fill(ids, EOS);
        for (int i = 0; i < s.length(); i++) {
            ids[i] = ALPHABET.indexOf(s.charAt(i));
        }
        return ids;
    }

    private static String decode(int[] ids) {
        StringBuilder sb = new StringBuilder();
        for (int id : ids) {
            if (id >= EOS) {
                break;
            }
            sb.append(ALPHABET.charAt(id));
        }
        return sb.toString();
    }

    private static int[][] batch(List<String> corpus, int n, SplittableRandom r) {
        int[][] out = new int[n][];
        for (int i = 0; i < n; i++) {
            out[i] = encode(corpus.get(r.nextInt(corpus.size())));
        }
        return out;
    }

    private static Outcome score(int[][] samples, int calls, Set<String> grammar, Set<String> train) {
        int valid = 0;
        int novel = 0;
        Set<String> distinct = new HashSet<>();
        for (int[] s : samples) {
            String text = decode(s);
            distinct.add(text);
            if (grammar.contains(text)) {
                valid++;
                novel += train.contains(text) ? 0 : 1;
            }
        }
        return new Outcome(calls, valid / (double) samples.length, novel / (double) samples.length, distinct.size());
    }

    private static double accuracy(ConceptTokenizer tokenizer, int[][] tokens, int levels) {
        int[][] back = tokenizer.decode(tokenizer.encode(tokens), levels);
        int right = 0;
        for (int i = 0; i < tokens.length; i++) {
            for (int j = 0; j < LENGTH; j++) {
                right += back[i][j] == tokens[i][j] ? 1 : 0;
            }
        }
        return right / (double) (tokens.length * LENGTH);
    }

    /**
     * Trains every model on the same training sentences and measures its samples.
     *
     * @param tokenizerSteps training steps of the NCM tokenizer
     * @param steps training steps of the NCM generator and of each baseline
     * @param seed the seed
     * @return the tokenizer's accuracy and the outcome per model
     */
    public static Report run(int tokenizerSteps, int steps, long seed) {
        List<String> all = sentences();
        Set<String> grammar = Set.copyOf(all);
        List<String> shuffled = new ArrayList<>(all);
        Collections.shuffle(shuffled, new java.util.Random(seed));
        List<String> train = shuffled.subList(0, all.size() * 3 / 4);
        List<String> held = shuffled.subList(all.size() * 3 / 4, all.size());
        Set<String> trainSet = Set.copyOf(train);
        SplittableRandom r = new SplittableRandom(seed);

        ConceptTokenizer tokenizer = ConceptTokenizer.of(VOCAB, LENGTH, LEVELS, 32, 8, WIDTH, 2, 2, seed);
        Optimizer tokOpt = Optimizer.adam(3e-3f);
        for (int s = 0; s < tokenizerSteps; s++) {
            tokenizer.loss(batch(train, 32, r), r).loss().backward();
            tokOpt.step(tokenizer.parameters());
            if (s % 50 == 49) {
                tokenizer.restartDeadCodes(batch(train, 128, r));
            }
        }
        int[][] heldTokens = new int[held.size()][];
        for (int i = 0; i < held.size(); i++) {
            heldTokens[i] = encode(held.get(i));
        }
        double tokAcc = accuracy(tokenizer, heldTokens, LEVELS.length);
        double coarseAcc = accuracy(tokenizer, heldTokens, LEVELS.length - 1);

        NextConceptModel ncm = NextConceptModel.of(tokenizer, WIDTH, 2, 2, 0, 0.1f, seed + 1);
        BlockDiffusionLm ar = BlockDiffusionLm.of(VOCAB, MASK, EOS, LENGTH, 1, WIDTH, 2, 2, seed);
        Model.Builder b = Model.sequential().input(LENGTH).embedding(VOCAB, WIDTH).positionalEncoding();
        for (int i = 0; i < 2; i++) {
            b.add(TransformerBlock.of(2).causal(false));
        }
        MaskedDiffusion mdlm = MaskedDiffusion.of(b.dense(VOCAB).seed(seed).build(), VOCAB, MASK);
        Optimizer ncmOpt = Optimizer.adam(3e-3f);
        Optimizer arOpt = Optimizer.adam(3e-3f);
        Optimizer mdOpt = Optimizer.adam(3e-3f);
        for (int s = 0; s < steps; s++) {
            int[][] x = batch(train, 32, r);
            ncm.loss(x, r).backward();
            ncmOpt.step(ncm.parameters());
            ar.loss(x, r).backward();
            arOpt.step(ar.parameters());
            mdlm.loss(x, r).backward();
            mdOpt.step(mdlm.model().parameters());
        }

        Map<String, Outcome> out = new LinkedHashMap<>();
        float temperature = 0.7f;
        out.put("NCM (levels 2/4/16)", score(ncm.sample(SAMPLES, temperature, new SplittableRandom(seed + 4)),
                ncm.calls(), grammar, trainSet));
        Sampling sampling = Sampling.temperature(temperature);
        int few = ncm.calls();
        out.put("masked diffusion, " + few + " steps", score(mdlm.sample(SAMPLES, LENGTH, few, null, sampling,
                new SplittableRandom(seed + 4), null), few, grammar, trainSet));
        out.put("masked diffusion, 16 steps", score(mdlm.sample(SAMPLES, LENGTH, LENGTH, null, sampling,
                new SplittableRandom(seed + 4), null), LENGTH, grammar, trainSet));
        BlockDiffusionLm.Samples arSamples = ar.sample(SAMPLES, 1, sampling, new SplittableRandom(seed + 4));
        out.put("autoregressive", score(arSamples.tokens().toArray(int[][]::new), LENGTH, grammar, trainSet));
        return new Report(tokAcc, coarseAcc, out);
    }

    /**
     * Runs the comparison at a longer budget and prints it.
     *
     * @param args unused
     */
    public static void main(String[] args) {
        Report report = run(1500, 1500, 1);
        System.out.printf("tokenizer accuracy on held-out sentences: %.3f (first two levels: %.3f)%n",
                report.tokenizerAccuracy(), report.coarseAccuracy());
        report.outcomes().forEach((k, v) -> System.out.printf("%-28s calls %2d  valid %.3f  novel %.3f  distinct %d%n",
                k, v.calls(), v.valid(), v.novel(), v.distinct()));
    }
}
