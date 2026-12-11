package io.github.zzuegg.brainiac.experimental.llm;

import io.github.zzuegg.brainiac.autograd.Var;
import io.github.zzuegg.brainiac.nn.Activation;
import io.github.zzuegg.brainiac.nn.Dense;
import io.github.zzuegg.brainiac.nn.Init;
import io.github.zzuegg.brainiac.nn.LayerNorm;
import io.github.zzuegg.brainiac.nn.TransformerBlock;
import io.github.zzuegg.brainiac.tensor.Shape;
import io.github.zzuegg.brainiac.tensor.Tensor;

import java.util.ArrayList;
import java.util.List;
import java.util.SplittableRandom;
import java.util.random.RandomGenerator;

/**
 * Next-Concept Modeling (NCM, Hazy Research, <a href="https://arxiv.org/abs/2610.14162">arXiv:2610.14162</a>):
 * the second stage, a transformer that writes the codes of a frozen {@link ConceptTokenizer}
 * level by level, coarse to fine. Every code of a level is predicted at once from the
 * reconstruction of the coarser levels, pooled to the level's length, so a sequence of
 * {@code K} levels takes {@code K} generator calls and one decoder call however long it is.
 * This is VAR's next-scale prediction carried over to text.
 *
 * <p><b>Training</b> ({@link #loss}) predicts all levels in one forward pass: the inputs of
 * all levels are laid side by side and a block-diagonal attention mask keeps each level to
 * itself, which is exactly what {@link #sample} computes one level at a time. Each level's
 * cross-entropy is weighted by {@code l_k^alpha} (normalized), so {@code alpha = 0} weights
 * every level the same and {@code alpha = 1} every code. <b>Conditioning corruption</b>
 * replaces a share of the coarser codes by random codes before the context is built, so the
 * model learns to repair the slips it will make itself while sampling.
 */
public final class NextConceptModel {
    private final ConceptTokenizer tokenizer;
    private final int[] levels;
    private final int[] offsets;
    private final int total;
    private final int codes;
    private final int dim;
    private final int width;
    private final float alpha;
    private final float corruption;
    private final Dense input;
    private final Var positions;
    private final List<TransformerBlock> blocks = new ArrayList<>();
    private final LayerNorm finalNorm;
    private final Dense head;
    private final Tensor blockDiagonal;

    private NextConceptModel(ConceptTokenizer tokenizer, int width, int layers, int heads, float alpha,
            float corruption, long seed) {
        this.tokenizer = tokenizer;
        this.levels = tokenizer.levels();
        this.codes = tokenizer.codes();
        this.dim = tokenizer.dim();
        this.width = width;
        this.alpha = alpha;
        this.corruption = corruption;
        this.offsets = new int[levels.length];
        int t = 0;
        for (int k = 0; k < levels.length; k++) {
            offsets[k] = t;
            t += levels[k];
        }
        this.total = t;
        SplittableRandom r = new SplittableRandom(seed);
        this.input = new Dense(dim, width, Activation.IDENTITY, Init.XAVIER, r);
        this.positions = Var.param(Tensor.normal(Shape.of(total, width), 0, 0.1f, r));
        TransformerBlock.Spec spec = TransformerBlock.of(heads).causal(false);
        for (int l = 0; l < layers; l++) {
            blocks.add((TransformerBlock) spec.create(Shape.of(total, width), r));
        }
        this.finalNorm = LayerNorm.of(width);
        this.head = new Dense(width, codes, Activation.IDENTITY, Init.XAVIER, r);
        float[] bias = new float[total * total];
        for (int i = 0; i < total; i++) {
            for (int j = 0; j < total; j++) {
                bias[i * total + j] = levelOf(i) == levelOf(j) ? 0 : -1e9f;
            }
        }
        this.blockDiagonal = Tensor.of(Shape.of(total, total), bias);
    }

    /**
     * Creates an untrained generator over a trained tokenizer.
     *
     * @param tokenizer the trained tokenizer; it stays frozen
     * @param width the transformer width
     * @param layers transformer layers
     * @param heads attention heads
     * @param alpha the level weighting exponent: 0 weights levels equally, 1 weights codes equally
     * @param corruption the share of coarser codes replaced by random codes in training
     * @param seed the seed
     * @return the generator
     */
    public static NextConceptModel of(ConceptTokenizer tokenizer, int width, int layers, int heads, float alpha,
            float corruption, long seed) {
        return new NextConceptModel(tokenizer, width, layers, heads, alpha, corruption, seed);
    }

    /** @return the tokenizer */
    public ConceptTokenizer tokenizer() {
        return tokenizer;
    }

    /** @return network calls per generated batch: one per level plus the decoder */
    public int calls() {
        return levels.length + 1;
    }

    /** @return every trainable parameter (the tokenizer's are not among them) */
    public List<Var> parameters() {
        List<Var> p = new ArrayList<>(input.parameters());
        p.add(positions);
        for (TransformerBlock b : blocks) {
            p.addAll(b.parameters());
        }
        p.addAll(finalNorm.parameters());
        p.addAll(head.parameters());
        return p;
    }

    private int levelOf(int position) {
        int k = levels.length - 1;
        while (offsets[k] > position) {
            k--;
        }
        return k;
    }

    /** Runs the transformer on contexts {@code [n, t, dim]} at positions {@code start..start+t}. */
    private Var run(Var context, int start, Tensor bias, boolean training) {
        int t = context.shape().dim(1);
        Var x = input.forward(context).add(positions.slice(0, start, start + t));
        for (TransformerBlock b : blocks) {
            x = b.forward(List.of(x), bias, training);
        }
        return head.forward(finalNorm.forward(x));
    }

    /**
     * The training loss on a batch: the weighted cross-entropy of every level, all levels in
     * one pass.
     *
     * @param tokens sequences of the tokenizer's length
     * @param random the source of the corruption
     * @return the scalar loss, ready for {@code backward()}
     */
    public Var loss(int[][] tokens, RandomGenerator random) {
        int n = tokens.length;
        int[][][] target = tokenizer.encode(tokens);
        double[] weight = new double[levels.length];
        double sum = 0;
        for (int k = 0; k < levels.length; k++) {
            weight[k] = Math.pow(levels[k], alpha);
            sum += weight[k];
        }
        float[] ctx = new float[n * total * dim];
        float[] w = new float[n * total * codes];
        for (int i = 0; i < n; i++) {
            int[][] seen = new int[levels.length][];
            for (int k = 0; k < levels.length; k++) {
                seen[k] = target[i][k].clone();
                for (int p = 0; p < seen[k].length; p++) {
                    if (random.nextFloat() < corruption) {
                        seen[k][p] = random.nextInt(codes);
                    }
                }
            }
            for (int k = 0; k < levels.length; k++) {
                float[] c = tokenizer.context(seen, k);
                System.arraycopy(c, 0, ctx, (i * total + offsets[k]) * dim, c.length);
                for (int p = 0; p < levels[k]; p++) {
                    w[(i * total + offsets[k] + p) * codes + target[i][k][p]] =
                            (float) (weight[k] / sum / levels[k] / n);
                }
            }
        }
        Var logits = run(Var.of(Tensor.of(Shape.of(n, total, dim), ctx)), 0, blockDiagonal, true)
                .reshape(n * total, codes);
        return Activation.LOG_SOFTMAX.forward(logits).mul(Tensor.of(Shape.of(n * total, codes), w)).sum().neg();
    }

    /**
     * Generates codes coarse to fine, one call per level, and decodes them to tokens.
     *
     * @param count the number of sequences
     * @param temperature the sampling temperature of the codes
     * @param random the random source
     * @return the generated token sequences
     */
    public int[][] sample(int count, float temperature, RandomGenerator random) {
        return tokenizer.decode(sampleCodes(count, temperature, random), levels.length);
    }

    /**
     * Generates codes coarse to fine, one call per level.
     *
     * @param count the number of sequences
     * @param temperature the sampling temperature
     * @param random the random source
     * @return {@code codes[sequence][level][position]}
     */
    public int[][][] sampleCodes(int count, float temperature, RandomGenerator random) {
        int[][][] out = new int[count][levels.length][];
        for (int k = 0; k < levels.length; k++) {
            int l = levels[k];
            int level = k;
            float[] ctx = new float[count * l * dim];
            for (int i = 0; i < count; i++) {
                System.arraycopy(tokenizer.context(out[i], k), 0, ctx, i * l * dim, l * dim);
            }
            float[] logits = Var.noGrad(() -> run(Var.of(Tensor.of(Shape.of(count, l, dim), ctx)), offsets[level],
                    null, false)).value().toArray();
            for (int i = 0; i < count; i++) {
                out[i][k] = new int[l];
                for (int p = 0; p < l; p++) {
                    out[i][k][p] = draw(logits, (i * l + p) * codes, codes, temperature, random);
                }
            }
        }
        return out;
    }

    private static int draw(float[] logits, int offset, int limit, float temperature, RandomGenerator random) {
        double max = Double.NEGATIVE_INFINITY;
        for (int v = 0; v < limit; v++) {
            max = Math.max(max, logits[offset + v] / temperature);
        }
        double[] p = new double[limit];
        double sum = 0;
        for (int v = 0; v < limit; v++) {
            p[v] = Math.exp(logits[offset + v] / temperature - max);
            sum += p[v];
        }
        double u = random.nextDouble() * sum;
        for (int v = 0; v < limit; v++) {
            u -= p[v];
            if (u <= 0) {
                return v;
            }
        }
        return limit - 1;
    }
}
