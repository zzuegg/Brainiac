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
 * <p>The network that reads a level's context and scores its codes is a {@link Trunk}: by
 * default a small bidirectional transformer ({@link #of}), or a pretrained language model
 * with its causal mask removed and new input and output layers ({@link #pretrained}).
 *
 * <p><b>Training</b> ({@link #loss}) scores every level of every sequence. Each level sees
 * only itself and the context of the coarser levels, the same as the paper's single pass
 * with a block-diagonal attention mask, here computed one level at a time. Each level's
 * cross-entropy is weighted by {@code l_k^alpha} (normalized), so {@code alpha = 0} weights
 * every level the same and {@code alpha = 1} every code. <b>Conditioning corruption</b>
 * replaces a share of the coarser codes by random codes before the context is built, so the
 * model learns to repair the slips it will make itself while sampling.
 */
public final class NextConceptModel {
    private final ConceptTokenizer tokenizer;
    private final int[] levels;
    private final int codes;
    private final int dim;
    private final float alpha;
    private final float corruption;
    private final Trunk trunk;

    /**
     * The network of a {@link NextConceptModel}: it maps one level's context to code scores.
     */
    public interface Trunk {
        /**
         * Scores the codes of one level.
         *
         * @param context the pooled reconstruction of the coarser levels, {@code [n, l_k, dim]}
         * @param level the level {@code k}
         * @param training whether this is a training pass
         * @return logits {@code [n, l_k, codes]}, float32
         */
        Var run(Var context, int level, boolean training);

        /** @return the parameters to train */
        List<Var> parameters();
    }

    private NextConceptModel(ConceptTokenizer tokenizer, Trunk trunk, float alpha, float corruption) {
        this.tokenizer = tokenizer;
        this.levels = tokenizer.levels();
        this.codes = tokenizer.codes();
        this.dim = tokenizer.dim();
        this.alpha = alpha;
        this.corruption = corruption;
        this.trunk = trunk;
    }

    /** The default trunk: a small bidirectional transformer with a learned position per code of every level. */
    private static final class SmallTrunk implements Trunk {
        private final Dense input;
        private final Var positions;
        private final int[] offsets;
        private final List<TransformerBlock> blocks = new ArrayList<>();
        private final LayerNorm finalNorm;
        private final Dense head;

        SmallTrunk(int[] levels, int dim, int codes, int width, int layers, int heads, long seed) {
            offsets = new int[levels.length];
            int total = 0;
            for (int k = 0; k < levels.length; k++) {
                offsets[k] = total;
                total += levels[k];
            }
            SplittableRandom r = new SplittableRandom(seed);
            input = new Dense(dim, width, Activation.IDENTITY, Init.XAVIER, r);
            positions = Var.param(Tensor.normal(Shape.of(total, width), 0, 0.1f, r));
            TransformerBlock.Spec spec = TransformerBlock.of(heads).causal(false);
            for (int l = 0; l < layers; l++) {
                blocks.add((TransformerBlock) spec.create(Shape.of(total, width), r));
            }
            finalNorm = LayerNorm.of(width);
            head = new Dense(width, codes, Activation.IDENTITY, Init.XAVIER, r);
        }

        @Override
        public Var run(Var context, int level, boolean training) {
            int t = context.shape().dim(1);
            Var x = input.forward(context).add(positions.slice(0, offsets[level], offsets[level] + t));
            for (TransformerBlock b : blocks) {
                x = b.forward(List.of(x), training);
            }
            return head.forward(finalNorm.forward(x));
        }

        @Override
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
        int[] levels = tokenizer.levels();
        return new NextConceptModel(tokenizer,
                new SmallTrunk(levels, tokenizer.dim(), tokenizer.codes(), width, layers, heads, seed), alpha,
                corruption);
    }

    /**
     * Creates a generator whose trunk is a pretrained Llama-family language model (Llama,
     * Qwen 2 and 3, Mistral): see {@link PretrainedConceptTrunk}.
     *
     * @param tokenizer the trained tokenizer; it stays frozen
     * @param trunk the adapted language model
     * @param alpha the level weighting exponent
     * @param corruption the share of coarser codes replaced by random codes in training
     * @return the generator
     */
    public static NextConceptModel pretrained(ConceptTokenizer tokenizer, PretrainedConceptTrunk trunk, float alpha,
            float corruption) {
        return new NextConceptModel(tokenizer, trunk, alpha, corruption);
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
        return trunk.parameters();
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
        return loss(tokens, random, corruption, true);
    }

    /**
     * The weighted code cross-entropy on held-out sequences, without corruption or gradients.
     *
     * @param tokens sequences of the tokenizer's length
     * @return the loss in nats per code, levels weighted as in training
     */
    public double validationLoss(int[][] tokens) {
        return Var.noGrad(() -> loss(tokens, new SplittableRandom(0), 0, false)).value().item();
    }

    private Var loss(int[][] tokens, RandomGenerator random, float corruption, boolean training) {
        int n = tokens.length;
        int[][][] target = tokenizer.encode(tokens);
        double[] weight = new double[levels.length];
        double sum = 0;
        for (int k = 0; k < levels.length; k++) {
            weight[k] = Math.pow(levels[k], alpha);
            sum += weight[k];
        }
        int[][][] seen = new int[n][levels.length][];
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < levels.length; k++) {
                seen[i][k] = target[i][k].clone();
                for (int p = 0; p < seen[i][k].length; p++) {
                    if (random.nextFloat() < corruption) {
                        seen[i][k][p] = random.nextInt(codes);
                    }
                }
            }
        }
        Var total = null;
        for (int k = 0; k < levels.length; k++) {
            int l = levels[k];
            float[] ctx = new float[n * l * dim];
            float[] idx = new float[n * l];
            for (int i = 0; i < n; i++) {
                System.arraycopy(tokenizer.context(seen[i], k), 0, ctx, i * l * dim, l * dim);
                for (int p = 0; p < l; p++) {
                    idx[i * l + p] = target[i][k][p];
                }
            }
            Var logits = trunk.run(Var.of(Tensor.of(Shape.of(n, l, dim), ctx)), k, training).reshape(n * l, codes);
            Var ce = logits.logSoftmax(1).takeAlong(Tensor.of(Shape.of(n * l, 1), idx).to(logits.value().device()))
                    .mean().neg().mul((float) (weight[k] / sum));
            total = total == null ? ce : total.add(ce);
        }
        return total;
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
            float[] logits = Var.noGrad(() -> trunk.run(Var.of(Tensor.of(Shape.of(count, l, dim), ctx)), level, false))
                    .value().toArray();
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
