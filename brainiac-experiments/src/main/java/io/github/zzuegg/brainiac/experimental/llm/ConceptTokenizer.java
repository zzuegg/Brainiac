package io.github.zzuegg.brainiac.experimental.llm;

import io.github.zzuegg.brainiac.autograd.Var;
import io.github.zzuegg.brainiac.experimental.nn.VectorQuantizer;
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
 * The first stage of Next-Concept Modeling (NCM, Hazy Research,
 * <a href="https://arxiv.org/abs/2610.14162">arXiv:2610.14162</a>): a multiscale residual
 * VQ-VAE for text. It describes a sequence of {@code L} tokens by {@code K} levels of
 * discrete "concept" codes whose lengths grow from coarse to fine,
 * {@code l_1 < l_2 < ... < l_K}, each dividing {@code L}.
 *
 * <p>A bidirectional transformer encodes the tokens into vectors {@code z [L, d]}. Level
 * {@code k} average-pools the residual that the coarser levels left down to {@code l_k}
 * positions, snaps each to the nearest entry of its own codebook, repeats the codes back to
 * full length and subtracts them. The decoder, a second bidirectional transformer, reads
 * the sum of the repeated codes and predicts the tokens. It is the text counterpart of
 * {@link io.github.zzuegg.brainiac.experimental.nn.MultiScaleVqTokenizer}, but learned end
 * to end with straight-through gradients.
 *
 * <p><b>Nested dropout</b>: during training each sequence decodes from only its first
 * {@code c} levels, {@code c} drawn at random (all levels a set share of the time, half by
 * default, see {@link #fullShare}), so that every
 * prefix of the levels is a usable coarse description and the early levels carry the most
 * information. The {@link NextConceptModel} generator relies on that.
 */
public final class ConceptTokenizer {
    private final int vocabulary;
    private final int length;
    private final int[] levels;
    private final int codes;
    private final int dim;
    private final int width;
    private final Var embedding;
    private final Var encoderPositions;
    private final Var decoderPositions;
    private final List<TransformerBlock> encoder = new ArrayList<>();
    private final List<TransformerBlock> decoder = new ArrayList<>();
    private final Dense toCode;
    private final Dense fromCode;
    private final LayerNorm finalNorm;
    private final Dense head;
    private final List<VectorQuantizer> codebooks = new ArrayList<>();
    private boolean initialized;
    private float[][] hostCodebooks;
    private float fullShare = 0.5f;

    /**
     * What one training step measured.
     *
     * @param loss the total loss, ready for {@code backward()}
     * @param reconstruction the token cross-entropy
     */
    public record Step(Var loss, double reconstruction) {
    }

    private ConceptTokenizer(int vocabulary, int length, int[] levels, int codes, int dim, int width, int layers,
            int heads, long seed) {
        if (levels.length < 1 || levels[levels.length - 1] != length) {
            throw new IllegalArgumentException("the last level must have the full length " + length);
        }
        for (int k = 0; k < levels.length; k++) {
            if (length % levels[k] != 0 || (k > 0 && levels[k] <= levels[k - 1])) {
                throw new IllegalArgumentException("levels must grow and divide the length " + length);
            }
        }
        this.vocabulary = vocabulary;
        this.length = length;
        this.levels = levels.clone();
        this.codes = codes;
        this.dim = dim;
        this.width = width;
        SplittableRandom r = new SplittableRandom(seed + 1);
        this.embedding = Var.param(Tensor.normal(Shape.of(vocabulary, width), 0, 0.1f, r));
        this.encoderPositions = Var.param(Tensor.normal(Shape.of(length, width), 0, 0.1f, r));
        this.decoderPositions = Var.param(Tensor.normal(Shape.of(length, width), 0, 0.1f, r));
        TransformerBlock.Spec block = TransformerBlock.of(heads).causal(false);
        for (int l = 0; l < layers; l++) {
            encoder.add((TransformerBlock) block.create(Shape.of(length, width), r));
            decoder.add((TransformerBlock) block.create(Shape.of(length, width), r));
        }
        this.toCode = new Dense(width, dim, Activation.IDENTITY, Init.XAVIER, r);
        this.fromCode = new Dense(dim, width, Activation.IDENTITY, Init.XAVIER, r);
        this.finalNorm = LayerNorm.of(width);
        this.head = new Dense(width, vocabulary, Activation.IDENTITY, Init.XAVIER, r);
        for (int k = 0; k < levels.length; k++) {
            codebooks.add(VectorQuantizer.of(codes, dim, 0.25f, seed + 10 + k));
        }
    }

    /**
     * Creates an untrained tokenizer.
     *
     * @param vocabulary the number of token ids
     * @param length the sequence length {@code L}
     * @param levels the level lengths, increasing, each dividing {@code L}, the last equal to it
     * @param codes the codebook size of every level
     * @param dim the code vector size
     * @param width the transformer width
     * @param layers transformer layers in the encoder and in the decoder
     * @param heads attention heads
     * @param seed the seed
     * @return the tokenizer
     */
    public static ConceptTokenizer of(int vocabulary, int length, int[] levels, int codes, int dim, int width,
            int layers, int heads, long seed) {
        return new ConceptTokenizer(vocabulary, length, levels, codes, dim, width, layers, heads, seed);
    }

    /**
     * Sets how often a training sequence decodes from all levels; otherwise it decodes from a
     * uniformly drawn prefix. Lower values push more information into the coarse levels.
     *
     * @param share the share, from 0 to 1
     * @return this tokenizer
     */
    public ConceptTokenizer fullShare(float share) {
        if (share < 0 || share > 1) {
            throw new IllegalArgumentException("share must be between 0 and 1, got " + share);
        }
        this.fullShare = share;
        return this;
    }

    /** @return the level lengths */
    public int[] levels() {
        return levels.clone();
    }

    /** @return the codebook size of every level */
    public int codes() {
        return codes;
    }

    /** @return the code vector size */
    public int dim() {
        return dim;
    }

    /** @return the sequence length */
    public int length() {
        return length;
    }

    /** @return every trainable parameter */
    public List<Var> parameters() {
        List<Var> p = new ArrayList<>(List.of(embedding, encoderPositions, decoderPositions));
        for (TransformerBlock b : encoder) {
            p.addAll(b.parameters());
        }
        for (TransformerBlock b : decoder) {
            p.addAll(b.parameters());
        }
        p.addAll(toCode.parameters());
        p.addAll(fromCode.parameters());
        p.addAll(finalNorm.parameters());
        p.addAll(head.parameters());
        for (VectorQuantizer q : codebooks) {
            p.addAll(q.parameters());
        }
        return p;
    }

    private static Tensor ids(int[][] tokens, int length) {
        float[] v = new float[tokens.length * length];
        for (int i = 0; i < tokens.length; i++) {
            for (int j = 0; j < length; j++) {
                v[i * length + j] = tokens[i][j];
            }
        }
        return Tensor.of(Shape.of(tokens.length * length), v);
    }

    private static Var blocks(List<TransformerBlock> stack, Var x, boolean training) {
        for (TransformerBlock b : stack) {
            x = b.forward(List.of(x), training);
        }
        return x;
    }

    /** Encodes tokens to {@code z [n, L, dim]}. */
    private Var encode(int[][] tokens, boolean training) {
        int n = tokens.length;
        Var x = embedding.gather(0, ids(tokens, length).to(embedding.value().device())).reshape(n, length, width).add(encoderPositions);
        return toCode.forward(blocks(encoder, x, training));
    }

    /** Decodes a reconstruction {@code [n, L, dim]} to logits {@code [n * L, vocabulary]}. */
    private Var decode(Var reconstruction, boolean training) {
        int n = reconstruction.shape().dim(0);
        Var x = fromCode.forward(reconstruction).add(decoderPositions);
        return head.forward(finalNorm.forward(blocks(decoder, x, training))).reshape(n * length, vocabulary);
    }

    private Var pool(Var r, int level) {
        int n = r.shape().dim(0);
        int l = levels[level];
        return r.reshape(n, l, length / l, dim).mean(2, false);
    }

    /** Seeds every codebook with k-means++ on the pooled residuals of a batch, level by level. */
    private void initialize(int[][] tokens) {
        Var.noGrad(() -> {
            Var r = encode(tokens, false);
            int n = tokens.length;
            for (int k = 0; k < levels.length; k++) {
                Var pooled = pool(r, k).reshape(n * levels[k], dim);
                codebooks.get(k).initialize(pooled.value());
                Var q = codebooks.get(k).lookup(codebooks.get(k).nearest(pooled.value()));
                r = r.sub(q.reshape(n, levels[k], dim).repeatInterleave(length / levels[k], 1));
            }
            return null;
        });
        initialized = true;
    }

    /**
     * The training loss on a batch: token cross-entropy from a random prefix of the levels
     * (nested dropout) plus the codebook and commitment losses. The first call seeds the
     * codebooks from the batch.
     *
     * @param tokens sequences of {@code L} tokens
     * @param random the source of the cutoffs
     * @return the loss and what it measured
     */
    public Step loss(int[][] tokens, RandomGenerator random) {
        if (!initialized) {
            initialize(tokens);
        }
        hostCodebooks = null;   // the codebooks are about to change
        int n = tokens.length;
        int levelCount = levels.length;
        int[] cutoff = new int[n];
        for (int i = 0; i < n; i++) {
            // (a coin flip at the default share keeps runs from before the share was settable reproducible)
            boolean full = fullShare == 0.5f ? random.nextBoolean() : random.nextFloat() < fullShare;
            cutoff[i] = full ? levelCount : 1 + random.nextInt(levelCount);
        }
        Var r = encode(tokens, true);
        Var reconstruction = null;
        Var vqLoss = null;
        for (int k = 0; k < levelCount; k++) {
            VectorQuantizer.Result q = codebooks.get(k).quantize(pool(r, k).reshape(n * levels[k], dim));
            Var up = q.output().reshape(n, levels[k], dim).repeatInterleave(length / levels[k], 1);
            r = r.sub(up);
            float[] keep = new float[n];
            for (int i = 0; i < n; i++) {
                keep[i] = k < cutoff[i] ? 1 : 0;
            }
            Var kept = up.mul(Tensor.of(Shape.of(n, 1, 1), keep));
            reconstruction = reconstruction == null ? kept : reconstruction.add(kept);
            vqLoss = vqLoss == null ? q.loss() : vqLoss.add(q.loss());
        }
        Var logits = decode(reconstruction, true);
        Tensor targets = ids(tokens, length).reshape(n * length, 1).to(logits.value().device());
        Var ce = logits.logSoftmax(1).takeAlong(targets).mean().neg();
        return new Step(ce.add(vqLoss), ce.value().item());
    }

    /**
     * The share of tokens that survive encoding and decoding with the first levels.
     *
     * @param tokens sequences of {@code L} tokens
     * @param count how many levels to decode from
     * @return the token accuracy
     */
    public double accuracy(int[][] tokens, int count) {
        int[][] back = decode(encode(tokens), count);
        long right = 0;
        for (int i = 0; i < tokens.length; i++) {
            for (int j = 0; j < length; j++) {
                right += back[i][j] == tokens[i][j] ? 1 : 0;
            }
        }
        return right / (double) (tokens.length * (long) length);
    }

    /**
     * Re-seeds the codes of every level that no sequence used since the last call from the
     * pooled residuals of a batch, the usual cure for codebook collapse.
     *
     * @param tokens a batch of sequences
     * @return the number of codes restarted over all levels
     */
    public int restartDeadCodes(int[][] tokens) {
        hostCodebooks = null;
        return Var.noGrad(() -> {
            Var r = encode(tokens, false);
            int n = tokens.length;
            int restarted = 0;
            for (int k = 0; k < levels.length; k++) {
                Var pooled = pool(r, k).reshape(n * levels[k], dim);
                restarted += codebooks.get(k).restartDeadCodes(pooled.value());
                Var q = codebooks.get(k).lookup(codebooks.get(k).nearest(pooled.value()));
                r = r.sub(q.reshape(n, levels[k], dim).repeatInterleave(length / levels[k], 1));
            }
            return restarted;
        });
    }

    /**
     * Encodes sequences into their codes.
     *
     * @param tokens sequences of {@code L} tokens
     * @return {@code codes[sequence][level][position]}
     */
    public int[][][] encode(int[][] tokens) {
        return Var.noGrad(() -> {
            int n = tokens.length;
            Var r = encode(tokens, false);
            int[][][] out = new int[n][levels.length][];
            for (int k = 0; k < levels.length; k++) {
                Var pooled = pool(r, k).reshape(n * levels[k], dim);
                int[] c = codebooks.get(k).nearest(pooled.value());
                for (int i = 0; i < n; i++) {
                    out[i][k] = java.util.Arrays.copyOfRange(c, i * levels[k], (i + 1) * levels[k]);
                }
                Var q = codebooks.get(k).lookup(c);
                r = r.sub(q.reshape(n, levels[k], dim).repeatInterleave(length / levels[k], 1));
            }
            return out;
        });
    }

    private float[] hostCodebook(int level) {
        float[][] cached = hostCodebooks;
        if (cached == null) {
            cached = new float[levels.length][];
            for (int k = 0; k < levels.length; k++) {
                cached[k] = codebooks.get(k).codebook().value().toArray();
            }
            hostCodebooks = cached;
        }
        return cached[level];
    }

    /**
     * Adds the repeated code vectors of the first {@code count} levels.
     *
     * @param codes {@code codes[level][position]} for at least {@code count} levels
     * @param count how many levels to use
     * @return the reconstruction {@code [L * dim]}, row-major
     */
    public float[] reconstruction(int[][] codes, int count) {
        float[] acc = new float[length * dim];
        for (int k = 0; k < count; k++) {
            float[] book = hostCodebook(k);
            int repeat = length / levels[k];
            for (int p = 0; p < length; p++) {
                int code = codes[k][p / repeat];
                for (int d = 0; d < dim; d++) {
                    acc[p * dim + d] += book[code * dim + d];
                }
            }
        }
        return acc;
    }

    /**
     * What a next-concept generator sees when it writes level {@code level}: the
     * reconstruction from all coarser levels, average-pooled to that level's length (zeros
     * for the first level).
     *
     * @param codes {@code codes[level][position]} for at least the coarser levels
     * @param level the level about to be written
     * @return {@code [levels[level] * dim]}, row-major
     */
    public float[] context(int[][] codes, int level) {
        float[] full = reconstruction(codes, level);
        int l = levels[level];
        int block = length / l;
        float[] out = new float[l * dim];
        for (int p = 0; p < length; p++) {
            for (int d = 0; d < dim; d++) {
                out[(p / block) * dim + d] += full[p * dim + d] / block;
            }
        }
        return out;
    }

    /**
     * Decodes codes to tokens by taking the most likely token at every position.
     *
     * @param codes {@code codes[sequence][level][position]}
     * @param count how many levels to use, from the coarsest
     * @return the token sequences
     */
    public int[][] decode(int[][][] codes, int count) {
        return Var.noGrad(() -> {
            int n = codes.length;
            float[] rec = new float[n * length * dim];
            for (int i = 0; i < n; i++) {
                System.arraycopy(reconstruction(codes[i], count), 0, rec, i * length * dim, length * dim);
            }
            float[] best = decode(Var.of(Tensor.of(Shape.of(n, length, dim), rec)), false).value().argmax(1).toArray();
            int[][] out = new int[n][length];
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < length; j++) {
                    out[i][j] = (int) best[i * length + j];
                }
            }
            return out;
        });
    }
}
