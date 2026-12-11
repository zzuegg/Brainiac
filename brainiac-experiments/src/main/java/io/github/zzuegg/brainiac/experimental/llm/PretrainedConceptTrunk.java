package io.github.zzuegg.brainiac.experimental.llm;

import io.github.zzuegg.brainiac.autograd.Var;
import io.github.zzuegg.brainiac.llm.Llama;
import io.github.zzuegg.brainiac.llm.LlamaConfig;
import io.github.zzuegg.brainiac.llm.Rope;
import io.github.zzuegg.brainiac.nn.Activation;
import io.github.zzuegg.brainiac.nn.Dense;
import io.github.zzuegg.brainiac.nn.Functional;
import io.github.zzuegg.brainiac.nn.Init;
import io.github.zzuegg.brainiac.tensor.DType;
import io.github.zzuegg.brainiac.tensor.Shape;
import io.github.zzuegg.brainiac.tensor.Tensor;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;

/**
 * A pretrained Llama-family language model (Llama, Qwen 2 and 3, Mistral) adapted into the
 * trunk of a {@link NextConceptModel}, the way diffusion language models such as Dream are
 * started from an autoregressive checkpoint. The model's transformer blocks are kept with
 * their weights; what changes around them:
 *
 * <ul>
 *   <li>attention is bidirectional: the causal mask is dropped;</li>
 *   <li>the token embedding is replaced by a new layer that maps a level's context vectors
 *       to the hidden size, plus a learned embedding per level, the sum RMS-normalized to
 *       the typical size of the model's own token embeddings, so the first block sees
 *       inputs of the scale it was trained on;</li>
 *   <li>the vocabulary head is replaced by a new layer that scores the level's codes.</li>
 * </ul>
 *
 * <p>Rotary positions count from 0 within each level. With {@code trainBlocks} off only the
 * new layers learn (a cheap probe of how much the frozen model already helps); with it on
 * the whole model is fine-tuned.
 */
public final class PretrainedConceptTrunk implements NextConceptModel.Trunk {
    private final LlamaConfig config;
    private final Map<String, Var> weights;
    private final Rope rope;
    private final DType dtype;
    private final Dense input;
    private final Var levelEmbedding;
    private final Dense head;
    private final boolean trainBlocks;
    private final boolean qkNorm;
    private final float inputScale;

    private PretrainedConceptTrunk(Llama model, int levels, int dim, int codes, boolean trainBlocks, long seed) {
        this.config = model.config();
        LlamaConfig.Extras e = config.extras();
        if (e.moe().present() || e.mla().present() || e.fused() || e.slidingWindow() > 0 || e.postNorms()
                || e.normOffset()) {
            throw new IllegalArgumentException("only plain Llama, Qwen 2/3 and Mistral-style models are supported, not "
                    + config.architecture());
        }
        Map<String, Var> named = new java.util.LinkedHashMap<>(model.namedParameters());
        if (!trainBlocks) {
            named.replaceAll((name, v) -> Var.of(v.value()));   // frozen: no gradients kept for them
        }
        this.weights = named;
        this.rope = new Rope(config.rope());
        this.dtype = model.dtype();
        this.trainBlocks = trainBlocks;
        this.qkNorm = weights.containsKey("model.layers.0.self_attn.q_norm.weight");
        Var embeddings = weights.get("model.embed_tokens.weight");
        this.inputScale = embeddings == null ? 1f : Var.noGrad(() -> Var.of(embeddings.value()).to(DType.FLOAT32)
                .square().mean().sqrt()).value().item();
        SplittableRandom r = new SplittableRandom(seed);
        this.input = new Dense(dim, config.hidden(), Activation.IDENTITY, Init.XAVIER, r);
        this.levelEmbedding = Var.param(Tensor.normal(Shape.of(levels, config.hidden()), 0, 0.02f, r));
        this.head = new Dense(config.hidden(), codes, Activation.IDENTITY, Init.XAVIER, r);
    }

    /**
     * Adapts a loaded model.
     *
     * @param model the pretrained model, for example from {@link Llama#load}
     * @param tokenizer the concept tokenizer whose codes the trunk will score
     * @param trainBlocks whether the model's own weights are fine-tuned too
     * @param seed the seed of the new layers
     * @return the trunk
     */
    public static PretrainedConceptTrunk of(Llama model, ConceptTokenizer tokenizer, boolean trainBlocks, long seed) {
        return new PretrainedConceptTrunk(model, tokenizer.levels().length, tokenizer.dim(), tokenizer.codes(),
                trainBlocks, seed);
    }

    /** @return the base model's shape */
    public LlamaConfig config() {
        return config;
    }

    private Var w(String name) {
        Var v = weights.get(name);
        if (v == null) {
            throw new IllegalStateException("the model has no weight " + name);
        }
        return v;
    }

    private Var linear(Var x, String name) {
        Var y = x.matmul(w(name + ".weight"));
        Var b = weights.get(name + ".bias");
        return b == null ? y : y.add(b);
    }

    private Var rmsNorm(Var x, Var weight) {
        Var x32 = x.to(DType.FLOAT32);
        int last = x.shape().rank() - 1;
        Var y = x32.div(x32.square().mean(last, true).add(config.rmsEps()).sqrt());
        return y.to(x.dtype()).mul(weight);
    }

    @Override
    public Var run(Var context, int level, boolean training) {
        int n = context.shape().dim(0);
        int steps = context.shape().dim(1);
        int hd = config.headDim();
        int[][] positions = new int[n][steps];
        for (int[] row : positions) {
            for (int t = 0; t < steps; t++) {
                row[t] = t;
            }
        }
        Var x = input.forward(context).add(levelEmbedding.slice(0, level, level + 1));
        x = x.div(x.square().mean(2, true).add(1e-6f).sqrt()).mul(inputScale).to(dtype);
        float scale = config.extras().queryScale() > 0 ? config.extras().queryScale() : (float) (1 / Math.sqrt(hd));
        for (int l = 0; l < config.layers(); l++) {
            String p = "model.layers." + l + ".";
            Var h = rmsNorm(x, w(p + "input_layernorm.weight"));
            Var q = linear(h, p + "self_attn.q_proj").reshape(n, steps, config.heads(), hd);
            Var k = linear(h, p + "self_attn.k_proj").reshape(n, steps, config.kvHeads(), hd);
            Var v = linear(h, p + "self_attn.v_proj").reshape(n, steps, config.kvHeads(), hd).permute(0, 2, 1, 3);
            if (qkNorm) {
                q = rmsNorm(q, w(p + "self_attn.q_norm.weight"));
                k = rmsNorm(k, w(p + "self_attn.k_norm.weight"));
            }
            q = rope.apply(q.permute(0, 2, 1, 3), positions);
            k = rope.apply(k.permute(0, 2, 1, 3), positions);
            Var a = Functional.attention(q, k, v, false, scale).permute(0, 2, 1, 3)
                    .reshape(n, steps, config.heads() * hd);
            x = x.add(linear(a, p + "self_attn.o_proj"));
            h = rmsNorm(x, w(p + "post_attention_layernorm.weight"));
            Var gate = linear(h, p + "mlp.gate_proj");
            Var ff = gate.silu().mul(linear(h, p + "mlp.up_proj"));
            x = x.add(linear(ff, p + "mlp.down_proj"));
        }
        x = rmsNorm(x, w("model.norm.weight"));
        return head.forward(x.to(DType.FLOAT32));
    }

    /** @return the parameters of the new input, level and output layers only */
    public List<Var> newParameters() {
        List<Var> p = new ArrayList<>(input.parameters());
        p.add(levelEmbedding);
        p.addAll(head.parameters());
        return p;
    }

    @Override
    public List<Var> parameters() {
        List<Var> p = new ArrayList<>(input.parameters());
        p.add(levelEmbedding);
        p.addAll(head.parameters());
        if (trainBlocks) {
            for (Map.Entry<String, Var> e : weights.entrySet()) {
                String name = e.getKey();
                if (name.startsWith("model.layers.") || name.equals("model.norm.weight")) {
                    p.add(e.getValue());
                }
            }
        }
        return p;
    }
}
