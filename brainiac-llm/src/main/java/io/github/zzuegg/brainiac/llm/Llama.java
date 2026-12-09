package io.github.zzuegg.brainiac.llm;

import io.github.zzuegg.brainiac.autograd.Var;
import io.github.zzuegg.brainiac.io.Gguf;
import io.github.zzuegg.brainiac.io.GgufWriter;
import io.github.zzuegg.brainiac.io.Json;
import io.github.zzuegg.brainiac.io.PretrainedTokenizer;
import io.github.zzuegg.brainiac.io.SafeTensors;
import io.github.zzuegg.brainiac.io.WeightSource;
import io.github.zzuegg.brainiac.nn.Activation;
import io.github.zzuegg.brainiac.nn.Functional;
import io.github.zzuegg.brainiac.nn.HotCache;
import io.github.zzuegg.brainiac.tensor.DType;
import io.github.zzuegg.brainiac.tensor.Device;
import io.github.zzuegg.brainiac.tensor.Kernel;
import io.github.zzuegg.brainiac.tensor.Shape;
import io.github.zzuegg.brainiac.tensor.Tensor;
import io.github.zzuegg.brainiac.tensor.spi.ActivationOp;
import io.github.zzuegg.brainiac.tensor.spi.GgmlBlocks;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.SplittableRandom;

/**
 * A Llama-family decoder: token embeddings, then blocks of RMSNorm, grouped-query
 * self-attention with rotary positions and a SwiGLU feed-forward network, each added to a
 * residual stream, then a final RMSNorm and the output projection.
 *
 * <p>It loads published weights: a Hugging Face model directory ({@code config.json} and
 * safetensors, Llama 2 and 3, Mistral, Qwen 2 and their fine-tunes) or a GGUF file, where
 * {@code Q8_0} and {@code Q4_0} matrices stay packed. Its outputs match transformers'.
 * Weights loaded as tensors are trainable {@link Var}s, named as in the Hugging Face files.
 *
 * <pre>{@code
 * Llama model = Llama.load(Path.of("Qwen2.5-0.5B-Instruct"), Device.gpu(), DType.BFLOAT16);
 * PretrainedTokenizer tok = PretrainedTokenizer.load(Path.of("Qwen2.5-0.5B-Instruct"));
 * String reply = Generator.of(model, tok).generate(tok.applyChatTemplate(messages, true),
 *         Sampling.defaults().temperature(0.7f).maxTokens(200));
 * }</pre>
 */
public final class Llama implements LanguageModel {

    /**
     * A projection {@code x W + b} with {@code W} stored {@code [in, out]}: transposed once
     * from Hugging Face's {@code [out, in]} when loading, so no step copies it.
     */
    private static final class Linear {
        private Var weight;
        private Var bias;
        /** Low-rank adapter {@code [in, rank]} and {@code [rank, out]}, or null. */
        private Var loraA;
        private Var loraB;
        private float loraScale;
        /** Whether the weight and bias are constants: only the adapter learns. */
        private boolean frozen;
        /** The file blocks a weight read in place multiplies from, or null. */
        private GgmlBlocks mapped;
        /** For a weight read in place: reads it from the file again, for a device and type, as loading does. */
        private java.util.function.BiFunction<Device, DType, Tensor> reload;

        Linear(Var weight, Var bias) {
            this.weight = weight;
            this.bias = bias;
        }

        Var weight() {
            return weight;
        }

        Var base() {
            return frozen ? Var.of(weight.value()) : weight;
        }

        Var bias() {
            return bias;
        }

        Var apply(Var x) {
            Var y = x.matmul(frozen ? Var.of(weight.value()) : weight);
            if (bias != null) {
                y = y.add(frozen ? Var.of(bias.value()) : bias);
            }
            if (loraA != null) {
                y = y.add(x.matmul(loraA).matmul(loraB).mul(loraScale));
            }
            return y;
        }
    }

    /** Hugging Face's {@code [out, in]} matrix as {@code [in, out]}, freeing the original. */
    private static Tensor inOut(Tensor outIn) {
        Tensor t = outIn.transpose();
        Tensor.evaluate(List.of(t));
        outIn.release();
        return t;
    }

    /**
     * A block's weights. Q, k, v, gate and up are null where the model keeps them joined
     * ({@link Fused}); the q/k and post norms are null where the family has none.
     */
    private record Block(Var attnNorm, Linear q, Linear k, Linear v, Linear o, Var ffnNorm, Linear gate, Linear up,
            Linear down, Var qNorm, Var kNorm, Var postAttnNorm, Var postFfnNorm, Experts experts, Latent latent,
            Var sinks) {
    }

    /**
     * A block's latent attention (DeepSeek): the query's down projection, norm and up
     * projection (null where the block's {@code q} projects directly), the key and value
     * latent with the shared rotary key, its norm, and the latent's up projection to each
     * head's key and value.
     */
    private record Latent(Linear qA, Var qANorm, Linear qB, Linear kvA, Var kvANorm, Linear kvB) {
    }

    /** The latent attention's projections, by Hugging Face module name below {@code self_attn.}. */
    private static List<String> latentNames(LlamaConfig c) {
        return c.extras().mla().qRank() > 0
                ? List.of("self_attn.q_a_proj", "self_attn.q_b_proj", "self_attn.kv_a_proj_with_mqa",
                        "self_attn.kv_b_proj", "self_attn.o_proj")
                : List.of("self_attn.q_proj", "self_attn.kv_a_proj_with_mqa", "self_attn.kv_b_proj", "self_attn.o_proj");
    }

    /**
     * A block's mixture of experts: the router, each expert's gate, up and down projections,
     * an optional shared expert with (Qwen 2) or without (DeepSeek) its sigmoid gate, and the
     * per-expert bias that DeepSeek-V3 adds to the scores it picks by.
     */
    private record Experts(Linear router, Linear[] gate, Linear[] up, Linear[] down, Linear sharedGate,
            Linear sharedUp, Linear sharedDown, Linear sharedScale, Var choiceBias) {
    }

    /** The module prefix of a block's experts, and its names for gate, up and down. */
    private static String[] expertNames(LlamaConfig c) {
        return c.architecture().equals("mixtral")
                ? new String[] {"block_sparse_moe.", "w1", "w3", "w2"}
                : new String[] {"mlp.", "gate_proj", "up_proj", "down_proj"};
    }

    /** The shared expert's module: DeepSeek's {@code shared_experts} or Qwen 2's {@code shared_expert}. */
    private static String sharedName(LlamaConfig c) {
        return c.extras().moe().routing().sharedGated() ? "mlp.shared_expert." : "mlp.shared_experts.";
    }

    /** The selection bias of a block's router (DeepSeek-V3), by Hugging Face name. */
    private static String choiceBiasName(int layer) {
        return "model.layers." + layer + ".mlp.gate.e_score_correction_bias";
    }

    private static Experts experts(LlamaConfig c, Map<String, Linear> linears, Map<String, Var> named, int layer) {
        LlamaConfig.Moe moe = c.extras().moe();
        if (!moe.in(layer)) {
            return null;
        }
        String p = "model.layers." + layer + ".";
        String[] n = expertNames(c);
        Linear[] gate = new Linear[moe.experts()];
        Linear[] up = new Linear[moe.experts()];
        Linear[] down = new Linear[moe.experts()];
        for (int e = 0; e < moe.experts(); e++) {
            String x = p + n[0] + "experts." + e + ".";
            gate[e] = linears.get(x + n[1]);
            up[e] = linears.get(x + n[2]);
            down[e] = linears.get(x + n[3]);
        }
        boolean shared = moe.sharedFfn() > 0;
        String sh = p + sharedName(c);
        return new Experts(linears.get(p + n[0] + "gate"), gate, up, down,
                shared ? linears.get(sh + "gate_proj") : null,
                shared ? linears.get(sh + "up_proj") : null,
                shared ? linears.get(sh + "down_proj") : null,
                shared && moe.routing().sharedGated() ? linears.get(p + "mlp.shared_expert_gate") : null,
                moe.routing().sigmoid() ? need(named, choiceBiasName(layer)) : null);
    }

    private final LlamaConfig config;
    private final Device device;
    private final DType dtype;
    private final Rope rope;
    /** The rotation of local (sliding-window) layers when it differs, or null. */
    private final Rope localRope;
    private final Var embed;
    private final Linear lmHead;
    private Var norm;
    private final List<Block> blocks;
    /** Per block, its device and type after {@link #offload}; null while all are on {@code device}. */
    private Device[] layerDevice;
    private DType[] layerType;
    /** Where the final norm and output layer run, and their type. */
    private Device headDevice;
    private DType headType;
    /** A tied output layer's copy of the embeddings on {@code headDevice}, or null. */
    private Var tiedOnHead;
    private final Map<String, Var> named;
    private final Map<String, Linear> linears;
    /** Whether the embeddings and norms are constants (see {@link #addLora}). */
    private boolean frozen;
    /** Per block, the joined projections of {@link #fuseProjections()}, or null. */
    private Fused[] fused;
    /** Per block, whether {@link #foldNorms()} folded the attention query scale into {@code q}. */
    private boolean[] qScaled;
    /** Shared unit weights for fused RMSNorm kernels after {@link #foldNorms()} folded norm weights. */
    private final Map<String, Tensor> unitWeights = new java.util.concurrent.ConcurrentHashMap<>();

    /** Randomized Walsh-Hadamard transform along the last axis (H*D when ints[1]==0, D*H when ints[1]!=0). */
    private static final Kernel HADAMARD = Kernel.of("llama_hadamard", 1, """
            shared float sh[GROUP];
            float rademacher(uint i) {
                uint m = i ^ 0x5bf03635u;
                m *= 0x85ebca6bu;
                m ^= m >> 13;
                m *= 0xc2b2ae35u;
                m ^= m >> 16;
                return (m & 1u) == 0u ? 1.0 : -1.0;
            }
            void main() {
                uint g = gid();
                uint l = gl_LocalInvocationID.x;
                uint b = uint(p.ints[0]);
                bool inv = p.ints[1] != 0;
                float scale = inversesqrt(float(b));
                float sgn = rademacher(l & (b - 1u));
                float x = g < p.n ? float(LOAD(p.x0, g)) : 0.0;
                sh[l] = inv ? x : x * sgn;
                barrier();
                for (uint h = 1u; h < b; h <<= 1) {
                    float v = (l & h) == 0u ? sh[l] + sh[l + h] : sh[l - h] - sh[l];
                    barrier();
                    sh[l] = v;
                    barrier();
                }
                if (g < p.n) {
                    STORE(p.y, g, ACC(sh[l] * scale * (inv ? sgn : 1.0)));
                }
            }""", (in, out, ints, floats) -> {
                int b = ints[0];
                boolean inv = ints[1] != 0;
                float scale = (float) (1.0 / Math.sqrt(b));
                float[] sgn = new float[b];
                for (int i = 0; i < b; i++) {
                    int m = i ^ 0x5bf03635;
                    m *= 0x85ebca6b;
                    m ^= m >>> 13;
                    m *= 0xc2b2ae35;
                    m ^= m >>> 16;
                    sgn[i] = (m & 1) == 0 ? 1.0f : -1.0f;
                }
                float[] buf = new float[b];
                for (int o = 0; o < out.length; o += b) {
                    for (int i = 0; i < b; i++) {
                        float x = (float) in[0][o + i];
                        buf[i] = inv ? x : x * sgn[i];
                    }
                    for (int h = 1; h < b; h <<= 1) {
                        for (int i = 0; i < b; i += h << 1) {
                            for (int j = i; j < i + h; j++) {
                                float x = buf[j];
                                float y = buf[j + h];
                                buf[j] = x + y;
                                buf[j + h] = x - y;
                            }
                        }
                    }
                    for (int i = 0; i < b; i++) {
                        out[o + i] = buf[i] * scale * (inv ? sgn[i] : 1.0f);
                    }
                }
            });

    private static Tensor hadamard(Tensor x, int b, boolean inverse) {
        return Tensor.custom(HADAMARD, x.shape(), x.dtype(), new int[] {b, inverse ? 1 : 0}, new float[0], x);
    }

    private Tensor unitWeight(Device dev, DType type, int width) {
        String key = dev + ":" + type + ":" + width;
        return unitWeights.computeIfAbsent(key, _ -> {
            Tensor ones = Tensor.ones(Shape.of(width)).to(dev).to(type);
            Tensor.evaluate(List.of(ones));
            return ones;
        });
    }

    /** A block's q, k and v in one product, and gate and up in another; either may be null. */
    private record Fused(Linear qkv, Linear gateUp) {
    }

    private Llama(LlamaConfig config, Device device, DType dtype, Map<String, Var> named, Map<String, Linear> linears) {
        this.config = config;
        this.device = device;
        this.dtype = dtype;
        this.rope = new Rope(config.rope(), config.extras().mla().interleaved());
        LlamaConfig.Extras e = config.extras();
        this.localRope = e.localTheta() > 0 ? new Rope(new Rope.Settings(config.rope().dim(), e.localTheta(),
                "default", 1, 1, 4, config.rope().originalMaxPositions(), null)) : null;
        this.named = named;
        this.linears = linears;
        this.embed = need(named, "model.embed_tokens.weight");
        this.norm = need(named, "model.norm.weight");
        this.lmHead = config.tieEmbeddings() ? null : linears.get("lm_head");
        this.blocks = new ArrayList<>();
        boolean post = e.postNorms();
        if (e.fused()) {
            fused = new Fused[config.layers()];
        }
        for (int i = 0; i < config.layers(); i++) {
            String p = "model.layers." + i + ".";
            blocks.add(new Block(need(named, p + "input_layernorm.weight"), linears.get(p + "self_attn.q_proj"),
                    linears.get(p + "self_attn.k_proj"), linears.get(p + "self_attn.v_proj"),
                    linears.get(p + "self_attn.o_proj"),
                    need(named, p + (post ? "pre_feedforward_layernorm" : "post_attention_layernorm") + ".weight"),
                    linears.get(p + "mlp.gate_proj"), linears.get(p + "mlp.up_proj"), linears.get(p + "mlp.down_proj"),
                    e.qkNorm() ? need(named, p + "self_attn.q_norm.weight") : null,
                    e.qkNorm() ? need(named, p + "self_attn.k_norm.weight") : null,
                    post ? need(named, p + "post_attention_layernorm.weight") : null,
                    post ? need(named, p + "post_feedforward_layernorm.weight") : null,
                    experts(config, linears, named, i), latent(config, linears, named, i),
                    named.get(p + "self_attn.sinks")));
            if (e.fused()) {
                fused[i] = new Fused(linears.get(p + "self_attn.qkv_proj"), linears.get(p + "mlp.gate_up_proj"));
            }
        }
    }

    private static Latent latent(LlamaConfig c, Map<String, Linear> linears, Map<String, Var> named, int layer) {
        LlamaConfig.Mla mla = c.extras().mla();
        if (!mla.present()) {
            return null;
        }
        String p = "model.layers." + layer + ".self_attn.";
        boolean low = mla.qRank() > 0;
        return new Latent(low ? linears.get(p + "q_a_proj") : null, low ? need(named, p + "q_a_layernorm.weight") : null,
                low ? linears.get(p + "q_b_proj") : null, linears.get(p + "kv_a_proj_with_mqa"),
                need(named, p + "kv_a_layernorm.weight"), linears.get(p + "kv_b_proj"));
    }

    /** The norm weights of block {@code i}, by Hugging Face name. */
    private static List<String> normNames(LlamaConfig c, int i) {
        String p = "model.layers." + i + ".";
        List<String> names = new ArrayList<>(List.of(p + "input_layernorm.weight", p + "post_attention_layernorm.weight"));
        if (c.extras().postNorms()) {
            names.add(p + "pre_feedforward_layernorm.weight");
            names.add(p + "post_feedforward_layernorm.weight");
        }
        if (c.extras().qkNorm()) {
            names.add(p + "self_attn.q_norm.weight");
            names.add(p + "self_attn.k_norm.weight");
        }
        if (c.extras().mla().present()) {
            if (c.extras().mla().qRank() > 0) {
                names.add(p + "self_attn.q_a_layernorm.weight");
            }
            names.add(p + "self_attn.kv_a_layernorm.weight");
        }
        return names;
    }

    /** The size of a norm weight: the hidden size, a head's, or a latent's. */
    private static int normSize(LlamaConfig c, String name) {
        return name.endsWith("q_a_layernorm.weight") ? c.extras().mla().qRank()
                : name.endsWith("kv_a_layernorm.weight") ? c.extras().mla().kvRank()
                : name.contains("self_attn.") ? c.headDim() : c.hidden();
    }

    /**
     * The epsilon of a norm: DeepSeek's latent norms use 1e-6 whatever the model's (as its
     * code builds them), the others the model's.
     */
    private float epsOf(boolean latent) {
        return latent ? 1e-6f : config.rmsEps();
    }

    private static Var need(Map<String, Var> named, String name) {
        Var v = named.get(name);
        if (v == null) {
            throw new IllegalArgumentException("the weights have no " + name);
        }
        return v;
    }

    /** The projections of a model, by Hugging Face module name, with their weight and bias names. */
    private static List<String> linearNames(LlamaConfig c) {
        List<String> names = new ArrayList<>();
        for (int i = 0; i < c.layers(); i++) {
            String p = "model.layers." + i + ".";
            List<String> modules = new ArrayList<>(c.extras().fused()
                    ? List.of("self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj")
                    : List.of("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"));
            if (c.extras().mla().present()) {
                modules.removeIf(m -> m.startsWith("self_attn."));
                modules.addAll(0, latentNames(c));
            }
            LlamaConfig.Moe moe = c.extras().moe();
            if (moe.in(i)) {
                modules.removeIf(m -> m.startsWith("mlp."));
                String[] n = expertNames(c);
                modules.add(n[0] + "gate");
                for (int e = 0; e < moe.experts(); e++) {
                    for (int k = 1; k <= 3; k++) {
                        modules.add(n[0] + "experts." + e + "." + n[k]);
                    }
                }
                if (moe.sharedFfn() > 0) {
                    String sh = sharedName(c);
                    modules.addAll(List.of(sh + "gate_proj", sh + "up_proj", sh + "down_proj"));
                    if (moe.routing().sharedGated()) {
                        modules.add("mlp.shared_expert_gate");
                    }
                }
            }
            for (String s : modules) {
                names.add(p + s);
            }
        }
        if (!c.tieEmbeddings()) {
            names.add("lm_head");
        }
        return names;
    }

    private static boolean hasBias(LlamaConfig c, String linear) {
        return c.attentionBias() && (linear.endsWith("q_proj") || linear.endsWith("k_proj")
                || linear.endsWith("v_proj"));
    }

    // ---------------------------------------------------------------- loading

    /**
     * Loads a model: a Hugging Face model directory ({@code config.json} with safetensors
     * weights) or a {@code .gguf} file.
     *
     * @param path the directory or file
     * @param device where to put the weights
     * @param dtype the type of the weights and activations (packed GGUF matrices stay packed)
     * @return the model
     */
    public static Llama load(Path path, Device device, DType dtype) {
        if (path.getFileName().toString().endsWith(".gguf")) {
            try (Gguf g = Gguf.open(path)) {
                return load(g, device, dtype);
            }
        }
        try {
            LlamaConfig config = LlamaConfig.fromHuggingFace(Json.object(Json.read(path.resolve("config.json"))));
            try (WeightSource w = WeightSource.open(path)) {
                return load(w, config, device, dtype);
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /**
     * Loads a model from weights named as in Hugging Face files.
     *
     * @param weights the weights
     * @param config the model shape
     * @param device where to put them
     * @param dtype their type
     * @return the model
     */
    public static Llama load(WeightSource weights, LlamaConfig config, Device device, DType dtype) {
        Map<String, Var> named = new LinkedHashMap<>();
        Map<String, Linear> linears = new LinkedHashMap<>();
        java.util.function.Function<String, Var> read = n -> {
            Var v = Var.param(weights.tensor(n, device, dtype));
            named.put(n, v);
            return v;
        };
        read.apply("model.embed_tokens.weight");
        List<String> norms = new ArrayList<>(List.of("model.norm.weight"));
        for (int i = 0; i < config.layers(); i++) {
            norms.addAll(normNames(config, i));
        }
        for (String n : norms) {
            Tensor w = weights.tensor(n, device, dtype);
            if (config.extras().normOffset()) {
                w = w.add(1f);   // Gemma stores w and scales by 1 + w
            }
            Var v = Var.param(w);
            named.put(n, v);
        }
        for (String l : linearNames(config)) {
            Var bias = hasBias(config, l) ? read.apply(l + ".bias") : null;
            Var w = Var.param(inOut(weights.tensor(l + ".weight", device, dtype)));
            named.put(l + ".weight", w);
            linears.put(l, new Linear(w, bias));
        }
        for (int i = 0; i < config.layers(); i++) {
            if (config.extras().moe().in(i) && config.extras().moe().routing().sigmoid()) {
                // picks experts on the host, in float32: not a weight that learns
                named.put(choiceBiasName(i), Var.of(weights.tensor(choiceBiasName(i), device, DType.FLOAT32)));
            }
        }
        return new Llama(config, device, dtype, named, linears);
    }

    /**
     * Loads a model from a GGUF file. {@code Q8_0} and {@code Q4_0} matrices stay packed
     * (and are not trained); every other tensor is decoded into {@code dtype}.
     *
     * @param gguf the opened file
     * @param device where to put the weights
     * @param dtype the type of the other weights and of the activations
     * @return the model
     */
    public static Llama load(Gguf gguf, Device device, DType dtype) {
        return load(gguf, device, dtype, -1);
    }

    /**
     * Loads a mixture-of-experts model from a GGUF file with its experts on the CPU, read in
     * place from the file, and everything else (attention, router, shared experts, norms,
     * embeddings, output layer and cache) on {@code device}, as llama.cpp's {@code
     * --n-cpu-moe} does. The experts are most of such a model's weights but each token reads
     * only a few of them, so a model several times larger than the GPU's memory runs at the
     * speed of system memory. The experts stay in the file's 2 to 8.5 bits per weight and are
     * never copied: the operating system keeps them in RAM as a cache over the file and pages
     * them in from disk when RAM is short, so even a model larger than RAM runs, more slowly.
     *
     * <p>{@code gpuExpertLayers} moves the experts of the first blocks to {@code device} too,
     * to fill the GPU memory left over.
     *
     * @param path the {@code .gguf} file, or one shard of a split model
     * @param device where everything but the experts runs, usually a GPU
     * @param dtype the type of the other weights and of the activations there
     * @param gpuExpertLayers how many of the first blocks keep their experts on {@code device}
     * @return the model
     * @throws IllegalArgumentException if the model has no experts
     */
    public static Llama loadExpertsOnCpu(Path path, Device device, DType dtype, int gpuExpertLayers) {
        if (gpuExpertLayers < 0) {
            throw new IllegalArgumentException("gpuExpertLayers is " + gpuExpertLayers);
        }
        // the mapping must outlive this call: the experts are read from it
        Gguf gguf = Gguf.open(path, true);
        if (!LlamaConfig.fromGguf(gguf).extras().moe().present()) {
            throw new IllegalArgumentException(path.getFileName() + " has no experts to keep on the CPU");
        }
        return load(gguf, device, dtype, gpuExpertLayers);
    }

    /**
     * Returns whether a model should run with {@linkplain #loadExpertsOnCpu its experts on the
     * CPU}: a mixture of experts in a {@code .gguf} file whose weights take more than 80% of
     * what a GPU {@code device} may hold.
     *
     * @param path a model directory or {@code .gguf} file
     * @param device where it would run
     * @return {@code true} if its experts had better stay on the CPU
     */
    public static boolean expertsBelongOnCpu(Path path, Device device) {
        if (device.kind() != Device.Kind.GPU || !path.getFileName().toString().endsWith(".gguf")) {
            return false;
        }
        try (Gguf gguf = Gguf.open(path)) {
            return device.tooSmallFor(gguf.bytes(), 0.8) && LlamaConfig.GGUF_ARCHITECTURES.contains(gguf.architecture())
                    && LlamaConfig.fromGguf(gguf).extras().moe().present();
        }
    }

    /** As load(Gguf, Device, DType); experts of blocks from {@code gpuExpertLayers} on stay in the file, -1 for none. */
    private static Llama load(Gguf gguf, Device device, DType dtype, int gpuExpertLayers) {
        LlamaConfig config = LlamaConfig.fromGguf(gguf);
        if (gguf.contains("rope_freqs.weight")) {
            float[] f = gguf.tensor("rope_freqs.weight", Device.cpu(), DType.FLOAT32).toArray();
            config = config.withRope(config.rope().withFreqFactors(f));
        }
        LlamaConfig.Extras extras = config.extras();
        // llama.cpp's converter interleaves the two rotary halves of Llama's query and key rows
        boolean permuted = gguf.architecture().equals("llama");
        Map<String, Var> named = new LinkedHashMap<>();
        Map<String, Linear> linears = new LinkedHashMap<>();
        named.put("model.embed_tokens.weight", Var.param(gguf.tensor("token_embd.weight", device, dtype)));
        named.put("model.norm.weight", Var.param(gguf.tensor("output_norm.weight", device, dtype)));
        for (int i = 0; i < config.layers(); i++) {
            Map<String, String> parts = ggufParts(config, i);
            String p = "model.layers." + i + ".";
            String g = "blk." + i + ".";
            for (Map.Entry<String, String> n : ggufNorms(config).entrySet()) {
                named.put(p + n.getKey() + ".weight", Var.param(gguf.tensor(g + n.getValue() + ".weight", device, dtype)));
            }
            for (String sinks : new String[] {g + "attn_sinks.weight", g + "attn_sinks"}) {
                if (gguf.contains(sinks)) {
                    named.put(p + "self_attn.sinks", Var.param(gguf.tensor(sinks, device, DType.FLOAT32)));
                    break;
                }
            }
            for (Map.Entry<String, String> e : parts.entrySet()) {
                String l = p + e.getKey();
                int heads = e.getValue().equals("attn_q") ? config.heads()
                        : e.getValue().equals("attn_k") ? config.kvHeads() : 0;
                int[] order = permuted && heads > 0 ? unpermute(heads, config.headDim()) : null;
                Var bias = null;
                if (gguf.contains(g + e.getValue() + ".bias")) {
                    Tensor b = gguf.tensor(g + e.getValue() + ".bias", device, dtype);
                    bias = Var.param(order == null ? b : b.gather(0, indices(order, device)));
                    named.put(l + ".bias", bias);
                }
                linears.put(l, linear(gguf, g + e.getValue() + ".weight", l, order, device, dtype, named, bias));
            }
            if (extras.mla().present()) {
                linears.put(p + "self_attn.kv_b_proj", latentUp(gguf, g, p + "self_attn.kv_b_proj", config, device,
                        dtype, named));
            }
            LlamaConfig.Moe moe = extras.moe();
            if (moe.in(i)) {
                if (moe.routing().sigmoid()) {
                    named.put(choiceBiasName(i), Var.of(gguf.tensor(g + "exp_probs_b.bias", device, DType.FLOAT32)));
                }
                String[] n = expertNames(config);
                String[] stored = {"ffn_gate", "ffn_up", "ffn_down"};
                Var routerBias = null;
                if (gguf.contains(g + "ffn_gate_inp.bias")) {
                    routerBias = Var.param(gguf.tensor(g + "ffn_gate_inp.bias", device, dtype));
                    named.put(p + n[0] + "gate.bias", routerBias);
                }
                linears.put(p + n[0] + "gate", linear(gguf, g + "ffn_gate_inp.weight", p + n[0] + "gate", null, device,
                        dtype, named, routerBias));
                boolean inPlace = gpuExpertLayers >= 0 && i >= gpuExpertLayers;
                Device expertDev = inPlace ? Device.cpu() : device;
                DType expertType = inPlace ? DType.FLOAT32 : dtype;
                Tensor[] stackedBiases = new Tensor[3];
                int[] stackedBiasWidth = new int[3];
                for (int k = 0; k < 3; k++) {
                    String stackedBias = g + stored[k] + "_exps.bias";
                    if (gguf.contains(stackedBias)) {
                        stackedBiases[k] = gguf.tensor(stackedBias, expertDev, expertType);
                        stackedBiasWidth[k] = gguf.shape(stackedBias).dim(1);
                    }
                }
                List<Tensor> biasSlices = new ArrayList<>();
                for (int x = 0; x < moe.experts(); x++) {
                    for (int k = 0; k < 3; k++) {
                        // a stack of all experts, or (older files) one matrix each
                        String stack = g + stored[k] + "_exps.weight";
                        String w = gguf.contains(stack) ? gguf.slice(stack, x) : g + stored[k] + "." + x + ".weight";
                        String hf = p + n[0] + "experts." + x + "." + n[k + 1];
                        // gpt-oss: each expert's projections have biases, stacked as [experts, out]
                        Var bias = null;
                        if (stackedBiases[k] != null) {
                            Tensor slice = stackedBiases[k].slice(0, x, x + 1).reshape(stackedBiasWidth[k]);
                            biasSlices.add(slice);
                            bias = Var.param(slice);
                            named.put(hf + ".bias", bias);
                        }
                        if (inPlace && gguf.mappable(w)) {
                            GgmlBlocks b = gguf.mapped(w);
                            Linear l = new Linear(Var.of(Tensor.packed(b, Device.cpu())), bias);
                            l.mapped = b;
                            String name = w;
                            // packed for the device later, uploaded in the background (see copyExpert)
                            l.reload = (d, t) -> gguf.packable(name) ? gguf.packedTransposed(name, d, null, true)
                                    : linear(gguf, name, hf, null, d, t, new LinkedHashMap<>(), null).weight.value();
                            linears.put(hf, l);
                        } else {
                            Linear l = linear(gguf, w, hf, null, expertDev, expertType, named, bias);
                            if (expertDev.kind() == Device.Kind.GPU && l.weight.value().isPacked()) {
                                // upload each expert before decoding the next so host copies never pile up in heap
                                Tensor.prefetchNow(List.of(l.weight.value()));
                            }
                            linears.put(hf, l);
                        }
                    }
                }
                if (!biasSlices.isEmpty()) {
                    Tensor.evaluate(biasSlices);
                    for (Tensor sb : stackedBiases) {
                        if (sb != null) {
                            sb.release();
                        }
                    }
                }
                if (moe.sharedFfn() > 0) {
                    String sh = sharedName(config);
                    String[] hf = {sh + "gate_proj", sh + "up_proj", sh + "down_proj", "mlp.shared_expert_gate"};
                    String[] gg = {"ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_inp_shexp"};
                    for (int k = 0; k < (moe.routing().sharedGated() ? 4 : 3); k++) {
                        Tensor shapeCheck = null;
                        String w = g + gg[k] + ".weight";
                        if (k == 3 && gguf.shape(w).rank() == 1) {
                            // the shared expert's gate stored as a vector: one output
                            shapeCheck = gguf.tensor(w, device, dtype).reshape(1, config.hidden());
                            Var v = Var.param(inOut(shapeCheck));
                            named.put(p + hf[k] + ".weight", v);
                            linears.put(p + hf[k], new Linear(v, null));
                            continue;
                        }
                        linears.put(p + hf[k], linear(gguf, w, p + hf[k], null, device, dtype, named, null));
                    }
                }
            }
        }
        if (!config.tieEmbeddings()) {
            linears.put("lm_head", linear(gguf, "output.weight", "lm_head", null, device, dtype, named, null));
        }
        return new Llama(config, device, dtype, named, linears);
    }

    /**
     * The latent's up projection to each head's key and value, {@code kv_b_proj}, always as
     * floats: the absorbed attention splits it per head. Files since llama.cpp's absorbed
     * attention hold it split and the key part transposed, as {@code attn_k_b} {@code [heads,
     * kvRank, nope]} and {@code attn_v_b} {@code [heads, valueDim, kvRank]}.
     */
    private static Linear latentUp(Gguf gguf, String g, String hfName, LlamaConfig c, Device device, DType dtype,
            Map<String, Var> named) {
        LlamaConfig.Mla mla = c.extras().mla();
        Tensor w;
        if (gguf.contains(g + "attn_kv_b.weight")) {
            w = gguf.tensor(g + "attn_kv_b.weight", device, dtype);
        } else {
            int heads = c.heads();
            Tensor kb = gguf.tensor(g + "attn_k_b.weight", device, DType.FLOAT32)
                    .reshape(heads, mla.kvRank(), mla.nope()).permute(0, 2, 1);
            Tensor vb = gguf.tensor(g + "attn_v_b.weight", device, DType.FLOAT32)
                    .reshape(heads, mla.valueDim(), mla.kvRank());
            w = Tensor.concat(1, kb, vb).reshape(heads * (mla.nope() + mla.valueDim()), mla.kvRank()).to(dtype);
            Tensor.evaluate(List.of(w));
            kb.release();
            vb.release();
        }
        Var v = Var.param(inOut(w));
        named.put(hfName + ".weight", v);
        return new Linear(v, null);
    }

    /** Block projections: Hugging Face module name to llama.cpp's. */
    private static Map<String, String> ggufParts(LlamaConfig c, int layer) {
        Map<String, String> parts = new LinkedHashMap<>();
        if (c.extras().mla().present()) {
            if (c.extras().mla().qRank() > 0) {
                parts.put("self_attn.q_a_proj", "attn_q_a");
                parts.put("self_attn.q_b_proj", "attn_q_b");
            } else {
                parts.put("self_attn.q_proj", "attn_q");
            }
            parts.put("self_attn.kv_a_proj_with_mqa", "attn_kv_a_mqa");
            // kv_b_proj: see latentUp
        } else if (c.extras().fused()) {
            parts.put("self_attn.qkv_proj", "attn_qkv");
        } else {
            parts.put("self_attn.q_proj", "attn_q");
            parts.put("self_attn.k_proj", "attn_k");
            parts.put("self_attn.v_proj", "attn_v");
        }
        parts.put("self_attn.o_proj", "attn_output");
        if (c.extras().fused()) {
            parts.put("mlp.gate_up_proj", "ffn_up");
        } else {
            parts.put("mlp.gate_proj", "ffn_gate");
            parts.put("mlp.up_proj", "ffn_up");
        }
        parts.put("mlp.down_proj", "ffn_down");
        if (c.extras().moe().in(layer)) {
            parts.keySet().removeIf(k -> k.startsWith("mlp."));
        }
        return parts;
    }

    /** Block norms: Hugging Face module name to llama.cpp's. */
    private static Map<String, String> ggufNorms(LlamaConfig c) {
        Map<String, String> norms = new LinkedHashMap<>();
        norms.put("input_layernorm", "attn_norm");
        if (c.extras().postNorms()) {
            norms.put("post_attention_layernorm", "post_attention_norm");
            norms.put("pre_feedforward_layernorm", "ffn_norm");
            norms.put("post_feedforward_layernorm", "post_ffw_norm");
        } else {
            // gpt-oss names the norm before its experts after the attention
            norms.put("post_attention_layernorm", c.architecture().equals("gpt_oss") ? "post_attention_norm" : "ffn_norm");
        }
        if (c.extras().qkNorm()) {
            norms.put("self_attn.q_norm", "attn_q_norm");
            norms.put("self_attn.k_norm", "attn_k_norm");
        }
        if (c.extras().mla().present()) {
            if (c.extras().mla().qRank() > 0) {
                norms.put("self_attn.q_a_layernorm", "attn_q_a_norm");
            }
            norms.put("self_attn.kv_a_layernorm", "attn_kv_a_norm");
        }
        return norms;
    }

    private static Linear linear(Gguf gguf, String name, String hfName, int[] order, Device device, DType dtype,
            Map<String, Var> named, Var bias) {
        if (gguf.packable(name)) {
            // projections fuseProjections may join wait in host memory: their parts then never
            // reach the GPU, only the joined matrix
            boolean joinable = device.kind() == Device.Kind.GPU && hfName.matches(
                    "model\\.layers\\.\\d+\\.(self_attn\\.[qkv]_proj|mlp\\.(gate|up)_proj)");
            return new Linear(Var.of(gguf.packedTransposed(name, device, order, joinable)), bias);
        }
        Tensor w = gguf.tensor(name, device, dtype);
        if (order != null) {
            w = w.gather(0, indices(order, device));
        }
        Var v = Var.param(inOut(w));
        named.put(hfName + ".weight", v);
        return new Linear(v, bias);
    }

    /** For each Hugging Face output row, the row llama.cpp's converter moved it to. */
    private static int[] unpermute(int heads, int headDim) {
        int half = headDim / 2;
        int[] order = new int[heads * headDim];
        for (int h = 0; h < heads; h++) {
            for (int a = 0; a < 2; a++) {
                for (int j = 0; j < half; j++) {
                    order[h * headDim + a * half + j] = h * headDim + j * 2 + a;
                }
            }
        }
        return order;
    }

    /**
     * The ids of the step {@link #next(State, Tensor)} reads, still on the device, or null; per
     * thread, as a batching server's thread and another may decode with one model at once.
     */
    private final ThreadLocal<Tensor> deviceTokens = new ThreadLocal<>();

    private static Tensor indices(int[] ids, Device device) {
        float[] f = new float[ids.length];
        for (int i = 0; i < ids.length; i++) {
            f[i] = ids[i];
        }
        return Tensor.of(Shape.of(ids.length), f, device);
    }

    /**
     * Creates a model with random weights, for training from scratch.
     *
     * @param config the shape
     * @param seed the random seed
     * @param device where to put the weights
     * @param dtype their type
     * @return the model
     */
    public static Llama random(LlamaConfig config, long seed, Device device, DType dtype) {
        SplittableRandom random = new SplittableRandom(seed);
        Map<String, Var> named = new LinkedHashMap<>();
        Map<String, Linear> linears = new LinkedHashMap<>();
        float std = 0.02f;
        named.put("model.embed_tokens.weight", Var.param(Tensor.normal(Shape.of(config.vocabSize(), config.hidden()),
                0, std, random).to(device).to(dtype)));
        named.put("model.norm.weight", Var.param(Tensor.ones(Shape.of(config.hidden())).to(device).to(dtype)));
        for (int i = 0; i < config.layers(); i++) {
            for (String n : normNames(config, i)) {
                named.put(n, Var.param(Tensor.ones(Shape.of(normSize(config, n))).to(device).to(dtype)));
            }
            if (config.extras().moe().in(i) && config.extras().moe().routing().sigmoid()) {
                named.put(choiceBiasName(i), Var.of(Tensor.zeros(Shape.of(config.extras().moe().experts()),
                        DType.FLOAT32, device)));
            }
        }
        LlamaConfig.Mla mla = config.extras().mla();
        int qOut = config.heads() * config.headDim();
        int kvOut = config.kvHeads() * config.headDim();
        // residual projections scaled down by depth, as GPT-2 does
        float residual = (float) (std / Math.sqrt(2.0 * config.layers()));
        for (String l : linearNames(config)) {
            LlamaConfig.Moe moe = config.extras().moe();
            boolean expert = l.contains(".experts.");
            boolean shared = l.contains(".shared_expert.") || l.contains(".shared_experts.");
            int ffn = expert ? moe.ffn() : shared ? moe.sharedFfn() : config.intermediate();
            int perHead = mla.nope() + mla.valueDim();
            int[] shape = l.endsWith("q_a_proj") ? new int[] {mla.qRank(), config.hidden()}
                    : l.endsWith("q_b_proj") ? new int[] {qOut, mla.qRank()}
                    : l.endsWith("kv_a_proj_with_mqa") ? new int[] {mla.cached(), config.hidden()}
                    : l.endsWith("kv_b_proj") ? new int[] {config.heads() * perHead, mla.kvRank()}
                    : l.endsWith("o_proj") && mla.present() ? new int[] {config.hidden(), config.heads() * mla.valueDim()}
                    : l.endsWith(".gate") ? new int[] {moe.experts(), config.hidden()}
                    : l.endsWith("shared_expert_gate") ? new int[] {1, config.hidden()}
                    : expert || shared ? (l.endsWith("down_proj") || l.endsWith("w2") ? new int[] {config.hidden(), ffn}
                            : new int[] {ffn, config.hidden()})
                    : l.endsWith("qkv_proj") ? new int[] {qOut + 2 * kvOut, config.hidden()}
                    : l.endsWith("gate_up_proj") ? new int[] {2 * config.intermediate(), config.hidden()}
                    : l.endsWith("q_proj") ? new int[] {qOut, config.hidden()}
                    : l.endsWith("k_proj") || l.endsWith("v_proj") ? new int[] {kvOut, config.hidden()}
                    : l.endsWith("o_proj") ? new int[] {config.hidden(), qOut}
                    : l.endsWith("down_proj") ? new int[] {config.hidden(), config.intermediate()}
                    : l.equals("lm_head") ? new int[] {config.vocabSize(), config.hidden()}
                    : new int[] {config.intermediate(), config.hidden()};
            float s = l.endsWith("o_proj") || l.endsWith("down_proj") ? residual : std;
            Var w = Var.param(Tensor.normal(Shape.of(shape[1], shape[0]), 0, s, random).to(device).to(dtype));
            named.put(l + ".weight", w);
            Var b = null;
            if (hasBias(config, l)) {
                b = Var.param(Tensor.zeros(Shape.of(shape[0]), dtype, device));
                named.put(l + ".bias", b);
            }
            linears.put(l, new Linear(w, b));
        }
        return new Llama(config, device, dtype, named, linears);
    }

    // ---------------------------------------------------------------- device split

    /**
     * Moves the last {@code layers} blocks, the final norm and the output layer to another
     * device, as llama.cpp's {@code --n-gpu-layers} does: a model too large for the GPU runs
     * its first blocks on the CPU and the rest on the GPU, the hidden state crossing once per
     * step. Keys and values stay with their block. Packed weights stay packed; other weights
     * take {@code dtype} there. A tied output layer gets its own copy of the embeddings on
     * the device, and the embeddings themselves stay where they are.
     *
     * @param target the device for the last blocks, usually a GPU
     * @param dtype the weights' and activations' type there
     * @param layers how many blocks to move, 0 to all
     * @return this model
     */
    public Llama offload(Device target, DType dtype, int layers) {
        java.util.Objects.requireNonNull(target, "target");
        java.util.Objects.requireNonNull(dtype, "dtype");
        if (layers < 0 || layers > blocks.size()) {
            throw new IllegalArgumentException("can move 0 to " + blocks.size() + " blocks, not " + layers);
        }
        if (layerDevice != null) {
            throw new IllegalStateException("the model is split already");
        }
        layerDevice = new Device[blocks.size()];
        layerType = new DType[blocks.size()];
        java.util.Arrays.fill(layerDevice, device);
        java.util.Arrays.fill(layerType, this.dtype);
        for (int i = blocks.size() - layers; i < blocks.size(); i++) {
            layerDevice[i] = target;
            layerType[i] = dtype;
            String prefix = "model.layers." + i + ".";
            for (Map.Entry<String, Var> e : List.copyOf(named.entrySet())) {
                if (e.getKey().startsWith(prefix) && (e.getKey().contains("norm") || e.getKey().endsWith("sinks"))) {
                    named.put(e.getKey(), moved(e.getValue(), target, dtype));
                } else if (e.getKey().startsWith(prefix) && e.getKey().endsWith("e_score_correction_bias")) {
                    named.put(e.getKey(), moved(e.getValue(), target, DType.FLOAT32));
                }
            }
            for (Map.Entry<String, Linear> e : linears.entrySet()) {
                if (e.getKey().startsWith(prefix)) {
                    move(e.getKey(), e.getValue(), target, dtype);
                }
            }
            Block b = blocks.get(i);
            String post = config.extras().postNorms() ? "pre_feedforward_layernorm" : "post_attention_layernorm";
            blocks.set(i, new Block(named.get(prefix + "input_layernorm.weight"), b.q, b.k, b.v, b.o,
                    named.get(prefix + post + ".weight"), b.gate, b.up, b.down,
                    named.get(prefix + "self_attn.q_norm.weight"), named.get(prefix + "self_attn.k_norm.weight"),
                    config.extras().postNorms() ? named.get(prefix + "post_attention_layernorm.weight") : null,
                    config.extras().postNorms() ? named.get(prefix + "post_feedforward_layernorm.weight") : null,
                    b.experts == null ? null : new Experts(b.experts.router, b.experts.gate, b.experts.up,
                            b.experts.down, b.experts.sharedGate, b.experts.sharedUp, b.experts.sharedDown,
                            b.experts.sharedScale, named.get(choiceBiasName(i))),
                    b.latent == null ? null : new Latent(b.latent.qA,
                            named.get(prefix + "self_attn.q_a_layernorm.weight"), b.latent.qB, b.latent.kvA,
                            named.get(prefix + "self_attn.kv_a_layernorm.weight"), b.latent.kvB),
                    named.get(prefix + "self_attn.sinks")));
        }
        headDevice = target;
        headType = dtype;
        if (norm != null) {
            named.put("model.norm.weight", moved(norm, target, dtype));
            norm = named.get("model.norm.weight");
        }
        if (lmHead != null) {
            move("lm_head", lmHead, target, dtype);
        } else if (!target.equals(device)) {
            tiedOnHead = Var.of(embed.value().to(target).to(dtype));
        }
        return this;
    }

    private static Var moved(Var v, Device target, DType dtype) {
        if (v == null) {
            return null;
        }
        Tensor t = v.value().to(target);
        if (!t.isPacked()) {
            t = t.to(dtype);
        }
        if (t != v.value()) {
            v.value().release();
        }
        return v.requiresGrad() ? Var.param(t) : Var.of(t);
    }

    private void move(String name, Linear l, Device target, DType dtype) {
        boolean listed = named.get(name + ".weight") == l.weight;
        l.weight = moved(l.weight, target, dtype);
        if (listed) {
            named.put(name + ".weight", l.weight);
        }
        if (l.bias != null) {
            l.bias = moved(l.bias, target, dtype);
            named.put(name + ".bias", l.bias);
        }
        if (l.loraA != null) {
            l.loraA = moved(l.loraA, target, dtype);
            l.loraB = moved(l.loraB, target, dtype);
        }
    }

    private Device deviceOf(int layer) {
        return layerDevice == null ? device : layerDevice[layer];
    }

    private DType typeOf(int layer) {
        return layerType == null ? dtype : layerType[layer];
    }

    private Device headDevice() {
        return headDevice == null ? device : headDevice;
    }

    private DType headType() {
        return headType == null ? dtype : headType;
    }

    // ---------------------------------------------------------------- the model

    /** @return the model's shape */
    public LlamaConfig config() {
        return config;
    }

    /** @return where the weights are */
    public Device device() {
        return device;
    }

    /** @return the type of the weights and activations */
    public DType dtype() {
        return dtype;
    }

    @Override
    public int vocabSize() {
        return config.vocabSize();
    }

    /**
     * Returns the trainable weights by their Hugging Face names. Projection matrices are held
     * {@code [in, out]}, the transpose of Hugging Face's layout ({@link #save} writes them
     * back in that layout). Packed GGUF matrices are not among them.
     *
     * @return the weights, in a stable order
     */
    public Map<String, Var> namedParameters() {
        return java.util.Collections.unmodifiableMap(named);
    }

    /** @return the trainable weights */
    public List<Var> parameters() {
        return named.values().stream().filter(Var::requiresGrad).toList();
    }

    /** {@code -Dbrainiac.llm.fusedNorm=false}: RMSNorm from separate operations while decoding too. */
    private static final boolean FUSED_NORM = !"false".equals(System.getProperty("brainiac.llm.fusedNorm"));

    /**
     * {@code x + delta} and its RMSNorm: one kernel while decoding where the backend has it.
     * A null {@code delta} adds nothing.
     */
    private Var[] addNorm(Var x, Var delta, Var weight, boolean decoding) {
        if (delta == null) {
            return new Var[] {x, rmsNorm(x, weight, decoding)};
        }
        if (decoding && FUSED_NORM && x.value().hasRmsNorm() && x.dtype() == delta.dtype()
                && x.shape().equals(delta.shape()) && x.value().device().equals(delta.value().device())) {
            Tensor w = weight != null ? weight.value()
                    : unitWeight(x.value().device(), x.dtype(), x.shape().dim(-1));
            Tensor[] t = x.value().addRmsNorm(delta.value(), w, config.rmsEps());
            return new Var[] {Var.of(t[0]), Var.of(t[1])};
        }
        Var sum = x.add(delta);
        return new Var[] {sum, rmsNorm(sum, weight, decoding)};
    }

    private Var rmsNorm(Var x, Var weight, boolean decoding) {
        return rmsNorm(x, weight, decoding, config.rmsEps());
    }

    private Var rmsNorm(Var x, Var weight, boolean decoding, float eps) {
        if (decoding && FUSED_NORM && x.value().hasRmsNorm()) {
            // no gradients while decoding: one kernel instead of a reduction and its chains
            Tensor w = weight != null ? weight.value()
                    : unitWeight(x.value().device(), x.dtype(), x.shape().dim(-1));
            return Var.of(x.value().rmsNorm(w, eps));
        }
        Var x32 = x.to(DType.FLOAT32);
        int last = x.shape().rank() - 1;
        Var y = x32.div(x32.square().mean(last, true).add(eps).sqrt());
        Var out = y.to(x.dtype());
        return weight == null ? out : out.mul(base(weight));
    }

    /**
     * The keys and values of each block, in buffers that grow by doubling: each step writes
     * only its new keys and values, and attention reads the whole buffer with the unused
     * end masked, so no step copies what earlier steps cached.
     */
    private static final class Cache implements State {
        final Tensor[] keys;
        final Tensor[] values;
        /** Per sequence: whether each cached step is padding. */
        boolean[][] padding;
        /** Per sequence: the position of the next real token. */
        int[] next;
        int length;
        int capacity;
        /** Eviction: the first steps and the latest steps kept, or window 0 to keep all. */
        int sinks;
        int window;
        /** Bit width of quantized keys and values (0 = unquantized, 8 = Q8, 4 = Hadamard-rotated Q4). */
        final int kvBits;
        /** Whether keys and values are kept as quantized rows. */
        final boolean quantized;

        Cache(int layers, int batch, int kvBits) {
            this.kvBits = kvBits;
            this.quantized = kvBits > 0;
            keys = new Tensor[layers];
            values = new Tensor[layers];
            padding = new boolean[batch][0];
            next = new int[batch];
        }

        @Override
        public int length() {
            return length;
        }

        @Override
        public long bytes() {
            long total = 0;
            for (int l = 0; l < keys.length; l++) {
                if (keys[l] != null) {
                    total += keys[l].bytes() + values[l].bytes();
                }
            }
            return total;
        }

        /**
         * Makes room for {@code steps} more, keeping what is cached. Latent attention keeps the
         * latent as its keys and the shared rotary key as its values, one head of each.
         */
        void reserve(int steps, int kvHeads, int keyDim, int valueDim, java.util.function.IntFunction<DType> types,
                java.util.function.IntFunction<Device> devices) {
            int need = length + steps;
            if (need <= capacity) {
                return;
            }
            int grown = Math.max(need, Math.max(64, 2 * capacity));
            int batch = next.length;
            Shape shape = Shape.of(batch, kvHeads, grown, keyDim);
            Shape valueShape = Shape.of(batch, kvHeads, grown, valueDim);
            for (int l = 0; l < keys.length; l++) {
                DType dtype = types.apply(l);
                Device device = devices.apply(l);
                Tensor k = quantized ? Tensor.quantizedRows(shape, dtype, device, kvBits)
                        : Tensor.zeros(shape, dtype, device);
                Tensor v = quantized ? Tensor.quantizedRows(valueShape, dtype, device, kvBits)
                        : Tensor.zeros(valueShape, dtype, device);
                Tensor.evaluate(List.of(k, v));
                if (length > 0) {
                    if (quantized) {
                        k.copyRows(keys[l], length);
                        v.copyRows(values[l], length);
                        Tensor.evaluate(List.of(k, v));
                    } else {
                        Tensor ks = keys[l].slice(2, 0, length);
                        Tensor vs = values[l].slice(2, 0, length);
                        k.write(2, 0, ks);
                        v.write(2, 0, vs);
                        Tensor.evaluate(List.of(k, v));
                        ks.release();
                        vs.release();
                    }
                    keys[l].release();
                    values[l].release();
                }
                keys[l] = k;
                values[l] = v;
            }
            capacity = grown;
        }

        /**
         * Drops the middle once it is a quarter window long, so the copy happens every
         * {@code window / 4} steps rather than at every one.
         */
        void evict() {
            int keep = sinks + window;
            if (window == 0 || length <= keep + Math.max(1, window / 4)) {
                return;
            }
            int from = length - window;
            for (int l = 0; l < keys.length; l++) {
                Tensor k = keys[l].slice(2, from, length);
                Tensor v = values[l].slice(2, from, length);
                Tensor.evaluate(List.of(k, v));   // read before the buffers are written
                keys[l].write(2, sinks, k);
                values[l].write(2, sinks, v);
                Tensor.evaluate(List.of(keys[l], values[l]));
                k.release();
                v.release();
            }
            for (int b = 0; b < padding.length; b++) {
                boolean[] p = java.util.Arrays.copyOf(padding[b], keep);
                System.arraycopy(padding[b], from, p, sinks, window);
                padding[b] = p;
            }
            length = keep;
        }

        @Override
        public State truncate(int keep) {
            if (window > 0) {
                throw new UnsupportedOperationException("a state that forgets cannot go back");
            }
            if (keep < 0 || keep > length) {
                throw new IllegalArgumentException("cannot keep " + keep + " of " + length + " steps");
            }
            for (int b = 0; b < next.length; b++) {
                for (int t = keep; t < length; t++) {
                    if (!padding[b][t]) {
                        next[b]--;
                    }
                }
                padding[b] = java.util.Arrays.copyOf(padding[b], keep);
            }
            length = keep;   // what follows is overwritten and masked until then
            return this;
        }

        @Override
        public State select(int[] rows) {
            Cache c = rows(rows);
            if (capacity > 0) {
                release(this);
            }
            return c;
        }

        @Override
        public State fork() {
            int[] all = new int[next.length];
            for (int i = 0; i < all.length; i++) {
                all[i] = i;
            }
            return rows(all);
        }

        /** A new cache of chosen rows; this one stays as it is. */
        private Cache rows(int[] rows) {
            Cache c = new Cache(keys.length, rows.length, kvBits);
            c.sinks = sinks;
            c.window = window;
            if (capacity > 0) {
                List<Tensor> temps = new ArrayList<>();
                for (int l = 0; l < keys.length; l++) {
                    Tensor index = indices(rows, keys[l].device());
                    temps.add(index);
                    Tensor gk = keys[l].gather(0, index);
                    Tensor gv = values[l].gather(0, index);
                    if (quantized) {
                        temps.add(gk);
                        temps.add(gv);
                    }
                    c.keys[l] = requantized(gk);
                    c.values[l] = requantized(gv);
                }
                Tensor.evaluate(java.util.Arrays.asList(c.keys));
                Tensor.evaluate(java.util.Arrays.asList(c.values));
                for (Tensor t : temps) {
                    t.release();
                }
            }
            for (int i = 0; i < rows.length; i++) {
                c.padding[i] = padding[rows[i]].clone();
                c.next[i] = next[rows[i]];
            }
            c.length = length;
            c.capacity = capacity;
            return c;
        }

        @Override
        public State join(State other) {
            if (!(other instanceof Cache o) || o.keys.length != keys.length) {
                throw new IllegalArgumentException("only states of the same model join");
            }
            if (quantized || o.quantized || window > 0 || o.window > 0) {
                throw new UnsupportedOperationException("quantized and windowed caches do not join");
            }
            int batch = next.length + o.next.length;
            Cache c = new Cache(keys.length, batch, 0);
            int len = Math.max(length, o.length);
            Tensor any = capacity > 0 ? keys[0] : o.capacity > 0 ? o.keys[0] : null;
            if (any != null) {
                int cap = Math.max(len, Math.max(capacity, o.capacity));
                for (int l = 0; l < keys.length; l++) {
                    Tensor like = capacity > 0 ? keys[l] : o.keys[l];   // this layer's device and type
                    Tensor likeValues = capacity > 0 ? values[l] : o.values[l];
                    c.keys[l] = Tensor.concat(0, padded(keys[l], next.length, length, len, cap, like),
                            padded(o.keys[l], o.next.length, o.length, len, cap, like));
                    c.values[l] = Tensor.concat(0, padded(values[l], next.length, length, len, cap, likeValues),
                            padded(o.values[l], o.next.length, o.length, len, cap, likeValues));
                }
                Tensor.evaluate(java.util.Arrays.asList(c.keys));
                Tensor.evaluate(java.util.Arrays.asList(c.values));
                c.capacity = cap;
                release(this);
                release(o);
            }
            for (int b = 0; b < batch; b++) {
                Cache from = b < next.length ? this : o;
                int row = b < next.length ? b : b - next.length;
                boolean[] p = new boolean[len];
                int shift = len - from.length;
                java.util.Arrays.fill(p, 0, shift, true);
                System.arraycopy(from.padding[row], 0, p, shift, from.length);
                c.padding[b] = p;
                c.next[b] = from.next[row];
            }
            c.length = len;
            return c;
        }

        @Override
        public void close() {
            release(this);
            java.util.Arrays.fill(keys, null);
            java.util.Arrays.fill(values, null);
            capacity = 0;
        }

        private static void release(Cache c) {
            for (int l = 0; l < c.keys.length; l++) {
                if (c.keys[l] != null) {
                    c.keys[l].release();
                    c.values[l].release();
                }
            }
        }

        /** {@code rows} sequences of {@code length} cached steps moved to end at {@code len} in a buffer of {@code cap}. */
        private static Tensor padded(Tensor t, int rows, int length, int len, int cap, Tensor like) {
            Shape s = Shape.of(rows, like.shape().dim(1), cap, like.shape().dim(3));
            Tensor out = Tensor.zeros(s, like.dtype(), like.device());
            Tensor.evaluate(List.of(out));
            if (t != null && length > 0) {
                out.write(2, len - length, t.slice(2, 0, length));
            }
            return out;
        }

        /** Gathered values kept as quantized rows again, when this cache keeps them so. */
        private Tensor requantized(Tensor values) {
            if (!quantized) {
                return values;
            }
            Tensor q = Tensor.quantizedRows(values.shape(), values.dtype(), values.device(), kvBits);
            q.write(2, 0, values);
            return q;
        }
    }

    @Override
    public State newState(int batch) {
        return new Cache(config.layers(), batch, config.extras().mla().present() ? 0 : cacheBits);
    }

    /** The cache's heads, key size and value size: latent attention keeps one latent and one rotary key. */
    private int[] cacheShape() {
        LlamaConfig.Mla mla = config.extras().mla();
        return mla.present() ? new int[] {1, mla.kvRank(), mla.rope()}
                : new int[] {config.kvHeads(), config.headDim(), config.headDim()};
    }

    private void reserve(Cache cache, int steps) {
        int[] s = cacheShape();
        cache.reserve(steps, s[0], s[1], s[2], this::typeOf, this::deviceOf);
    }

    private volatile int cacheBits;

    /**
     * Sets whether states made from now on keep their keys and values as 8-bit levels with a
     * scale per head and step: half of float16's memory (a quarter of float32's), for long
     * texts, at a small loss of accuracy. Where the backend has a kernel for it, attention
     * reads the levels directly.
     *
     * @param quantized whether to quantize the cache
     * @return this model
     */
    public Llama quantizeCache(boolean quantized) {
        return quantizeCache(quantized ? 8 : 0);
    }

    /**
     * Sets the bit width for key and value caches made from now on: {@code 0} for unquantized,
     * {@code 8} for 8-bit per-row levels, or {@code 4} for 4-bit per-row levels (a quarter of
     * float16's memory) with an orthogonal Walsh-Hadamard rotation on power-of-two head sizes
     * to spread channel outliers before quantization.
     *
     * @param bits {@code 0}, {@code 4}, or {@code 8}
     * @return this model
     */
    public Llama quantizeCache(int bits) {
        if (bits != 0 && bits != 4 && bits != 8) {
            throw new IllegalArgumentException("cache bits must be 0, 4, or 8, got " + bits);
        }
        this.cacheBits = bits;
        return this;
    }

    private volatile int slidingWindow;
    private volatile int prefillChunk = 1024;

    /**
     * Sets sliding-window attention, as Mistral and some Qwen models use it: each step sees
     * only itself and the {@code steps - 1} before it, in {@link #forward}, {@link #loss} and
     * through a state alike.
     *
     * @param steps the window, or 0 for full causal attention
     * @return this model
     */
    public Llama slidingWindow(int steps) {
        if (steps < 0) {
            throw new IllegalArgumentException("window must be at least 0, got " + steps);
        }
        this.slidingWindow = steps;
        return this;
    }

    /**
     * Sets how many new tokens a state reads at once: a longer prompt is read in pieces of
     * this many steps, so the attention scores and mask stay {@code chunk x cache} rather than
     * growing with the square of the prompt. The results are the same.
     *
     * @param steps the steps per piece, or 0 to read any prompt at once
     * @return this model
     */
    public Llama prefillChunk(int steps) {
        if (steps < 0) {
            throw new IllegalArgumentException("chunk must be at least 0, got " + steps);
        }
        this.prefillChunk = steps;
        return this;
    }

    /**
     * A state that forgets the middle of long sequences, as StreamingLLM does (Xiao et al.,
     * 2024): it keeps the first {@code sinks} steps, which attention leans on, and the last
     * {@code window}, so memory and time per token stay bounded however long the text. Keys
     * keep the positions they were read at. It cannot {@linkplain State#truncate go back}.
     *
     * @param batch the number of sequences
     * @param sinks the first steps always kept
     * @param window the latest steps kept
     * @return an empty state
     */
    public State newState(int batch, int sinks, int window) {
        if (sinks < 0 || window < 1) {
            throw new IllegalArgumentException("sinks must be at least 0 and window at least 1, got " + sinks + ", "
                    + window);
        }
        Cache c = new Cache(config.layers(), batch, config.extras().mla().present() ? 0 : cacheBits);
        c.sinks = sinks;
        c.window = window;
        return c;
    }

    /**
     * Saves a state to a file, as llama.cpp's prompt cache does: a long document or chat read
     * once can be picked up again later without reading it again. The keys and values go in
     * as safetensors with the positions and padding in the metadata.
     *
     * @param state a state of this model
     * @param file the file to write
     */
    public void saveState(State state, Path file) {
        Cache c = (Cache) Objects.requireNonNull(state, "state");
        if (c.next.length == 0) {
            throw new IllegalArgumentException("an empty state");
        }
        Map<String, Tensor> tensors = new LinkedHashMap<>();
        if (c.length > 0) {
            for (int l = 0; l < c.keys.length; l++) {
                tensors.put("keys." + l, plain(c.keys[l].slice(2, 0, c.length)));
                tensors.put("values." + l, plain(c.values[l].slice(2, 0, c.length)));
            }
        }
        Map<String, Object> meta = new LinkedHashMap<>();
        meta.put("layers", (long) c.keys.length);
        meta.put("length", (long) c.length);
        meta.put("sinks", (long) c.sinks);
        meta.put("window", (long) c.window);
        meta.put("quantized", c.quantized);
        meta.put("quantizedBits", (long) c.kvBits);
        List<Object> next = new ArrayList<>();
        List<Object> padding = new ArrayList<>();
        for (int b = 0; b < c.next.length; b++) {
            next.add((long) c.next[b]);
            StringBuilder p = new StringBuilder();
            for (int t = 0; t < c.length; t++) {
                p.append(c.padding[b][t] ? '1' : '0');
            }
            padding.add(p.toString());
        }
        meta.put("next", next);
        meta.put("padding", padding);
        io.github.zzuegg.brainiac.io.SafeTensors.write(file, tensors,
                Map.of("brainiac.state", Json.write(meta), "model", config.architecture()));
    }

    /**
     * Reads a state {@link #saveState saved} from this model (or one of the same shape).
     *
     * @param file the file
     * @return the state, ready to read more tokens
     */
    public State loadState(Path file) {
        try (io.github.zzuegg.brainiac.io.SafeTensors st = io.github.zzuegg.brainiac.io.SafeTensors.open(file)) {
            String text = st.metadata().get("brainiac.state");
            if (text == null) {
                throw new IllegalArgumentException(file + " is not a saved state");
            }
            Map<String, Object> meta = Json.object(Json.parse(text));
            if (Json.integer(meta, "layers") != blocks.size()) {
                throw new IllegalArgumentException(file + " is a state of a model with " + meta.get("layers")
                        + " blocks, not " + blocks.size());
            }
            List<Object> next = Json.array(meta.get("next"));
            List<Object> padding = Json.array(meta.get("padding"));
            int length = (int) Json.integer(meta, "length");
            int kvBits = meta.containsKey("quantizedBits") ? (int) Json.integer(meta, "quantizedBits")
                    : (Boolean.TRUE.equals(meta.get("quantized")) ? 8 : 0);
            Cache c = new Cache(blocks.size(), next.size(), kvBits);
            c.sinks = (int) Json.integer(meta, "sinks");
            c.window = (int) Json.integer(meta, "window");
            for (int b = 0; b < next.size(); b++) {
                c.next[b] = ((Number) next.get(b)).intValue();
                String p = (String) padding.get(b);
                c.padding[b] = new boolean[length];
                for (int t = 0; t < length; t++) {
                    c.padding[b][t] = p.charAt(t) == '1';
                }
            }
            if (length > 0) {
                reserve(c, length);
                int[] cs = cacheShape();
                for (int l = 0; l < blocks.size(); l++) {
                    if (!st.shape("keys." + l).equals(Shape.of(next.size(), cs[0], length, cs[1]))
                            || !st.shape("values." + l).equals(Shape.of(next.size(), cs[0], length, cs[2]))) {
                        throw new IllegalArgumentException(file + " does not fit this model's keys");
                    }
                    c.keys[l].write(2, 0, st.tensor("keys." + l, deviceOf(l), typeOf(l)));
                    c.values[l].write(2, 0, st.tensor("values." + l, deviceOf(l), typeOf(l)));
                }
                c.length = length;
            }
            return c;
        }
    }

    /**
     * Runs the whole model over sequences, for training and scoring: logits for every step.
     *
     * @param tokens {@code [batch][steps]} token ids, all sequences the same length
     * @return logits {@code [batch, steps, vocab]} in the model's type
     */
    public Var forward(int[][] tokens) {
        int batch = tokens.length;
        int steps = tokens[0].length;
        int[][] positions = new int[batch][steps];
        for (int b = 0; b < batch; b++) {
            for (int t = 0; t < steps; t++) {
                positions[b][t] = t;
            }
        }
        if (insert != null && insert.grids != null) {
            multiPositions = gridPositions(tokens, new int[batch]);
        }
        try {
            return run(tokens, positions, null, null);
        } finally {
            multiPositions = null;
        }
    }

    /**
     * As {@link #forward(int[][])}, with outside embeddings (image features from a
     * vision-language model's projector) in place of a placeholder token: each occurrence of
     * {@code placeholder}, row by row, takes the next row of {@code embeddings}.
     *
     * @param tokens {@code [batch][steps]} token ids, all sequences the same length
     * @param placeholder the token the embeddings replace
     * @param embeddings {@code [occurrences, hidden]}
     * @return logits {@code [batch, steps, vocab]} in the model's type
     */
    public Var forward(int[][] tokens, int placeholder, Tensor embeddings) {
        return inserting(placeholder, embeddings, false, () -> forward(tokens));
    }

    /**
     * As {@link #forward(int[][], int, Tensor)}, optionally with each run of consecutive
     * placeholders attending to itself both ways (as Gemma 3 reads an image).
     *
     * @param tokens {@code [batch][steps]} token ids, all sequences the same length
     * @param placeholder the token the embeddings replace
     * @param embeddings {@code [occurrences, hidden]}
     * @param bidirectional whether a run of placeholders sees all of itself
     * @return logits {@code [batch, steps, vocab]} in the model's type
     */
    public Var forward(int[][] tokens, int placeholder, Tensor embeddings, boolean bidirectional) {
        return inserting(placeholder, embeddings, bidirectional, () -> forward(tokens));
    }

    /**
     * As {@link #next}, with outside embeddings in place of a placeholder token (see
     * {@link #forward(int[][], int, Tensor)}): how a vision-language model reads a prompt
     * with images. The calls that follow read tokens as usual.
     *
     * @param state the state; updated
     * @param tokens the new tokens per sequence
     * @param placeholder the token the embeddings replace
     * @param embeddings {@code [occurrences, hidden]}, in order
     * @return the next-token logits {@code [batch, vocab]}, float32
     */
    public Tensor next(State state, int[][] tokens, int placeholder, Tensor embeddings) {
        return inserting(placeholder, embeddings, false, () -> next(state, tokens, null));
    }

    /**
     * As {@link #next(State, int[][], int, Tensor)}, optionally with each run of consecutive
     * placeholders attending to itself both ways (as Gemma 3 reads an image; a run must not
     * cross a {@linkplain #prefillChunk prefill chunk}).
     *
     * @param state the state; updated
     * @param tokens the new tokens per sequence
     * @param placeholder the token the embeddings replace
     * @param embeddings {@code [occurrences, hidden]}, in order
     * @param bidirectional whether a run of placeholders sees all of itself
     * @return the next-token logits {@code [batch, vocab]}, float32
     */
    public Tensor next(State state, int[][] tokens, int placeholder, Tensor embeddings, boolean bidirectional) {
        return inserting(placeholder, embeddings, bidirectional, () -> next(state, tokens, null));
    }

    /** Embeddings that replace a placeholder token, consumed in order across prefill chunks. */
    private static final class Insert {
        final int token;
        final Tensor rows;
        final boolean bidirectional;
        int used;

        /** Per image, its {height, width} in tokens, for 3D rotary positions; or null. */
        int[][] grids;
        int gridsUsed;

        Insert(int token, Tensor rows, boolean bidirectional) {
            this.token = token;
            this.rows = rows;
            this.bidirectional = bidirectional;
        }
    }

    private Insert insert;

    /** Qwen2-VL's rotary sections (of the frequency pairs: time, height, width), or null. */
    private int[] ropeSections;

    /** The current call's 3D positions {@code [3][batch][steps]}, or null for 1D ones. */
    private int[][][] multiPositions;

    /**
     * Turns on Qwen2-VL's 3D rotary positions: the frequency pairs split in sections that
     * rotate by a token's time, height and width positions (all equal for text).
     */
    void ropeSections(int[] sections) {
        int sum = 0;
        for (int v : sections) {
            sum += v;
        }
        if (sections.length != 3 || sum * 2 != config.rope().dim()) {
            throw new IllegalArgumentException("rotary sections " + java.util.Arrays.toString(sections)
                    + " do not split " + config.rope().dim() / 2 + " frequency pairs in three");
        }
        ropeSections = sections.clone();
    }

    /**
     * As {@link #next(State, int[][], int, Tensor)} for a model with {@linkplain
     * #ropeSections 3D positions}: each run of placeholders is an image of {@code grids[i]}
     * tokens (height, width), placed at the run's start and spanning the larger of the two.
     */
    Tensor next(State state, int[][] tokens, int placeholder, Tensor embeddings, int[][] grids) {
        return inserting(placeholder, embeddings, false, grids, () -> next(state, tokens, null));
    }

    /** As {@link #forward(int[][], int, Tensor)} with images placed in 3D (see the {@code next} above). */
    Var forward(int[][] tokens, int placeholder, Tensor embeddings, int[][] grids) {
        return inserting(placeholder, embeddings, false, grids, () -> forward(tokens));
    }

    /**
     * Qwen2-VL's positions {@code [3][batch][steps]} from each row's next position: text
     * moves all three by one; an image's tokens share its start in time and count rows and
     * columns from it, and the text after it starts past its larger side.
     */
    private int[][][] gridPositions(int[][] tokens, int[] start) {
        int batch = tokens.length;
        int steps = tokens[0].length;
        int[][][] out = new int[3][batch][steps];
        for (int b = 0; b < batch; b++) {
            int cur = start[b];
            int t = 0;
            while (t < steps) {
                if (tokens[b][t] != insert.token) {
                    out[0][b][t] = out[1][b][t] = out[2][b][t] = cur++;
                    t++;
                    continue;
                }
                if (insert.gridsUsed >= insert.grids.length) {
                    throw new IllegalArgumentException("more images than the " + insert.grids.length + " grids given");
                }
                int[] g = insert.grids[insert.gridsUsed++];
                for (int k = 0; k < g[0] * g[1]; k++, t++) {
                    if (t >= steps || tokens[b][t] != insert.token) {
                        throw new IllegalArgumentException("an image of " + g[0] + " x " + g[1]
                                + " tokens needs as many placeholders in one run");
                    }
                    out[0][b][t] = cur;
                    out[1][b][t] = cur + k / g[1];
                    out[2][b][t] = cur + k % g[1];
                }
                cur += Math.max(g[0], g[1]);
            }
            start[b] = cur;
        }
        return out;
    }

    /**
     * Per token, the index of its run of placeholders that attends both ways, or -1; {@code
     * null} when no run does.
     */
    private int[][] runs(int[][] tokens) {
        if (insert == null || !insert.bidirectional) {
            return null;
        }
        int[][] out = new int[tokens.length][];
        boolean any = false;
        for (int b = 0; b < tokens.length; b++) {
            out[b] = new int[tokens[b].length];
            int run = -1;
            for (int t = 0; t < tokens[b].length; t++) {
                if (tokens[b][t] == insert.token) {
                    if (t == 0 || tokens[b][t - 1] != insert.token) {
                        run++;
                    }
                    out[b][t] = run;
                    any = true;
                } else {
                    out[b][t] = -1;
                }
            }
        }
        return any ? out : null;
    }

    private <T> T inserting(int placeholder, Tensor embeddings, boolean bidirectional,
            java.util.function.Supplier<T> body) {
        return inserting(placeholder, embeddings, bidirectional, null, body);
    }

    private <T> T inserting(int placeholder, Tensor embeddings, boolean bidirectional, int[][] grids,
            java.util.function.Supplier<T> body) {
        if (embeddings.shape().rank() != 2 || embeddings.shape().dim(1) != config.hidden()) {
            throw new IllegalArgumentException("embeddings must be [n, " + config.hidden() + "], got "
                    + embeddings.shape());
        }
        Insert in = new Insert(placeholder, embeddings.to(device).to(dtype), bidirectional);
        if (grids != null && ropeSections == null) {
            throw new IllegalStateException("images placed in 3D need rotary sections");
        }
        in.grids = grids;
        insert = in;
        try {
            T out = body.get();
            if (in.used != embeddings.shape().dim(0)) {
                throw new IllegalArgumentException("the tokens hold " + in.used + " placeholders for "
                        + embeddings.shape().dim(0) + " embeddings");
            }
            return out;
        } finally {
            insert = null;
        }
    }

    /**
     * The next-token cross-entropy of sequences, for training: the mean over every step but
     * the last of {@code -log p(next token)}. The output layer runs a few thousand rows at a
     * time (see {@link Functional#linearCrossEntropy}), so the {@code [tokens, vocab]} logits
     * are never stored whole.
     *
     * @param tokens {@code [batch][steps]} token ids, all sequences the same length
     * @return the loss, a scalar
     */
    public Var loss(int[][] tokens) {
        return loss(tokens, Math.max(1, (1 << 24) / config.vocabSize()));
    }

    /**
     * {@link #loss(int[][])} with the rows of logits computed at a time.
     *
     * @param tokens {@code [batch][steps]} token ids
     * @param chunk rows of logits at a time
     * @return the loss
     */
    public Var loss(int[][] tokens, int chunk) {
        int batch = tokens.length;
        int steps = tokens[0].length;
        int[][] positions = new int[batch][steps];
        float[] next = new float[batch * steps];
        for (int b = 0; b < batch; b++) {
            for (int t = 0; t < steps; t++) {
                positions[b][t] = t;
                next[b * steps + t] = t + 1 < steps ? tokens[b][t + 1] : -1;   // the last step predicts nothing
            }
        }
        return loss(tokens, next, positions, null, chunk);
    }

    /**
     * The cross-entropy of instruction-tuning data: padded or packed rows where only the
     * marked tokens count (see {@link InstructionData}). Packed examples see only their own
     * earlier tokens, and each starts again at position 0.
     *
     * @param batch the rows
     * @return the mean over the tokens that count
     */
    public Var loss(InstructionData.Batch batch) {
        int rows = batch.tokens().length;
        int steps = batch.tokens()[0].length;
        int[][] positions = new int[rows][steps];
        float[] next = new float[rows * steps];
        boolean packed = false;
        for (int b = 0; b < rows; b++) {
            int[] seg = batch.segments()[b];
            for (int t = 0; t < steps; t++) {
                boolean continues = t > 0 && seg[t] == seg[t - 1];
                positions[b][t] = continues ? positions[b][t - 1] + 1 : 0;
                packed |= t > 0 && seg[t] != seg[t - 1] && seg[t] != 0;
                next[b * steps + t] = batch.targets()[b][t];
            }
        }
        Tensor[] masks = null;
        if (packed) {
            masks = new Tensor[blocks.size()];
            Map<String, Tensor> byWindow = new java.util.HashMap<>();
            for (int l = 0; l < masks.length; l++) {
                int window = windowOf(l);
                Device d = deviceOf(l);
                DType t = typeOf(l);
                masks[l] = byWindow.computeIfAbsent(window + " " + d + " " + t,
                        k -> segmentMask(batch.segments(), window, d, t));
            }
        }
        return loss(batch.tokens(), next, positions, masks, Math.max(1, (1 << 24) / config.vocabSize()));
    }

    /**
     * The log-probability of each row's marked tokens, summed: {@code sum log p(target)} over
     * the steps whose target is not -1, as preference losses such as DPO need (see
     * {@link PreferenceTraining}). Unlike {@link #loss(InstructionData.Batch)} it holds the
     * {@code [tokens, vocab]} log-probabilities, so it suits short rows.
     *
     * @param batch padded rows, one example each (see {@link InstructionData#pad})
     * @return {@code [rows]}
     */
    public Var sequenceLogProbs(InstructionData.Batch batch) {
        int rows = batch.tokens().length;
        int steps = batch.tokens()[0].length;
        int[][] positions = new int[rows][steps];
        float[] next = new float[rows * steps];
        for (int b = 0; b < rows; b++) {
            int[] seg = batch.segments()[b];
            for (int t = 0; t < steps; t++) {
                if (t > 0 && seg[t] != seg[t - 1] && seg[t] != 0) {
                    throw new IllegalArgumentException("sequenceLogProbs needs one example per row, not packed rows");
                }
                positions[b][t] = t;
                next[b * steps + t] = batch.targets()[b][t];
            }
        }
        Var h = hidden(batch.tokens(), positions, null, null).reshape(rows * steps, config.hidden());
        Var logits = softcap(head(h, false));
        Tensor ids = Tensor.of(Shape.of(rows * steps, 1), next, headDevice());
        Tensor pick = ids.equalTo(Tensor.arange(config.vocabSize()).to(headDevice())).to(logits.value().dtype());
        Var logp = logits.sub(logits.logsumexp(-1, true));
        return logp.mul(pick).sum(-1, false).reshape(rows, steps).sum(1, false);
    }

    /** Causal within each segment, optionally windowed: {@code [rows, 1, steps, steps]}. */
    private Tensor segmentMask(int[][] segments, int window, Device device, DType dtype) {
        int rows = segments.length;
        int steps = segments[0].length;
        float[] m = new float[rows * steps * steps];
        for (int b = 0; b < rows; b++) {
            for (int t = 0; t < steps; t++) {
                for (int k = 0; k < steps; k++) {
                    if (k > t || segments[b][k] != segments[b][t] || window > 0 && k <= t - window) {
                        m[(b * steps + t) * steps + k] = -1e9f;
                    }
                }
            }
        }
        return Tensor.of(Shape.of(rows, 1, steps, steps), m, device).to(dtype);
    }

    private Var loss(int[][] tokens, float[] next, int[][] positions, Tensor[] masks, int chunk) {
        int batch = tokens.length;
        int steps = tokens[0].length;
        Var h = hidden(tokens, positions, null, masks).reshape(batch * steps, config.hidden());
        Tensor ids = Tensor.of(Shape.of(batch * steps), next, headDevice());
        if (config.extras().finalSoftcap() > 0) {
            return Functional.crossEntropy(softcap(head(h, false)).reshape(batch * steps, config.vocabSize()), ids);
        }
        if (lmHead != null && lmHead.bias() != null) {
            return Functional.crossEntropy(lmHead.apply(h).reshape(batch * steps, config.vocabSize()), ids);
        }
        if (lmHead != null && lmHead.loraA != null) {
            return Functional.crossEntropy(lmHead.apply(h).reshape(batch * steps, config.vocabSize()), ids);
        }
        Var weight = lmHead != null ? lmHead.base()
                : tiedOnHead != null ? tiedOnHead.transpose()   // a split model's copy: it does not learn
                : base(embed).transpose();
        return Functional.linearCrossEntropy(h, weight, ids, chunk);
    }

    @Override
    public Tensor next(State state, int[][] tokens, boolean[][] padding) {
        return read(state, tokens, padding, false);
    }

    @Override
    public Tensor next(State state, Tensor tokens, boolean[][] padding) {
        int batch = ((Cache) Objects.requireNonNull(state, "state")).next.length;
        if (insert != null || tokens.size() != batch || !tokens.device().equals(device)) {
            return LanguageModel.super.next(state, tokens, padding);
        }
        deviceTokens.set(tokens.reshape(batch));
        try {
            return read(state, new int[batch][1], padding, false);
        } finally {
            deviceTokens.remove();
        }
    }

    @Override
    public boolean readsDeviceTokens() {
        return headDevice().equals(device);
    }

    @Override
    public Tensor nextAll(State state, int[][] tokens) {
        return read(state, tokens, null, true);
    }

    /**
     * As {@link #next}, also giving the final normalized hidden states of the new tokens,
     * the input of the output layer: for retrieval by hidden state (kNN-LM), probes and
     * steering.
     *
     * @param state the state; updated
     * @param tokens the new tokens per sequence
     * @param padding which new tokens are padding, or {@code null}
     * @return the next-token logits {@code [batch, vocab]} and the hidden states
     *     {@code [batch, steps, hidden]}, both float32
     */
    public Tensor[] nextWithHidden(State state, int[][] tokens, boolean[][] padding) {
        Tensor[] hidden = new Tensor[1];
        Tensor logits = read(state, tokens, padding, false, hidden);
        return new Tensor[] {logits, hidden[0]};
    }

    /**
     * As {@link #nextWithHidden(State, int[][], boolean[][])}, with outside embeddings in
     * place of a placeholder token (see {@link #forward(int[][], int, Tensor)}). A model
     * that reads only embeddings, such as a speech model whose every input is a sum of
     * codec and text embeddings, passes the placeholder at every step.
     *
     * @param state the state; updated
     * @param tokens the new tokens per sequence
     * @param placeholder the token the embeddings replace
     * @param embeddings {@code [occurrences, hidden]}, in order
     * @return the next-token logits {@code [batch, vocab]} and the hidden states
     *     {@code [batch, steps, hidden]}, both float32
     */
    public Tensor[] nextWithHidden(State state, int[][] tokens, int placeholder, Tensor embeddings) {
        return inserting(placeholder, embeddings, false, () -> nextWithHidden(state, tokens, null));
    }

    /** How {@link #embed} turns a sequence's hidden states into one vector. */
    public enum Pooling {
        /** The last token's hidden state, as Qwen3-Embedding and other decoder embedders do. */
        LAST,
        /** The mean over the sequence's tokens. */
        MEAN
    }

    /**
     * Sentence embeddings from the final normalized hidden states, for retrieval and
     * similarity with decoder embedding models (Qwen3-Embedding, gte-Qwen2, e5-mistral).
     * Sequences may differ in length; each is padded after its end, which a causal model
     * never looks at.
     *
     * @param tokens the token ids of each sequence, none empty
     * @param pooling how the steps are pooled
     * @param normalize whether each vector is scaled to length 1, for cosine similarity by
     *     dot product
     * @return {@code [sequences][hidden]}
     */
    public float[][] embed(int[][] tokens, Pooling pooling, boolean normalize) {
        int batch = tokens.length;
        int steps = 0;
        for (int[] t : tokens) {
            if (t.length == 0) {
                throw new IllegalArgumentException("cannot embed an empty sequence");
            }
            steps = Math.max(steps, t.length);
        }
        int[][] padded = new int[batch][steps];
        boolean[][] pad = new boolean[batch][steps];
        boolean any = false;
        for (int b = 0; b < batch; b++) {
            System.arraycopy(tokens[b], 0, padded[b], 0, tokens[b].length);
            for (int t = tokens[b].length; t < steps; t++) {
                pad[b][t] = true;
                any = true;
            }
        }
        State state = newState(batch);
        float[] h;
        try {
            Tensor[] out = nextWithHidden(state, padded, any ? pad : null);
            h = out[1].toArray();
            out[0].release();
            out[1].release();
        } finally {
            state.close();
        }
        int hidden = config.hidden();
        float[][] result = new float[batch][hidden];
        for (int b = 0; b < batch; b++) {
            int n = tokens[b].length;
            float[] v = result[b];
            if (pooling == Pooling.LAST) {
                System.arraycopy(h, (b * steps + n - 1) * hidden, v, 0, hidden);
            } else {
                for (int t = 0; t < n; t++) {
                    int at = (b * steps + t) * hidden;
                    for (int i = 0; i < hidden; i++) {
                        v[i] += h[at + i] / n;
                    }
                }
            }
            if (normalize) {
                double sq = 0;
                for (float x : v) {
                    sq += (double) x * x;
                }
                float inv = (float) (1 / Math.max(Math.sqrt(sq), 1e-12));
                for (int i = 0; i < hidden; i++) {
                    v[i] *= inv;
                }
            }
        }
        return result;
    }

    private Tensor read(State state, int[][] tokens, boolean[][] padding, boolean everyStep) {
        return read(state, tokens, padding, everyStep, null);
    }

    private Tensor read(State state, int[][] tokens, boolean[][] padding, boolean everyStep, Tensor[] hiddenOut) {
        // logits come back as tensors: nothing here is differentiated, so no graph is kept
        return Var.noGrad(() -> readSteps(state, tokens, padding, everyStep, hiddenOut));
    }

    private Tensor readSteps(State state, int[][] tokens, boolean[][] padding, boolean everyStep,
            Tensor[] hiddenOut) {
        Cache cache = (Cache) Objects.requireNonNull(state, "state");
        int batch = tokens.length;
        int steps = tokens[0].length;
        int chunk = prefillChunk;
        if (chunk > 0 && steps > chunk) {
            List<Tensor> outs = new ArrayList<>();
            List<Tensor> hiddens = new ArrayList<>();
            for (int from = 0; from < steps; from += chunk) {
                int to = Math.min(steps, from + chunk);
                int[][] part = new int[batch][];
                boolean[][] pad = padding == null ? null : new boolean[batch][];
                for (int b = 0; b < batch; b++) {
                    part[b] = java.util.Arrays.copyOfRange(tokens[b], from, to);
                    if (pad != null) {
                        pad[b] = java.util.Arrays.copyOfRange(padding[b], from, to);
                    }
                }
                Tensor[] h = hiddenOut == null ? null : new Tensor[1];
                boolean computeLogits = everyStep || to == steps;
                Tensor out = readAtOnce(cache, part, pad, everyStep, computeLogits, h);
                if (computeLogits) {
                    outs.add(out);
                }
                if (h != null) {
                    hiddens.add(h[0]);
                }
            }
            if (hiddenOut != null) {
                hiddenOut[0] = Tensor.concat(1, hiddens.toArray(Tensor[]::new));
            }
            return outs.size() == 1 ? outs.getFirst() : Tensor.concat(1, outs.toArray(Tensor[]::new));
        }
        return readAtOnce(cache, tokens, padding, everyStep, true, hiddenOut);
    }

    private Tensor readAtOnce(Cache cache, int[][] tokens, boolean[][] padding, boolean everyStep,
            boolean computeLogits, Tensor[] hiddenOut) {
        int batch = tokens.length;
        int steps = tokens[0].length;
        if (batch != cache.next.length) {
            throw new IllegalArgumentException("the state holds " + cache.next.length + " sequences, got " + batch);
        }
        reserve(cache, steps);
        int[] start = cache.next.clone();
        int[][] positions = new int[batch][steps];
        boolean[][] keysPad = new boolean[batch][];
        boolean hasPadding = false;
        for (int b = 0; b < batch; b++) {
            keysPad[b] = java.util.Arrays.copyOf(cache.padding[b], cache.length + steps);
            for (int k = 0; k < cache.length; k++) {
                if (keysPad[b][k]) {
                    hasPadding = true;
                }
            }
            for (int t = 0; t < steps; t++) {
                boolean pad = padding != null && padding[b][t];
                keysPad[b][cache.length + t] = pad;
                if (pad) {
                    hasPadding = true;
                }
                positions[b][t] = pad ? 1 : cache.next[b]++;
            }
        }
        // 3D positions: images move the next position by their larger side, not their size
        int[][][] multi = null;
        if (ropeSections != null) {
            if (insert != null && insert.grids != null) {
                multi = gridPositions(tokens, start);
                for (int b = 0; b < batch; b++) {
                    cache.next[b] = start[b];
                }
            }
        }
        // causal, padding and the buffer's unused end: [batch, 1, steps, capacity]; one per window.
        // Without padding, sliding windows, bidirectional runs, MLA, or attention softcap, attention
        // reads the active prefix directly via Tensor.attention(..., cache.length + steps) with no mask.
        int[][] runs = runs(tokens);
        boolean alwaysMask = hasPadding || runs != null || config.extras().mla().present()
                || config.extras().attentionSoftcap() > 0;
        Tensor[] masks = new Tensor[blocks.size()];
        Map<String, Tensor> byWindow = new java.util.HashMap<>();
        for (int l = 0; l < masks.length; l++) {
            int window = windowOf(l);
            if (!alwaysMask && window == 0) {
                continue;
            }
            Device d = deviceOf(l);
            DType t = typeOf(l);
            masks[l] = byWindow.computeIfAbsent(window + " " + d + " " + t,
                    k -> cacheMask(cache, keysPad, steps, window, d, t, runs));
        }
        Var x;
        multiPositions = multi;
        try {
            x = hidden(tokens, positions, cache, masks);
        } finally {
            multiPositions = null;
        }
        cache.padding = keysPad;
        cache.length += steps;
        Tensor out = null;
        if (computeLogits) {
            // slice the last step BEFORE the vocabulary projection when only next-token logits are needed
            Var headIn = everyStep || steps == 1 ? x : x.slice(1, steps - 1, steps);
            Var logits = softcap(head(headIn, true));
            out = everyStep ? logits.value().to(DType.FLOAT32)
                    : logits.value().reshape(batch, config.vocabSize()).to(DType.FLOAT32);
        }
        // computed before the next step writes into the cache it read, and before masks are released
        if (hiddenOut != null) {
            hiddenOut[0] = x.value().to(DType.FLOAT32);
            if (out != null) {
                Tensor.evaluate(List.of(out, hiddenOut[0]));
            } else {
                Tensor.evaluate(List.of(hiddenOut[0]));
            }
        } else if (out != null) {
            Tensor.evaluate(List.of(out));
        } else {
            Tensor.evaluate(List.of(x.value()));
            x.value().release();
        }
        for (Tensor mask : byWindow.values()) {
            mask.release();
        }
        cache.evict();
        return out;
    }

    private Tensor cacheMask(Cache cache, boolean[][] keysPad, int steps, int window, Device device, DType dtype,
            int[][] runs) {
        int batch = keysPad.length;
        int keys = cache.capacity;
        float[] m = new float[batch * steps * keys];
        for (int b = 0; b < batch; b++) {
            for (int t = 0; t < steps; t++) {
                int row = (b * steps + t) * keys;
                for (int k = 0; k < keys; k++) {
                    int at = k - cache.length;
                    boolean together = runs != null && at > t && at < steps && runs[b][t] >= 0
                            && runs[b][at] == runs[b][t];
                    if (k > cache.length + t && !together || keysPad[b][Math.min(k, keysPad[b].length - 1)]
                            || window > 0 && k <= cache.length + t - window) {
                        m[row + k] = -1e9f;
                    }
                }
            }
        }
        return Tensor.of(Shape.of(batch, 1, steps, keys), m, device).to(dtype);
    }

    private Var run(int[][] tokens, int[][] positions, Cache cache, Tensor[] masks) {
        return run(tokens, positions, cache, masks, null, false);
    }

    /**
     * The logits of {@code tokens}; with {@code lastOnly} of their last step only, which is all
     * a prompt's reading needs: the output layer then multiplies one row, not every step's (a
     * 7B model's 928-token prompt otherwise unpacked its 1 GB output layer for the product).
     */
    private Var run(int[][] tokens, int[][] positions, Cache cache, Tensor[] masks, Var[] hiddenOut,
            boolean lastOnly) {
        Var x = hidden(tokens, positions, cache, masks);
        if (hiddenOut != null) {
            hiddenOut[0] = x;
        }
        int steps = tokens[0].length;
        if (lastOnly && steps > 1) {
            x = x.slice(1, steps - 1, steps);
        }
        return softcap(head(x, cache != null));
    }

    /** Gemma 2's {@code cap tanh(logits / cap)}, or the logits as they are. */
    private Var softcap(Var logits) {
        float cap = config.extras().finalSoftcap();
        return cap > 0 ? logits.mul(1 / cap).tanh().mul(cap) : logits;
    }

    private Var head(Var x, boolean decoding) {
        if (lmHead != null) {
            return lmHead.apply(x);
        }
        // tied: while decoding, a transposed copy of the embeddings made once; while
        // training, through the embeddings so they get the gradient
        // decoding keeps a transposed copy of the embeddings, except on a device that reads
        // the transpose in place (Vulkan, HIP), saving the copy's memory (272 MB for Qwen2.5-0.5B);
        // elsewhere (CPU, CUDA) each token would otherwise copy the whole matrix
        if (tiedOnHead != null) {
            return x.matmul(tiedOnHead.transpose());
        }
        boolean copy = decoding && !embed.value().device().readsTransposedInPlace();
        return x.matmul(copy ? Var.of(tiedHead()) : base(embed).transpose());
    }

    /** The final normalized hidden states {@code [batch, steps, hidden]}. */
    private Var hidden(int[][] tokens, int[][] positions, Cache cache, Tensor[] masks) {
        int batch = tokens.length;
        int steps = tokens[0].length;
        int[] flat = new int[batch * steps];
        for (int b = 0; b < batch; b++) {
            System.arraycopy(tokens[b], 0, flat, b * steps, steps);
        }
        LlamaConfig.Extras e = config.extras();
        int[] lookup = flat;
        if (insert != null) {
            // the placeholder need not be in the vocabulary: it reads row 0, then is replaced
            lookup = flat.clone();
            for (int i = 0; i < lookup.length; i++) {
                if (lookup[i] == insert.token) {
                    lookup[i] = 0;
                }
            }
        }
        Tensor onDevice = deviceTokens.get();
        Tensor ids = onDevice != null && insert == null ? onDevice : indices(lookup, device);
        Var x = base(embed).gather(0, ids).reshape(batch, steps, config.hidden());
        if (e.scaleEmbeddings()) {
            // as Gemma: the factor rounded to the model's type first
            x = x.mul(Tensor.full(Shape.of(), (float) Math.sqrt(config.hidden()), Device.cpu()).to(dtype).item());
        }
        if (insert != null) {
            // the placeholders read rows appended after the token embeddings
            int[] from = new int[flat.length];
            int n = flat.length;
            int count = 0;
            for (int i = 0; i < flat.length; i++) {
                from[i] = flat[i] == insert.token ? n + count++ : i;
            }
            if (count > 0) {
                if (insert.used + count > insert.rows.shape().dim(0)) {
                    throw new IllegalArgumentException("more placeholders than the " + insert.rows.shape().dim(0)
                            + " embeddings given");
                }
                Var rows = Var.of(insert.rows.slice(0, insert.used, insert.used + count));
                insert.used += count;
                x = Var.concat(0, x.reshape(n, config.hidden()), rows).gather(0, indices(from, device))
                        .reshape(batch, steps, config.hidden());
            }
        }
        int[][] runs = masks == null ? runs(tokens) : null;
        if (runs != null) {
            masks = new Tensor[blocks.size()];
            Map<String, Tensor> byWindow = new java.util.HashMap<>();
            for (int l = 0; l < blocks.size(); l++) {
                int window = windowOf(l);
                Device d = deviceOf(l);
                DType t = typeOf(l);
                masks[l] = byWindow.computeIfAbsent(window + " " + d + " " + t, k -> runMask(runs, window, d, t));
            }
        }
        if (masks == null) {
            masks = new Tensor[blocks.size()];
            Map<String, Tensor> byWindow = new java.util.HashMap<>();
            for (int l = 0; l < blocks.size(); l++) {
                int window = windowOf(l);
                if (window > 0 && steps > window) {
                    Device d = deviceOf(l);
                    DType t = typeOf(l);
                    masks[l] = byWindow.computeIfAbsent(window + " " + d + " " + t, k -> mask(steps, window, d, t));
                }
            }
        }
        boolean decoding = cache != null;
        boolean recompute = checkpointing && !decoding;
        // decoding: each block's last residual add runs with the next normalization
        Var delta = null;
        for (int l = 0; l < blocks.size(); l++) {
            if (delta != null && (!x.value().device().equals(deviceOf(l)) || x.dtype() != typeOf(l))) {
                x = x.add(delta);   // crossing a device split
                delta = null;
            }
            x = x.to(deviceOf(l)).to(typeOf(l));   // crossing a device split
            int layer = l;
            Tensor[] m = masks;
            if (recompute) {
                // activation checkpointing: the block runs again for its gradients
                x = io.github.zzuegg.brainiac.autograd.Recompute.apply(in -> block(layer, in, positions, null, m, false), x,
                        blockParameters(l));
            } else {
                Var[] out = block(layer, x, delta, positions, cache, m, decoding, decoding);
                x = out[0];
                delta = out[1];
            }
        }
        if (delta != null && (!x.value().device().equals(headDevice()) || x.dtype() != headType())) {
            x = x.add(delta);
            delta = null;
        }
        x = x.to(headDevice()).to(headType());
        return addNorm(x, delta, norm, decoding)[1];
    }

    /** Block {@code l} on the hidden states {@code x} {@code [batch, steps, hidden]}. */
    private Var block(int l, Var x, int[][] positions, Cache cache, Tensor[] masks, boolean decoding) {
        Var[] out = block(l, x, null, positions, cache, masks, decoding, false);
        return out[0];
    }

    /**
     * Block {@code l} on {@code x + delta}. With {@code defer} the block's last residual add is
     * left to the caller: it returns the stream before it and what it adds, so the add can join
     * the next normalization; otherwise the sum and null.
     */
    private Var[] block(int l, Var x, Var delta, int[][] positions, Cache cache, Tensor[] masks, boolean decoding,
            boolean defer) {
        LlamaConfig.Extras e = config.extras();
        int batch = x.shape().dim(0);
        int steps = x.shape().dim(1);
        int hd = config.headDim();
        int rotary = config.rope().dim();
        float scale = qScaled != null && qScaled[l] ? 1.0f
                : (e.queryScale() > 0 ? e.queryScale() : (float) (1 / Math.sqrt(hd)));
        Block blk = blocks.get(l);
        Device layerDev = deviceOf(l);
        Var[] xh = addNorm(x, delta, blk.attnNorm, decoding);
        x = xh[0];
        Var h = xh[1];
        Fused f = fused == null ? null : fused[l];
        if (blk.latent != null) {
            Var attn = latentAttention(l, blk, h, positions, cache, masks[l], decoding);
            return feedForward(blk, f, x, attn, decoding, defer);
        }
        Var qOut;
        Var kOut;
        Var vOut;
        if (f != null && f.qkv() != null) {
            Var all = f.qkv().apply(h);
            int qs = config.heads() * hd;
            int ks = config.kvHeads() * hd;
            qOut = all.slice(-1, 0, qs);
            kOut = all.slice(-1, qs, qs + ks);
            vOut = all.slice(-1, qs + ks, qs + 2 * ks);
        } else {
            qOut = blk.q.apply(h);
            kOut = blk.k.apply(h);
            vOut = blk.v.apply(h);
        }
        Var q = qOut.reshape(batch, steps, config.heads(), hd);
        Var k = kOut.reshape(batch, steps, config.kvHeads(), hd);
        if (blk.qNorm != null) {
            q = rmsNorm(q, blk.qNorm, decoding);
            k = rmsNorm(k, blk.kNorm, decoding);
        }
        q = q.permute(0, 2, 1, 3);
        k = k.permute(0, 2, 1, 3);
        Var v = vOut.reshape(batch, steps, config.kvHeads(), hd).permute(0, 2, 1, 3);
        Rope r = localRope != null && e.local(l) ? localRope : rope;
        q = rotate(r, q, positions, rotary, hd);
        k = rotate(r, k, positions, rotary, hd);
        boolean rotateKv = cache != null && cache.kvBits == 4 && hd >= 2 && hd <= 256 && Integer.bitCount(hd) == 1;
        if (rotateKv) {
            q = Var.of(hadamard(q.value(), hd, false));
            k = Var.of(hadamard(k.value(), hd, false));
            v = Var.of(hadamard(v.value(), hd, false));
        }
        boolean causal = steps > 1;
        if (cache != null) {
            cache.keys[l].write(2, cache.length, k.value());
            cache.values[l].write(2, cache.length, v.value());
            k = Var.of(cache.keys[l]);
            v = Var.of(cache.values[l]);
            q = Var.of(q.value());   // decoding has no gradients: lets the fused kernel take the mask
        }
        Tensor bias = masks[l];
        Var a;
        if (cache != null && bias == null) {
            int activeKeys = cache.length + steps;
            boolean fusedPrefix = q.value().dtype() == cache.keys[l].dtype()
                    && (cache.quantized ? Tensor.hasAttentionWithBias(q.value(), cache.keys[l], cache.values[l])
                            : Tensor.hasAttention(q.value(), cache.keys[l], cache.values[l], false));
            if (fusedPrefix) {
                Tensor[] res = Tensor.attention(q.value(), cache.keys[l], cache.values[l], scale, causal, activeKeys);
                if (blk.sinks != null) {
                    DType acc = res[0].dtype() == DType.FLOAT64 ? DType.FLOAT64 : DType.FLOAT32;
                    Tensor sink = blk.sinks.value().to(acc).reshape(1, config.heads(), 1);
                    Tensor keep = res[1].to(acc).sub(sink).sigmoid()
                            .reshape(batch, config.heads(), steps, 1).to(res[0].dtype());
                    a = Var.of(res[0].mul(keep));
                } else {
                    a = Var.of(res[0]);
                }
            } else {
                Var ks = Var.of(cache.keys[l].slice(2, 0, activeKeys));
                Var vs = Var.of(cache.values[l].slice(2, 0, activeKeys));
                if (blk.sinks != null) {
                    Tensor cm = causal ? Functional.causalMask(steps, activeKeys, layerDev).to(typeOf(l)) : null;
                    a = Functional.sinkAttention(q, ks, vs, cm, scale, Var.of(blk.sinks.value()));
                } else {
                    a = Functional.attention(q, ks, vs, causal, scale);
                }
            }
        } else {
            if (bias == null && e.attentionSoftcap() > 0 && causal) {
                bias = Functional.causalMask(steps, k.shape().dim(2), layerDev).to(typeOf(l));
            }
            if (bias == null && blk.sinks != null && causal) {
                bias = Functional.causalMask(steps, k.shape().dim(2), layerDev).to(typeOf(l));
            }
            a = blk.sinks != null ? Functional.sinkAttention(q, k, v, bias, scale, Var.of(blk.sinks.value()))
                    : e.attentionSoftcap() > 0 ? Functional.softCappedAttention(q, k, v, bias, scale, e.attentionSoftcap())
                    : bias != null ? Functional.attention(q, k, v, bias, scale, 0, null)
                    : Functional.attention(q, k, v, causal, scale);
        }
        if (rotateKv) {
            a = Var.of(hadamard(a.value(), hd, true));
        }
        a = a.permute(0, 2, 1, 3).reshape(batch, steps, config.heads() * hd);
        Var attn = blk.o.apply(a);
        if (blk.postAttnNorm != null) {
            attn = rmsNorm(attn, blk.postAttnNorm, decoding);
        }
        return feedForward(blk, f, x, attn, decoding, defer);
    }

    /** The rest of a block: the attention's output added, then the feed-forward network or experts. */
    private Var[] feedForward(Block blk, Fused f, Var x, Var attn, boolean decoding, boolean defer) {
        LlamaConfig.Extras e = config.extras();
        Var[] xh = addNorm(x, attn, blk.ffnNorm, decoding);
        x = xh[0];
        Var h = xh[1];
        // both products first: the activation and the product then run as one chain
        if (blk.experts != null) {
            Var ffnOut = experts(blk.experts, h);
            if (blk.postFfnNorm != null) {
                ffnOut = rmsNorm(ffnOut, blk.postFfnNorm, decoding);
            }
            return defer ? new Var[] {x, ffnOut} : new Var[] {x.add(ffnOut), null};
        }
        Var gate;
        Var up;
        if (f != null && f.gateUp() != null) {
            Var both = f.gateUp().apply(h);
            int ffn = config.intermediate();
            gate = both.slice(-1, 0, ffn);
            up = both.slice(-1, ffn, 2 * ffn);
        } else {
            gate = blk.gate.apply(h);
            up = blk.up.apply(h);
        }
        Var gated = gate.activation(e.activation(), 0).mul(up);
        Var ffnOut = blk.down.apply(gated);
        if (blk.postFfnNorm != null) {
            ffnOut = rmsNorm(ffnOut, blk.postFfnNorm, decoding);
        }
        return defer ? new Var[] {x, ffnOut} : new Var[] {x.add(ffnOut), null};
    }

    /**
     * DeepSeek's multi-head latent attention over {@code h} {@code [batch, steps, hidden]},
     * through the output projection. Each step's keys and values come from one latent of
     * {@code kvRank} features plus {@code rope} rotated features shared by every head.
     *
     * <p>Without a state (training, scoring) the latent is expanded to every head's key and
     * value, as transformers computes it. With a state the cache keeps only the latent and the
     * rotary key, and the latent's up projection moves to the queries and the output
     * instead ("absorbed", as DeepSeek serves it): a query's non-rotary part becomes {@code
     * q W_UK} in latent space, attention runs over the cached latents themselves, and its
     * output leaves latent space through {@code W_UV}. The cache then holds {@code kvRank +
     * rope} numbers per step for all heads together, rather than {@code 2 heads headDim}.
     */
    private Var latentAttention(int l, Block blk, Var h, int[][] positions, Cache cache, Tensor mask,
            boolean decoding) {
        LlamaConfig.Mla mla = config.extras().mla();
        Latent lat = blk.latent;
        int batch = h.shape().dim(0);
        int steps = h.shape().dim(1);
        int heads = config.heads();
        int nope = mla.nope();
        int qk = nope + mla.rope();
        int kr = mla.kvRank();
        float scale = config.extras().queryScale() > 0 ? config.extras().queryScale() : (float) (1 / Math.sqrt(qk));
        if (multiPositions != null) {
            throw new IllegalStateException("latent attention with 3D positions");
        }
        Var q = lat.qA == null ? blk.q.apply(h)
                : lat.qB.apply(rmsNorm(lat.qA.apply(h), lat.qANorm, decoding, epsOf(true)));
        q = q.reshape(batch, steps, heads, qk).permute(0, 2, 1, 3);   // [batch, heads, steps, qk]
        Var qNope = q.slice(-1, 0, nope);
        Var qRope = rope.apply(q.slice(-1, nope, qk), positions);
        Var kv = lat.kvA.apply(h);   // [batch, steps, kvRank + rope]
        Var latent = rmsNorm(kv.slice(-1, 0, kr), lat.kvANorm, decoding, epsOf(true)).reshape(batch, 1, steps, kr);
        Var kRope = rope.apply(kv.slice(-1, kr, kr + mla.rope()).reshape(batch, 1, steps, mla.rope()), positions);
        Var a;
        if (cache == null) {
            Var up = lat.kvB.apply(latent.reshape(batch, steps, kr)).reshape(batch, steps, heads, nope + mla.valueDim())
                    .permute(0, 2, 1, 3);
            Var kNope = up.slice(-1, 0, nope);
            Var v = up.slice(-1, nope, nope + mla.valueDim());
            // every head's key: its own non-rotary part, then the rotary part all heads share
            Var k = Var.concat(-1, kNope, kRope.expand(Shape.of(batch, heads, steps, mla.rope())));
            Var qq = Var.concat(-1, qNope, qRope);
            a = mask != null ? Functional.attention(qq, k, v, mask, scale, 0, null)
                    : Functional.attention(qq, k, v, steps > 1, scale);
        } else {
            cache.keys[l].write(2, cache.length, latent.value());
            cache.values[l].write(2, cache.length, kRope.value());
            Tensor[] w = absorbed(l, lat);
            Var qLatent = Var.of(qNope.value()).matmul(Var.of(w[0]));   // [batch, heads, steps, kvRank]
            Var c = Var.of(cache.keys[l]);
            Var out = Functional.latentAttention(qLatent, Var.of(qRope.value()), c, Var.of(cache.values[l]), mask,
                    scale);
            a = out.matmul(Var.of(w[1]));   // [batch, heads, steps, valueDim]
        }
        a = a.permute(0, 2, 1, 3).reshape(batch, steps, heads * mla.valueDim());
        return blk.o.apply(a);
    }

    /** Per block, the latent up projection it was split from and its two halves per head. */
    private final Map<Integer, Tensor[]> absorbed = new java.util.concurrent.ConcurrentHashMap<>();

    /**
     * Block {@code l}'s latent up projection split per head into {@code W_UK} {@code [1,
     * heads, nope, kvRank]} (for the queries) and {@code W_UV} {@code [1, heads, kvRank,
     * valueDim]} (for the output), made again whenever the weight or its adapter changes.
     */
    private Tensor[] absorbed(int l, Latent lat) {
        Linear kvB = lat.kvB;
        Tensor[] have = absorbed.get(l);
        Tensor source = kvB.weight.value();
        Tensor adapter = kvB.loraB == null ? null : kvB.loraB.value();
        if (have != null && have[0] == source && have[1] == adapter) {
            return new Tensor[] {have[2], have[3]};
        }
        LlamaConfig.Mla mla = config.extras().mla();
        int heads = config.heads();
        int nope = mla.nope();
        Tensor w = plain(source);   // [kvRank, heads * (nope + valueDim)]
        if (kvB.loraA != null) {
            w = w.add(kvB.loraA.value().matmul(kvB.loraB.value()).mul(kvB.loraScale).to(w.dtype()));
        }
        Tensor[] split = Functional.absorbLatentUp(w, heads, nope, mla.valueDim());
        Tensor uk = split[0];
        Tensor uv = split[1];
        Tensor.evaluate(List.of(uk, uv));
        if (have != null) {
            have[2].release();
            have[3].release();
        }
        absorbed.put(l, new Tensor[] {source, adapter, uk, uv});
        return new Tensor[] {uk, uv};
    }

    /** The values block {@code l} learns: its weights unless frozen, and its adapters. */
    private List<Var> blockParameters(int l) {
        String prefix = "model.layers." + l + ".";
        List<Var> out = new ArrayList<>();
        for (Map.Entry<String, Var> en : named.entrySet()) {
            if (en.getKey().startsWith(prefix) && en.getValue().requiresGrad() && !frozen) {
                out.add(en.getValue());
            }
        }
        for (Map.Entry<String, Linear> en : linears.entrySet()) {
            if (en.getKey().startsWith(prefix) && en.getValue().loraA != null) {
                out.add(en.getValue().loraA);
                out.add(en.getValue().loraB);
            }
        }
        return out;
    }

    private volatile boolean checkpointing;

    /**
     * Sets activation checkpointing for training ({@link #forward}, {@link #loss}): each block
     * keeps only its input and runs again during the backward pass, so memory for activations
     * grows with the number of blocks instead of with everything inside them, for about a
     * third more compute. The results are the same.
     *
     * @param on whether to checkpoint
     * @return this model
     */
    public Llama checkpointActivations(boolean on) {
        this.checkpointing = on;
        return this;
    }

    /** Cached host copies of MoE routing bias vectors, keyed by their tensor. */
    private final Map<Tensor, float[]> choiceBiases = new java.util.concurrent.ConcurrentHashMap<>();

    /**
     * A mixture of experts over {@code h} {@code [batch, steps, hidden]}: the router's scores
     * pick each token's experts on the host, each expert runs once on its tokens, and a
     * gather sums every token's outputs. The weights stay differentiable.
     */
    private Var experts(Experts m, Var h) {
        LlamaConfig.Moe moe = config.extras().moe();
        LlamaConfig.Routing routing = moe.routing();
        int[] s = h.shape().toArray();
        int n = s[0] * s[1];
        int hidden = config.hidden();
        int count = moe.experts();
        int k = moe.perToken();
        Device dev = h.value().device();
        Var flat = h.reshape(n, hidden);
        // experts kept elsewhere (on the CPU, see loadExpertsOnCpu) run there, in float32, on
        // a copy of the tokens; the shared expert stays here and is queued first
        Device home = m.gate()[0].weight().value().device();
        boolean split = !home.equals(dev);
        if (split && (!Var.gradEnabled() || !flat.requiresGrad())) {
            return expertsAtHome(m, flat, home).reshape(s[0], s[1], hidden);
        }
        Var logits = m.router().apply(flat).to(DType.FLOAT32);
        Var probs = routing.sigmoid() ? logits.sigmoid() : Activation.SOFTMAX.forward(logits);   // [n, experts]
        Var shared = null;
        if (split && m.sharedGate() != null) {
            shared = sharedExpert(m, flat);
        }
        float[] bias = m.choiceBias() == null ? null
                : choiceBiases.computeIfAbsent(m.choiceBias().value(), Tensor::toArray);
        int[] chosen = Functional.chooseExperts(probs.value().toArray(), bias, n, count, k, groups(routing));
        int[] picked = new int[n * k];
        for (int i = 0; i < picked.length; i++) {
            picked[i] = i / k * count + chosen[i];
        }
        Var weights = probs.reshape(n * count).gather(0, indices(picked, dev));   // [n * k]
        if (moe.normalize()) {
            Var w2 = weights.reshape(n, k);
            // DeepSeek adds 1e-20 against a zero sum of sigmoids; a softmax's never is
            weights = w2.div(routing.sigmoid() ? w2.sum(1, true).add(1e-20f) : w2.sum(1, true)).reshape(n * k);
        }
        if (routing.scale() != 1) {
            weights = weights.mul(routing.scale());
        }
        Var src = flat;
        if (split) {
            prefetch(m, chosen);
            src = flat.to(home).to(DType.FLOAT32);
            weights = weights.to(home);
        }
        List<java.util.function.Function<Var, Var>> nets = new ArrayList<>();
        for (int e = 0; e < count; e++) {
            int at = e;
            nets.add(xe -> m.down()[at].apply(gated(m.gate()[at].apply(xe), m.up()[at].apply(xe))));
        }
        Var out = Functional.routedExperts(src, chosen, weights, k, nets);
        if (split) {
            out = out.to(dev).to(h.dtype());
        }
        if (m.sharedGate() != null) {
            out = out.add(shared != null ? shared : sharedExpert(m, flat));
        }
        return out.reshape(s[0], s[1], hidden);
    }

    /**
     * An expert's gated activation: the family's activation of the gate times the up
     * projection, or gpt-oss's clamped SwiGLU (see {@link LlamaConfig.Moe#swigluLimit}).
     */
    private Var gated(Var gate, Var up) {
        float limit = config.extras().moe().swigluLimit();
        if (limit > 0) {
            Var g = gate.minimum(limit);
            return up.clamp(-limit, limit).add(1f).mul(g.mul(g.mul(1.702f).sigmoid()));
        }
        return gate.activation(config.extras().activation(), 0).mul(up);
    }

    /**
     * The experts of a block kept on another device ({@code home}, the CPU), for inference:
     * the tokens cross once, the router runs there too on a copy of its weights, the chosen
     * experts run at once ({@link Functional#routedExpertsAtOnce}) and their sum crosses
     * back. One wait for the GPU per block, where routing there and copying the tokens took
     * two. The shared expert stays on the model's device, queued first.
     */
    private static final boolean MOE_PROFILE = Boolean.getBoolean("brainiac.llm.moeProfile");
    private static final long[] MOE_NS = new long[16];
    static {
        if (MOE_PROFILE) {
            Runtime.getRuntime().addShutdownHook(new Thread(() -> {
                System.err.printf(java.util.Locale.ROOT,
                        "MOE_PROFILE (ms):%n"
                        + "  prefill (n>1): calls=%d toHome=%.1f router=%.1f gpuCache=%.1f readAhead=%.1f prefetch=%.1f cpuExperts=%.1f toDev=%.1f%n"
                        + "  decode  (n=1): calls=%d toHome=%.1f router=%.1f gpuCache=%.1f readAhead=%.1f prefetch=%.1f cpuExperts=%.1f toDev=%.1f%n",
                        MOE_NS[0], MOE_NS[1] / 1e6, MOE_NS[2] / 1e6, MOE_NS[3] / 1e6, MOE_NS[4] / 1e6,
                        MOE_NS[5] / 1e6, MOE_NS[6] / 1e6, MOE_NS[7] / 1e6,
                        MOE_NS[8], MOE_NS[9] / 1e6, MOE_NS[10] / 1e6, MOE_NS[11] / 1e6, MOE_NS[12] / 1e6,
                        MOE_NS[13] / 1e6, MOE_NS[14] / 1e6, MOE_NS[15] / 1e6);
            }));
        }
    }

    private Var expertsAtHome(Experts m, Var flat, Device home) {
        LlamaConfig.Moe moe = config.extras().moe();
        LlamaConfig.Routing routing = moe.routing();
        int n = flat.shape().dim(0);
        int pOff = n == 1 ? 8 : 0;
        long t0 = MOE_PROFILE ? System.nanoTime() : 0;
        if (MOE_PROFILE) MOE_NS[pOff]++;
        int count = moe.experts();
        int k = moe.perToken();
        Device dev = flat.value().device();
        Var shared = m.sharedGate() == null ? null : sharedExpert(m, flat);
        boolean gpuRoute = home.equals(Device.cpu()) && m.router().weight.value().device().equals(dev);
        Experts next = READ_AHEAD && n <= 4 ? nextExperts(m) : null;
        boolean gpuNextRoute = gpuRoute && next != null && next.gate()[0].mapped != null
                && next.router().weight.value().device().equals(dev);
        Tensor x;
        float[] p;
        float[] nextP = null;
        long t1;
        if (gpuRoute) {
            int hidden = flat.shape().dim(1);
            Tensor xF32 = flat.value().dtype() == DType.FLOAT32 ? flat.value() : flat.value().to(DType.FLOAT32);
            Tensor rLogits = apply(m.router(), flat.value()).to(DType.FLOAT32);
            Tensor packed;
            if (gpuNextRoute) {
                Tensor nLogits = apply(next.router(), flat.value()).to(DType.FLOAT32);
                packed = Tensor.concat(-1, xF32, rLogits, nLogits);
            } else {
                packed = Tensor.concat(-1, xF32, rLogits);
            }
            float[] all = packed.to(home).toArray();
            t1 = MOE_PROFILE ? System.nanoTime() : 0;
            if (MOE_PROFILE) MOE_NS[pOff + 1] += t1 - t0;
            int stride = hidden + count + (gpuNextRoute ? count : 0);
            float[] xArr = new float[n * hidden];
            float[] rArr = new float[n * count];
            float[] nArr = gpuNextRoute ? new float[n * count] : null;
            for (int t = 0; t < n; t++) {
                int base = t * stride;
                System.arraycopy(all, base, xArr, t * hidden, hidden);
                System.arraycopy(all, base + hidden, rArr, t * count, count);
                if (nArr != null) {
                    System.arraycopy(all, base + hidden + count, nArr, t * count, count);
                }
            }
            x = Tensor.of(Shape.of(n, hidden), xArr, home);
            p = scores(rArr, n, count, routing.sigmoid());
            if (nArr != null) {
                nextP = scores(nArr, n, count, routing.sigmoid());
            }
        } else {
            x = flat.value().to(home).to(DType.FLOAT32);
            t1 = MOE_PROFILE ? System.nanoTime() : 0;
            if (MOE_PROFILE) MOE_NS[pOff + 1] += t1 - t0;
            Router r = routers.computeIfAbsent(m, e -> new Router(e.router(), home, e.choiceBias()));
            p = scores(apply(r.linear, x).to(DType.FLOAT32).toArray(), n, count, routing.sigmoid());
        }
        float[] choiceBias = m.choiceBias() == null ? null
                : choiceBiases.computeIfAbsent(m.choiceBias().value(), Tensor::toArray);
        int[] chosen = Functional.chooseExperts(p, choiceBias, n, count, k, groups(routing));
        float[] w = new float[n * k];
        for (int t = 0; t < n; t++) {
            double total = 0;
            for (int j = 0; j < k; j++) {
                w[t * k + j] = p[t * count + chosen[t * k + j]];
                total += w[t * k + j];
            }
            for (int j = 0; j < k; j++) {
                if (moe.normalize()) {
                    // DeepSeek adds 1e-20 against a zero sum of sigmoids; a softmax's never is
                    w[t * k + j] = (float) (w[t * k + j] / (routing.sigmoid() ? total + 1e-20 : total));
                }
                w[t * k + j] *= routing.scale();
            }
        }
        long t2 = MOE_PROFILE ? System.nanoTime() : 0;
        if (MOE_PROFILE) MOE_NS[pOff + 2] += t2 - t1;
        // experts with a copy here run here, queued and flushed BEFORE readAhead/prefetch/CPU work
        int[] rest = chosen;
        Tensor near = null;
        boolean anyCold = true;
        HotCache<ExpertKey, Linear[]> cache = dev.equals(cacheDevice) ? expertCache : null;
        if (cache != null) {
            Tensor xd = flat.value();
            if (n == 1) {
                rest = chosen.clone();
                anyCold = false;
                for (int j = 0; j < k; j++) {
                    Linear[] copy = cache.use(new ExpertKey(m, chosen[j]), 1);
                    if (copy == null) {
                        anyCold = true;
                        continue;
                    }
                    rest[j] = -1;
                    Tensor ye = apply(copy[2], gated(apply(copy[0], xd), apply(copy[1], xd))).mul(w[j]);
                    near = near == null ? ye : near.add(ye);
                }
            } else {
                rest = chosen.clone();
                Map<Integer, List<Integer>> slots = new java.util.TreeMap<>();
                for (int i = 0; i < chosen.length; i++) {
                    slots.computeIfAbsent(chosen[i], e -> new ArrayList<>()).add(i);
                }
                for (Map.Entry<Integer, List<Integer>> e : slots.entrySet()) {
                    Linear[] copy = cache.use(new ExpertKey(m, e.getKey()), e.getValue().size());
                    if (copy == null) {
                        continue;
                    }
                    int[] rows = new int[e.getValue().size()];
                    float[] ws = new float[rows.length];
                    for (int j = 0; j < rows.length; j++) {
                        int slot = e.getValue().get(j);
                        rows[j] = slot / k;
                        ws[j] = w[slot];
                        rest[slot] = -1;
                    }
                    Tensor xe = xd.gather(0, indices(rows, dev));
                    Tensor ye = apply(copy[2], gated(apply(copy[0], xe), apply(copy[1], xe)));
                    ye = ye.mul(Tensor.of(Shape.of(rows.length, 1), ws, dev).to(ye.dtype()));
                    ye = ye.scatterAdd(0, indices(rows, dev), n);
                    near = near == null ? ye : near.add(ye);
                }
                anyCold = java.util.Arrays.stream(rest).anyMatch(e -> e >= 0);
            }
        }
        if (near != null) {
            // submit GPU-cached expert work before readAhead/prefetch/CPU work so GPU and CPU/IO overlap
            Tensor.evaluate(List.of(near));
            dev.flush();
        }
        long t3 = MOE_PROFILE ? System.nanoTime() : 0;
        if (MOE_PROFILE) MOE_NS[pOff + 3] += t3 - t2;
        readAhead(m, x, nextP, chosen, home);
        long t4 = MOE_PROFILE ? System.nanoTime() : 0;
        if (MOE_PROFILE) MOE_NS[pOff + 4] += t4 - t3;
        Var out = null;
        if (anyCold) {
            prefetch(m, rest);
            long t5 = MOE_PROFILE ? System.nanoTime() : 0;
            if (MOE_PROFILE) MOE_NS[pOff + 5] += t5 - t4;
            boolean fuseCpu = home.equals(Device.cpu())
                    && (moe.swigluLimit() > 0 || config.extras().activation() == ActivationOp.SILU);
            Tensor y;
            if (n == 1 && fuseCpu) {
                float[] sum = null;
                int outDim = 0;
                for (int s = 0; s < k; s++) {
                    int e = rest[s];
                    if (e < 0) {
                        continue;
                    }
                    Tensor h = gatedLinearCpu(x, m.gate()[e], m.up()[e]);
                    Linear down = m.down()[e];
                    float[] vals = h.matmul(down.weight.value()).toArray();
                    float[] db = down.bias == null ? null
                            : cpuBiases.computeIfAbsent(down.bias.value(), Tensor::toArray);
                    float ws = w[s];
                    if (sum == null) {
                        outDim = vals.length;
                        sum = new float[outDim];
                    }
                    if (db != null) {
                        for (int c = 0; c < outDim; c++) {
                            sum[c] = Math.fma(ws, vals[c] + db[c], sum[c]);
                        }
                    } else {
                        for (int c = 0; c < outDim; c++) {
                            sum[c] = Math.fma(ws, vals[c], sum[c]);
                        }
                    }
                }
                y = Tensor.of(Shape.of(1, outDim), sum, home);
            } else {
                y = Functional.routedExpertsAtOnce(x, rest, w, k, e -> xe -> fuseCpu
                        ? downLinearCpu(gatedLinearCpu(xe, m.gate()[e], m.up()[e]), m.down()[e])
                        : apply(m.down()[e], gated(apply(m.gate()[e], xe), apply(m.up()[e], xe))));
            }
            long t6 = MOE_PROFILE ? System.nanoTime() : 0;
            if (MOE_PROFILE) MOE_NS[pOff + 6] += t6 - t5;
            out = Var.of(y.to(dev).to(flat.value().dtype()));
            long t7 = MOE_PROFILE ? System.nanoTime() : 0;
            if (MOE_PROFILE) MOE_NS[pOff + 7] += t7 - t6;
        }
        if (near != null) {
            Var v = Var.of(near.to(flat.value().dtype()));
            out = out == null ? v : out.add(v);
        }
        return shared == null ? out : out.add(shared);
    }

    /** An expert of a block, by the block's identity. */
    private record ExpertKey(Experts block, int expert) {
        @Override
        public boolean equals(Object o) {
            return o instanceof ExpertKey other && other.block == block && other.expert == expert;
        }

        @Override
        public int hashCode() {
            return System.identityHashCode(block) * 31 + expert;
        }
    }

    /** The most used experts of blocks whose experts are elsewhere, copied to {@link #cacheDevice}; or null. */
    private HotCache<ExpertKey, Linear[]> expertCache;
    private Device cacheDevice;

    /**
     * Keeps copies of the most used experts on {@code target} (the GPU) where the experts of
     * blocks on {@code target} are kept elsewhere ({@link #loadExpertsOnCpu}): up to {@code bytes}
     * of them. The cache starts with the experts of the first blocks, copied before this
     * returns, and follows what the model uses from a warm-up of about 32 tokens on, swapping
     * an eighth of it at most every 128 tokens; those copies are made on other threads, and
     * decoding goes on without each until it is ready. A
     * token's experts with a copy run on {@code target}, at the same time as the rest on the
     * CPU. Where the routing favours some experts, which it does for most text, more of every
     * token's expert work moves to the GPU than with whole blocks of experts there
     * ({@code gpuExpertLayers}) for the same memory.
     *
     * @param target the device to copy to, the model's device for the blocks that use it
     * @param bytes the memory the copies may take there, 0 to stop caching
     * @return this model
     */
    public Llama cacheExperts(Device target, long bytes) {
        int routed = 0;
        for (Block b : blocks) {
            routed += b.experts == null ? 0 : 1;
        }
        int k = config.extras().moe().present() ? config.extras().moe().perToken() : 1;
        long perToken = (long) Math.max(1, routed) * k;
        cacheExperts(target, bytes, 32 * perToken, 128 * perToken, Math.max(1, bytes / 8), COPIER);
        // a start: the experts of the first blocks, as many as fit, copied now while nothing
        // else runs; filling it while decoding took seconds of the first tokens (measured)
        List<ExpertKey> first = new ArrayList<>();
        for (Block b : blocks) {
            if (b.experts != null && !b.experts.gate()[0].weight.value().device().equals(target)) {
                for (int e = 0; e < b.experts.gate().length; e++) {
                    first.add(new ExpertKey(b.experts, e));
                }
            }
        }
        if (expertCache != null) {
            expertCache.preload(first);
        }
        return this;
    }

    /**
     * As {@link #cacheExperts(Device, long)}, with the cache's timing (in expert uses), the
     * bytes a refresh may load, and where copies are made.
     */
    Llama cacheExperts(Device target, long bytes, long warmup, long every, long maxSwapBytes,
            java.util.concurrent.Executor copier) {
        Objects.requireNonNull(target, "target");
        if (bytes < 0) {
            throw new IllegalArgumentException("bytes is " + bytes);
        }
        if (expertCache != null) {
            expertCache.clear();
        }
        if (bytes == 0) {
            expertCache = null;
            cacheDevice = null;
            return this;
        }
        DType as = target.equals(device) ? dtype : DType.FLOAT32;
        expertCache = new HotCache<>(bytes, key -> expertBytes(key.block(), key.expert()),
                key -> copyExpert(key.block(), key.expert(), target, as),
                Llama::releaseExpert, warmup, every, maxSwapBytes, copier);
        cacheDevice = target;
        return this;
    }

    /**
     * Makes expert copies for the cache, off the decoding thread: repacking a file's blocks
     * for a GPU takes about a second per gigabyte on one thread, and a first fill of several
     * gigabytes held up decoding for seconds. A few threads, leaving most cores to the experts
     * on the CPU.
     */
    private static final java.util.concurrent.ExecutorService COPIER = java.util.concurrent.Executors.newFixedThreadPool(
            Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors() / 8)), r -> {
                Thread t = new Thread(r, "brainiac-expert-copier");
                t.setDaemon(true);
                return t;
            });

    /** The expert cache, or null; for tests. */
    HotCache<?, ?> expertCache() {
        return expertCache;
    }

    /** The expert cache's state, for logs: what it holds and how often it was used. */
    public String expertCacheStats() {
        return expertCache == null ? "no expert cache" : expertCache.toString();
    }

    private static long expertBytes(Experts m, int e) {
        long b = 0;
        for (Linear l : new Linear[] {m.gate()[e], m.up()[e], m.down()[e]}) {
            b += l.weight.value().bytes() + (l.bias == null ? 0 : l.bias.value().bytes());
        }
        return b;
    }

    /** Expert {@code e}'s gate, up and down copied to {@code target}: packed weights stay packed. */
    private static Linear[] copyExpert(Experts m, int e, Device target, DType dtype) {
        Linear[] out = new Linear[3];
        Linear[] from = {m.gate()[e], m.up()[e], m.down()[e]};
        for (int i = 0; i < 3; i++) {
            // from the file where it was read in place: a GPU then gets the file's levels, as
            // loading the experts there does, where moving the blocks would requantize them
            Tensor w = from[i].reload != null ? from[i].reload.apply(target, dtype) : from[i].weight.value().to(target);
            if (!w.isPacked()) {
                w = w.to(dtype);
            }
            Var bias = from[i].bias == null ? null : Var.of(from[i].bias.value().to(target).to(dtype));
            out[i] = new Linear(Var.of(w), bias);
            if (w.isPacked()) {
                // uploaded here, before the next is read: queued for a background upload, the
                // copies waiting in host memory took more heap than there was (measured)
                Tensor.prefetchNow(List.of(w));
            }
        }
        return out;
    }

    private static void releaseExpert(Linear[] copy) {
        for (Linear l : copy) {
            l.weight.value().release();
            if (l.bias != null) {
                l.bias.value().release();
            }
        }
    }

    /** A block's router as {@link #expertsAtHome} uses it: a copy on the experts' device, and the choice bias read once. */
    private record Router(Linear linear, float[] choiceBias) {
        Router(Linear router, Device home, Var choiceBias) {
            this(new Linear(Var.of(onHome(router.weight.value(), home)),
                    router.bias == null ? null : Var.of(router.bias.value().to(home).to(DType.FLOAT32))),
                    choiceBias == null ? null : choiceBias.value().toArray());
        }
    }

    /** A weight copied to {@code home}: packed weights stay packed, others become float32. */
    private static Tensor onHome(Tensor w, Device home) {
        return w.isPacked() ? w.to(home) : w.to(home).to(DType.FLOAT32);
    }

    /** Copies of the routers of blocks whose experts are elsewhere, made on first use. */
    private final Map<Experts, Router> routers = new java.util.concurrent.ConcurrentHashMap<>();

    /** Cached host copies of CPU expert bias vectors, keyed by their tensor. */
    private final Map<Tensor, float[]> cpuBiases = new java.util.concurrent.ConcurrentHashMap<>();

    /** Cached float32 CPU bias tensors for fused packed gated matmul. */
    private final Map<Tensor, Tensor> cpuBiasTensors = new java.util.concurrent.ConcurrentHashMap<>();

    /** Fuses gate/up projections, bias addition, and SwiGLU/clipped-SwiGLU into one parallel CPU pass. */
    private Tensor gatedLinearCpu(Tensor xe, Linear gate, Linear up) {
        float limit = config.extras().moe().swigluLimit();
        Tensor gw = gate.weight.value();
        Tensor uw = up.weight.value();
        if (xe.hasMatmulPackedGated() && gw.isPacked() && uw.isPacked()) {
            Tensor gb = gate.bias == null ? null : cpuBiasTensors.computeIfAbsent(gate.bias.value(),
                    t -> t.dtype() == DType.FLOAT32 ? t : t.to(DType.FLOAT32));
            Tensor ub = up.bias == null ? null : cpuBiasTensors.computeIfAbsent(up.bias.value(),
                    t -> t.dtype() == DType.FLOAT32 ? t : t.to(DType.FLOAT32));
            return xe.matmulPackedGated(gw, gb, uw, ub, limit);
        }
        Tensor gt = xe.matmul(gw);
        Tensor ut = xe.matmul(uw);
        float[] g = gt.toArray();
        float[] u = ut.toArray();
        float[] gb = gate.bias == null ? null : cpuBiases.computeIfAbsent(gate.bias.value(), Tensor::toArray);
        float[] ub = up.bias == null ? null : cpuBiases.computeIfAbsent(up.bias.value(), Tensor::toArray);
        int cols = gt.shape().dim(1);
        int rows = gt.shape().dim(0);
        float[] out = new float[g.length];
        if (limit > 0) {
            for (int r = 0; r < rows; r++) {
                int base = r * cols;
                for (int i = 0; i < cols; i++) {
                    float gv = g[base + i] + (gb == null ? 0f : gb[i]);
                    if (gv > limit) {
                        gv = limit;
                    }
                    float uv = u[base + i] + (ub == null ? 0f : ub[i]);
                    if (uv < -limit) {
                        uv = -limit;
                    } else if (uv > limit) {
                        uv = limit;
                    }
                    out[base + i] = (uv + 1f) * (gv / (1f + (float) Math.exp(-1.702f * gv)));
                }
            }
        } else {
            for (int r = 0; r < rows; r++) {
                int base = r * cols;
                for (int i = 0; i < cols; i++) {
                    float gv = g[base + i] + (gb == null ? 0f : gb[i]);
                    float uv = u[base + i] + (ub == null ? 0f : ub[i]);
                    out[base + i] = (gv / (1f + (float) Math.exp(-gv))) * uv;
                }
            }
        }
        return Tensor.of(gt.shape(), out, Device.cpu());
    }

    /** Down projection on CPU with bias fused directly into a single pass without a separate Tensor.add dispatch. */
    private Tensor downLinearCpu(Tensor xe, Linear down) {
        Tensor y = xe.matmul(down.weight.value());
        if (down.bias == null) {
            return y;
        }
        float[] vals = y.toArray();
        float[] db = cpuBiases.computeIfAbsent(down.bias.value(), Tensor::toArray);
        int cols = db.length;
        int rows = vals.length / cols;
        for (int r = 0; r < rows; r++) {
            int base = r * cols;
            for (int c = 0; c < cols; c++) {
                vals[base + c] += db[c];
            }
        }
        return Tensor.of(y.shape(), vals, Device.cpu());
    }

    /** As {@link #gated(Var, Var)}, on plain tensors. */
    private Tensor gated(Tensor gate, Tensor up) {
        float limit = config.extras().moe().swigluLimit();
        if (gate.device().equals(Device.cpu())) {
            float[] g = gate.to(DType.FLOAT32).toArray();
            float[] u = up.to(DType.FLOAT32).toArray();
            float[] out = new float[g.length];
            if (limit > 0) {
                for (int i = 0; i < g.length; i++) {
                    float gv = Math.min(g[i], limit);
                    float uv = Math.max(-limit, Math.min(limit, u[i])) + 1f;
                    out[i] = uv * (gv / (1f + (float) Math.exp(-1.702f * gv)));
                }
                return Tensor.of(gate.shape(), out, Device.cpu());
            }
            if (config.extras().activation() == ActivationOp.SILU) {
                for (int i = 0; i < g.length; i++) {
                    float gv = g[i];
                    out[i] = (gv / (1f + (float) Math.exp(-gv))) * u[i];
                }
                return Tensor.of(gate.shape(), out, Device.cpu());
            }
        }
        if (limit > 0) {
            Tensor g = gate.minimum(limit);
            return up.clamp(-limit, limit).add(1f).mul(g.mul(g.mul(1.702f).sigmoid()));
        }
        return gate.activation(config.extras().activation(), 0).mul(up);
    }

    /** A projection without adapters, on plain tensors. */
    private static Tensor apply(Linear l, Tensor x) {
        Tensor y = x.matmul(l.weight.value());
        return l.bias == null ? y : y.add(l.bias.value());
    }

    /** The shared expert's output for {@code flat}, scaled by its sigmoid gate. */
    private Var sharedExpert(Experts m, Var flat) {
        Var shared = m.sharedDown().apply(m.sharedGate().apply(flat).activation(config.extras().activation(), 0)
                .mul(m.sharedUp().apply(flat)));
        return m.sharedScale() == null ? shared
                : shared.mul(m.sharedScale().apply(flat).activation(ActivationOp.SIGMOID, 0));
    }

    /**
     * Guesses the next block's experts from this block's tokens, and starts reading those that
     * are mapped and not in memory, so the disk reads them while this block computes. The
     * tokens change little from one block to the next: their scores under the next router
     * pick most of what it will pick (counted in {@link #readAheadStats}). Measured on
     * gpt-oss-120b from a file larger than memory: half of a token's time went to waiting
     * for experts read when chosen. Only while decoding a few tokens at once, where a step
     * waits on a few experts; {@code -Dbrainiac.expertReadAhead=false} turns it off.
     */
    private void readAhead(Experts m, Tensor x, float[] nextP, int[] chosen, Device home) {
        int[] guess = guessed.remove(m);
        if (guess != null) {
            boolean[] was = new boolean[m.gate().length];
            for (int e : guess) {
                was[e] = true;
            }
            int right = 0;
            for (int e : chosen) {
                right += was[e] ? 1 : 0;
            }
            guessedRight.addAndGet(right);
            guessesChecked.addAndGet(chosen.length);
        }
        int n = x.shape().dim(0);
        Experts next = nextExperts(m);
        if (!READ_AHEAD || n > 4 || next == null || next.gate()[0].mapped == null) {
            return;
        }
        LlamaConfig.Moe moe = config.extras().moe();
        LlamaConfig.Routing routing = moe.routing();
        int count = moe.experts();
        float[] p;
        float[] nextBias;
        if (nextP != null) {
            p = nextP;
            nextBias = next.choiceBias() == null ? null
                    : choiceBiases.computeIfAbsent(next.choiceBias().value(), Tensor::toArray);
        } else {
            Router r = routers.computeIfAbsent(next, e -> new Router(e.router(), home, e.choiceBias()));
            p = scores(apply(r.linear, x).to(DType.FLOAT32).toArray(), n, count, routing.sigmoid());
            nextBias = r.choiceBias;
        }
        int[] g = Functional.chooseExperts(p, nextBias, n, count, moe.perToken(), groups(routing));
        guessed.put(next, g);
        List<GgmlBlocks> used = new ArrayList<>();
        boolean[] seen = new boolean[count];
        HotCache<ExpertKey, Linear[]> cache = expertCache;
        for (int e : g) {
            if (!seen[e] && (cache == null || !cache.holds(new ExpertKey(next, e)))) {   // a copy runs instead
                seen[e] = true;
                for (Linear l : new Linear[] {next.gate()[e], next.up()[e], next.down()[e]}) {
                    if (l.mapped != null) {
                        used.add(l.mapped);
                    }
                }
            }
        }
        readAheadBytes.addAndGet(GgmlBlocks.readAhead(used));
    }

    /** The experts of the next block with experts after {@code m}, or null after the last. */
    private Experts nextExperts(Experts m) {
        return following.computeIfAbsent(m, e -> {
            boolean after = false;
            for (Block b : blocks) {
                if (after && b.experts != null) {
                    return java.util.Optional.of(b.experts);
                }
                after |= b.experts == e;
            }
            return java.util.Optional.empty();
        }).orElse(null);
    }

    /** A router's logits {@code [n, count]} made scores in place: sigmoids, or each token's softmax. */
    private static float[] scores(float[] p, int n, int count, boolean sigmoid) {
        for (int t = 0; t < n; t++) {
            if (sigmoid) {
                for (int e = 0; e < count; e++) {
                    p[t * count + e] = (float) (1 / (1 + Math.exp(-p[t * count + e])));
                }
            } else {
                float max = Float.NEGATIVE_INFINITY;
                for (int e = 0; e < count; e++) {
                    max = Math.max(max, p[t * count + e]);
                }
                double total = 0;
                for (int e = 0; e < count; e++) {
                    p[t * count + e] = (float) Math.exp(p[t * count + e] - max);
                    total += p[t * count + e];
                }
                for (int e = 0; e < count; e++) {
                    p[t * count + e] = (float) (p[t * count + e] / total);
                }
            }
        }
        return p;
    }

    /** Whether {@link #readAhead} runs: {@code -Dbrainiac.expertReadAhead=false} turns it off. */
    private static final boolean READ_AHEAD = !"false".equals(System.getProperty("brainiac.expertReadAhead"));
    private final Map<Experts, java.util.Optional<Experts>> following = new java.util.concurrent.ConcurrentHashMap<>();
    private final Map<Experts, int[]> guessed = new java.util.concurrent.ConcurrentHashMap<>();
    private final java.util.concurrent.atomic.AtomicLong guessedRight = new java.util.concurrent.atomic.AtomicLong();
    private final java.util.concurrent.atomic.AtomicLong guessesChecked = new java.util.concurrent.atomic.AtomicLong();
    private final java.util.concurrent.atomic.AtomicLong readAheadBytes = new java.util.concurrent.atomic.AtomicLong();

    /**
     * How the experts' read-ahead did, for logs: the share of chosen experts it had guessed,
     * and what it asked the disk for.
     *
     * @return a line of text
     */
    public String readAheadStats() {
        long checked = guessesChecked.get();
        return String.format(java.util.Locale.ROOT, "read-ahead: guessed %.2f of %d chosen experts, asked for %.1f GB",
                checked == 0 ? 0 : (double) guessedRight.get() / checked, checked, readAheadBytes.get() / 1e9);
    }

    /** The chosen experts that {@link #readAhead} had a guess for; for tests. */
    long readAheadChecked() {
        return guessesChecked.get();
    }

    /** Reads the chosen experts' weights from disk at once where they are mapped and not all in memory. */
    private static void prefetch(Experts m, int[] chosen) {
        List<GgmlBlocks> used = new ArrayList<>();
        boolean[] seen = new boolean[m.gate().length];
        for (int e : chosen) {
            if (e >= 0 && !seen[e]) {
                seen[e] = true;
                for (Linear l : new Linear[] {m.gate()[e], m.up()[e], m.down()[e]}) {
                    if (l.mapped != null) {
                        used.add(l.mapped);
                    }
                }
            }
        }
        GgmlBlocks.loadAll(used);
    }

    /** The routing's expert groups as the core routing takes them. */
    static Functional.ExpertGroups groups(LlamaConfig.Routing routing) {
        return routing.groups() > 1 && routing.topGroups() < routing.groups()
                ? new Functional.ExpertGroups(routing.groups(), routing.topGroups(), routing.sigmoid())
                : Functional.ExpertGroups.NONE;
    }

    /** Rotates the first {@code rotary} features of each head; the rest pass (partial rotary, Phi). */
    private Var rotate(Rope r, Var x, int[][] positions, int rotary, int hd) {
        if (multiPositions != null) {
            if (rotary != hd) {
                throw new IllegalStateException("3D positions with partial rotation");
            }
            return r.apply(x, multiPositions, ropeSections);
        }
        if (rotary == hd) {
            return r.apply(x, positions);
        }
        return Var.concat(3, r.apply(x.slice(-1, 0, rotary), positions), x.slice(-1, rotary, hd));
    }

    /** The window layer {@code l} sees, or 0 for all of the past. */
    private int windowOf(int layer) {
        int set = slidingWindow;
        if (set > 0) {
            return set;
        }
        return config.extras().local(layer) ? config.extras().slidingWindow() : 0;
    }

    /**
     * Causal, within a window when {@code window > 0}, with each run seeing all of itself:
     * {@code [batch, 1, steps, steps]}.
     */
    private static Tensor runMask(int[][] runs, int window, Device device, DType dtype) {
        int batch = runs.length;
        int steps = runs[0].length;
        float[] m = new float[batch * steps * steps];
        for (int b = 0; b < batch; b++) {
            for (int t = 0; t < steps; t++) {
                for (int k = 0; k < steps; k++) {
                    boolean together = runs[b][t] >= 0 && runs[b][k] == runs[b][t];
                    if (k > t && !together || window > 0 && k <= t - window) {
                        m[(b * steps + t) * steps + k] = -1e9f;
                    }
                }
            }
        }
        return Tensor.of(Shape.of(batch, 1, steps, steps), m, device).to(dtype);
    }

    /** A causal mask over {@code steps} steps where each sees only the last {@code window}. */
    private Tensor mask(int steps, int window, Device device, DType dtype) {
        float[] m = new float[steps * steps];
        for (int t = 0; t < steps; t++) {
            for (int k = 0; k < steps; k++) {
                if (k > t || k <= t - window) {
                    m[t * steps + k] = -1e9f;
                }
            }
        }
        return Tensor.of(Shape.of(1, 1, steps, steps), m, device).to(dtype);
    }

    private Tensor headSource;
    private Tensor head;

    /** The embeddings transposed, made again whenever they change. */
    private synchronized Tensor tiedHead() {
        if (headSource != embed.value()) {
            if (head != null) {
                head.release();
            }
            headSource = embed.value();
            head = headSource.transpose();
            Tensor.evaluate(List.of(head));
        }
        return head;
    }

    // ---------------------------------------------------------------- adapters

    /** A weight as the computation uses it: a constant once the model is frozen. */
    private Var base(Var v) {
        return frozen ? Var.of(v.value()) : v;
    }

    /**
     * Adds LoRA adapters (Hu et al., 2021) to the projections {@code target} accepts, by
     * Hugging Face module name such as {@code model.layers.3.self_attn.q_proj}: each computes
     * {@code x W + (alpha / rank) x A B}, with {@code A} random and {@code B} zero, so the model
     * starts unchanged. Every other weight becomes a constant: train the returned adapters
     * alone. On {@linkplain #quantizeWeights quantized} weights this is QLoRA.
     *
     * @param rank the adapters' inner size
     * @param alpha their scale numerator
     * @param target which projections get one; see {@link #attentionAndMlp()}
     * @param seed the seed for {@code A}
     * @return the new adapter parameters
     */
    public List<Var> addLora(int rank, float alpha, java.util.function.Predicate<String> target, long seed) {
        if (rank <= 0) {
            throw new IllegalArgumentException("rank must be positive, got " + rank);
        }
        SplittableRandom random = new SplittableRandom(seed);
        List<Var> added = new ArrayList<>();
        frozen = true;
        for (Map.Entry<String, Linear> e : linears.entrySet()) {
            Linear l = e.getValue();
            l.frozen = true;
            if (!target.test(e.getKey()) || l.loraA != null) {
                continue;
            }
            int in = l.weight.shape().dim(0);
            int out = l.weight.shape().dim(1);
            // as PEFT: A uniform in +-1/sqrt(in) (Kaiming with a = sqrt(5)), B zero
            float bound = (float) (1 / Math.sqrt(in));
            l.loraA = Var.param(Tensor.uniform(Shape.of(in, rank), -bound, bound, random).to(device).to(dtype));
            l.loraB = Var.param(Tensor.zeros(Shape.of(rank, out), dtype, device));
            l.loraScale = alpha / rank;
            added.add(l.loraA);
            added.add(l.loraB);
        }
        if (added.isEmpty()) {
            throw new IllegalArgumentException("no projection matches the target");
        }
        return added;
    }

    /** The prefix PEFT puts before a causal language model's module names. */
    private static final String PEFT_PREFIX = "base_model.model.";

    /**
     * Loads a LoRA adapter saved by Hugging Face PEFT ({@code adapter_config.json} and
     * {@code adapter_model.safetensors}), as {@link #addLora} would have made it: the base
     * weights become constants and the returned adapters can be trained further, merged with
     * {@link #mergeLora}, or used as they are.
     *
     * @param dir the adapter's directory
     * @return the adapter parameters
     */
    public List<Var> loadLora(Path dir) {
        Map<String, Object> cfg;
        try {
            cfg = Json.object(Json.read(dir.resolve("adapter_config.json")));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        if (!"LORA".equals(cfg.get("peft_type"))) {
            throw new IllegalArgumentException("not a LoRA adapter: peft_type " + cfg.get("peft_type"));
        }
        for (String unsupported : List.of("rank_pattern", "alpha_pattern")) {
            if (cfg.get(unsupported) instanceof Map<?, ?> m && !m.isEmpty()) {
                throw new IllegalArgumentException(unsupported + " is not supported");
            }
        }
        if (Boolean.TRUE.equals(cfg.get("use_dora"))) {
            throw new IllegalArgumentException("DoRA adapters are not supported");
        }
        int rank = (int) Json.integer(cfg, "r");
        double alpha = Json.number(cfg, "lora_alpha", rank);
        float scale = (float) (Boolean.TRUE.equals(cfg.get("use_rslora")) ? alpha / Math.sqrt(rank) : alpha / rank);
        List<Var> added = new ArrayList<>();
        try (io.github.zzuegg.brainiac.io.SafeTensors st =
                io.github.zzuegg.brainiac.io.SafeTensors.open(dir.resolve("adapter_model.safetensors"))) {
            for (String name : st.names()) {
                if (!name.endsWith(".lora_A.weight")) {
                    continue;
                }
                String module = name.substring(0, name.length() - ".lora_A.weight".length());
                if (module.startsWith(PEFT_PREFIX)) {
                    module = module.substring(PEFT_PREFIX.length());
                }
                Linear l = linears.get(module);
                if (l == null) {
                    throw new IllegalArgumentException("the adapter changes " + module + ", which this model does not have");
                }
                Device d = l.weight.value().device();
                DType t = l.weight.value().isPacked() ? dtype : l.weight.value().dtype();
                l.loraA = Var.param(inOut(st.tensor(name, d, t)));
                l.loraB = Var.param(inOut(st.tensor(name.replace(".lora_A.", ".lora_B."), d, t)));
                l.loraScale = scale;
                added.add(l.loraA);
                added.add(l.loraB);
            }
        }
        if (added.isEmpty()) {
            throw new IllegalArgumentException(dir + " holds no LoRA weights");
        }
        frozen = true;
        for (Linear l : linears.values()) {
            l.frozen = true;
        }
        return added;
    }

    /**
     * Saves the adapters as Hugging Face PEFT does, so PEFT, vLLM and llama.cpp's converter can
     * load them. Every adapter must share one rank and scale, as those made by one
     * {@link #addLora} call do.
     *
     * @param dir the directory, created if needed
     */
    public void saveLora(Path dir) {
        Map<String, Tensor> tensors = new LinkedHashMap<>();
        java.util.Set<String> targets = new java.util.TreeSet<>();
        int rank = -1;
        float scale = Float.NaN;
        for (Map.Entry<String, Linear> e : linears.entrySet()) {
            Linear l = e.getValue();
            if (l.loraA == null) {
                continue;
            }
            int r = l.loraA.shape().dim(1);
            if (rank >= 0 && (r != rank || l.loraScale != scale)) {
                throw new IllegalStateException("adapters of different ranks or scales cannot be saved together");
            }
            rank = r;
            scale = l.loraScale;
            tensors.put(PEFT_PREFIX + e.getKey() + ".lora_A.weight", l.loraA.value().transpose());
            tensors.put(PEFT_PREFIX + e.getKey() + ".lora_B.weight", l.loraB.value().transpose());
            targets.add(e.getKey().substring(e.getKey().lastIndexOf('.') + 1));
        }
        if (tensors.isEmpty()) {
            throw new IllegalStateException("the model has no adapters");
        }
        Map<String, Object> cfg = new LinkedHashMap<>();
        cfg.put("peft_type", "LORA");
        cfg.put("task_type", "CAUSAL_LM");
        cfg.put("r", (long) rank);
        cfg.put("lora_alpha", (double) scale * rank);
        cfg.put("lora_dropout", 0.0);
        cfg.put("bias", "none");
        cfg.put("fan_in_fan_out", false);
        cfg.put("use_rslora", false);
        cfg.put("target_modules", List.copyOf(targets));
        cfg.put("base_model_name_or_path", null);
        try {
            Files.createDirectories(dir);
            Files.writeString(dir.resolve("adapter_config.json"), Json.write(cfg), StandardCharsets.UTF_8);
            io.github.zzuegg.brainiac.io.SafeTensors.write(dir.resolve("adapter_model.safetensors"), tensors,
                    Map.of("format", "pt"));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** @return a target for {@link #addLora}: every attention and MLP projection, not the output layer */
    public static java.util.function.Predicate<String> attentionAndMlp() {
        return name -> name.contains(".self_attn.") || name.contains(".mlp.");
    }

    /** @return the adapters by name ({@code <module>.lora_A}, {@code <module>.lora_B}), in model order */
    public Map<String, Var> loraParameters() {
        Map<String, Var> out = new LinkedHashMap<>();
        for (Map.Entry<String, Linear> e : linears.entrySet()) {
            if (e.getValue().loraA != null) {
                out.put(e.getKey() + ".lora_A", e.getValue().loraA);
                out.put(e.getKey() + ".lora_B", e.getValue().loraB);
            }
        }
        return out;
    }

    /**
     * Adds every adapter into its weight ({@code W + (alpha / rank) A B}) and removes it, so
     * the model runs as fast as without adapters. Quantized weights cannot take them.
     */
    public void mergeLora() {
        for (Map.Entry<String, Linear> e : linears.entrySet()) {
            Linear l = e.getValue();
            if (l.loraA == null) {
                continue;
            }
            if (l.weight.value().isPacked()) {
                throw new IllegalStateException(e.getKey() + " is quantized: adapters cannot be merged into it");
            }
            Tensor delta = l.loraA.value().matmul(l.loraB.value()).mul(l.loraScale);
            l.weight = Var.param(l.weight.value().add(delta.to(l.weight.value().dtype())));
            named.put(e.getKey() + ".weight", l.weight);
            l.loraA = null;
            l.loraB = null;
        }
        headSource = null;
    }

    /**
     * Joins each block's q, k and v projections into one matrix, and its gate and up
     * projections into another, so that each block runs two products where it ran five: the
     * same results, faster on a GPU, where small products cost more in overhead than in
     * arithmetic. The weights then go by the names {@code self_attn.qkv_proj} and
     * {@code mlp.gate_up_proj} (for {@link #addLora} targets and {@link #namedParameters()}), and
     * the model can no longer be saved. Packed projections (GGUF, {@link #quantizeWeights})
     * join when they share bits and group; projections with adapters stay as they are, and a
     * mixture of experts joins only q, k and v.
     *
     * @return this model
     */
    public Llama fuseProjections() {
        if (fused == null) {
            fused = new Fused[blocks.size()];
        }
        for (int i = 0; i < blocks.size(); i++) {
            Block b = blocks.get(i);
            String p = "model.layers." + i + ".";
            Fused f = fused[i] == null ? new Fused(null, null) : fused[i];
            Linear qkv = f.qkv() != null || b.latent != null ? f.qkv()   // latent attention has no k and v
                    : join(p + "self_attn.", List.of("q_proj", "k_proj", "v_proj"), "qkv_proj",
                            List.of(b.q, b.k, b.v));
            Linear gateUp = f.gateUp() != null || b.gate == null ? f.gateUp()   // experts have no single gate
                    : join(p + "mlp.", List.of("gate_proj", "up_proj"), "gate_up_proj", List.of(b.gate, b.up));
            fused[i] = new Fused(qkv, gateUp);
        }
        // weights that waited to be joined and were not (different formats) go to the device now
        List<Tensor> weights = new ArrayList<>();
        for (Linear l : linears.values()) {
            if (l.weight != null && l.weight.value().isPacked()) {
                weights.add(l.weight.value());
            }
        }
        Tensor.evaluate(weights);
        return this;
    }

    /**
     * Folds RMSNorm weights ({@code attnNorm}, {@code ffnNorm}, and untied {@code norm}) and the
     * attention query scale ({@code 1 / sqrt(headDim)} or {@code queryScale}) algebraically into
     * the adjacent dense projection weights for inference. Packed weights, MoE blocks, latent
     * attention norms, LoRA projections, tied output heads, and QK-normed query scales are left
     * untouched. Calling this method is idempotent and works either before or after
     * {@link #fuseProjections()} and before {@link #quantizeWeights(int, int)}.
     *
     * @return this model
     */
    public Llama foldNorms() {
        LlamaConfig.Extras e = config.extras();
        int hd = config.headDim();
        float qScale = e.queryScale() > 0 ? e.queryScale() : (float) (1 / Math.sqrt(hd));
        if (qScaled == null) {
            qScaled = new boolean[blocks.size()];
        }
        String post = e.postNorms() ? "pre_feedforward_layernorm" : "post_attention_layernorm";
        for (int i = 0; i < blocks.size(); i++) {
            Block b = blocks.get(i);
            String p = "model.layers." + i + ".";
            Fused f = fused == null ? null : fused[i];
            Var attnNorm = b.attnNorm;
            Var ffnNorm = b.ffnNorm;

            // 1. Fold attnNorm into dense qkv (or q, k, v)
            if (attnNorm != null && b.latent == null) {
                if (f != null && f.qkv() != null) {
                    if (foldable(f.qkv())) {
                        foldInputScale(f.qkv(), p + "self_attn.qkv_proj", attnNorm.value());
                        attnNorm.value().release();
                        named.remove(p + "input_layernorm.weight");
                        attnNorm = null;
                    }
                } else if (foldable(b.q) && foldable(b.k) && foldable(b.v)) {
                    Tensor g = attnNorm.value();
                    foldInputScale(b.q, p + "self_attn.q_proj", g);
                    foldInputScale(b.k, p + "self_attn.k_proj", g);
                    foldInputScale(b.v, p + "self_attn.v_proj", g);
                    g.release();
                    named.remove(p + "input_layernorm.weight");
                    attnNorm = null;
                }
            }

            // 2. Fold query scale 1/sqrt(hd) into dense q (or q slice of qkv) when qNorm is absent
            if (!qScaled[i] && b.latent == null && b.qNorm == null && qScale != 1.0f) {
                if (f != null && f.qkv() != null) {
                    if (foldable(f.qkv())) {
                        foldOutputScale(f.qkv(), p + "self_attn.qkv_proj", config.heads() * hd, qScale);
                        qScaled[i] = true;
                    }
                } else if (foldable(b.q)) {
                    foldOutputScale(b.q, p + "self_attn.q_proj", config.heads() * hd, qScale);
                    qScaled[i] = true;
                }
            }

            // 3. Fold ffnNorm into dense gateUp (or gate, up)
            if (ffnNorm != null && b.experts == null) {
                if (f != null && f.gateUp() != null) {
                    if (foldable(f.gateUp())) {
                        foldInputScale(f.gateUp(), p + "mlp.gate_up_proj", ffnNorm.value());
                        ffnNorm.value().release();
                        named.remove(p + post + ".weight");
                        ffnNorm = null;
                    }
                } else if (foldable(b.gate) && foldable(b.up)) {
                    Tensor g = ffnNorm.value();
                    foldInputScale(b.gate, p + "mlp.gate_proj", g);
                    foldInputScale(b.up, p + "mlp.up_proj", g);
                    g.release();
                    named.remove(p + post + ".weight");
                    ffnNorm = null;
                }
            }

            if (attnNorm != b.attnNorm || ffnNorm != b.ffnNorm) {
                blocks.set(i, new Block(attnNorm, b.q, b.k, b.v, b.o, ffnNorm, b.gate, b.up, b.down,
                        b.qNorm, b.kNorm, b.postAttnNorm, b.postFfnNorm, b.experts, b.latent, b.sinks));
            }
        }
        // 4. Fold final norm into untied dense lmHead
        if (norm != null && !config.tieEmbeddings() && foldable(lmHead)) {
            foldInputScale(lmHead, "lm_head", norm.value());
            norm.value().release();
            named.remove("model.norm.weight");
            norm = null;
        }
        return this;
    }

    private static boolean foldable(Linear l) {
        return l != null && l.weight != null && !l.weight.value().isPacked() && l.mapped == null && l.loraA == null;
    }

    /** Multiplies each input row {@code r} of {@code l.weight} {@code [in, out]} by {@code scale[r]}. */
    private void foldInputScale(Linear l, String name, Tensor scale) {
        Tensor w = l.weight.value();
        Tensor gDev = scale.to(w.device());
        Tensor g32 = gDev.to(DType.FLOAT32);
        Tensor folded = w.to(DType.FLOAT32).mul(g32.reshape(scale.shape().dim(0), 1)).to(w.dtype());
        Tensor.evaluate(List.of(folded));
        if (g32 != gDev) {
            g32.release();
        }
        if (gDev != scale) {
            gDev.release();
        }
        w.release();
        l.weight = Var.of(folded);
        if (named.containsKey(name + ".weight")) {
            named.put(name + ".weight", l.weight);
        }
    }

    /** Multiplies the first {@code firstCols} output columns of {@code l.weight} (and {@code l.bias}) by {@code factor}. */
    private void foldOutputScale(Linear l, String name, int firstCols, float factor) {
        Tensor w = l.weight.value();
        int outCols = w.shape().dim(1);
        Tensor folded;
        if (firstCols == outCols) {
            folded = w.to(DType.FLOAT32).mul(factor).to(w.dtype());
            Tensor.evaluate(List.of(folded));
        } else {
            float[] mask = new float[outCols];
            java.util.Arrays.fill(mask, 0, firstCols, factor);
            java.util.Arrays.fill(mask, firstCols, outCols, 1.0f);
            Tensor colScale = Tensor.of(Shape.of(1, outCols), mask).to(w.device());
            folded = w.to(DType.FLOAT32).mul(colScale).to(w.dtype());
            Tensor.evaluate(List.of(folded));
            colScale.release();
        }
        w.release();
        l.weight = Var.of(folded);
        if (named.containsKey(name + ".weight")) {
            named.put(name + ".weight", l.weight);
        }
        if (l.bias != null) {
            Tensor b = l.bias.value();
            Tensor foldedBias;
            if (firstCols == outCols) {
                foldedBias = b.to(DType.FLOAT32).mul(factor).to(b.dtype());
                Tensor.evaluate(List.of(foldedBias));
            } else {
                float[] mask = new float[outCols];
                java.util.Arrays.fill(mask, 0, firstCols, factor);
                java.util.Arrays.fill(mask, firstCols, outCols, 1.0f);
                Tensor colScale = Tensor.of(Shape.of(outCols), mask).to(b.device());
                foldedBias = b.to(DType.FLOAT32).mul(colScale).to(b.dtype());
                Tensor.evaluate(List.of(foldedBias));
                colScale.release();
            }
            b.release();
            l.bias = Var.of(foldedBias);
            if (named.containsKey(name + ".bias")) {
                named.put(name + ".bias", l.bias);
            }
        }
    }

    /** One projection from several with the same input, or null if they cannot be joined. */
    private Linear join(String prefix, List<String> names, String joined, List<Linear> parts) {
        boolean biased = parts.getFirst().bias != null;
        boolean packed = parts.getFirst().weight != null && parts.getFirst().weight.value().isPacked();
        for (Linear l : parts) {
            if (l.weight == null || l.weight.value().isPacked() != packed || l.loraA != null
                    || (l.bias != null) != biased) {
                return null;
            }
        }
        Tensor[] w = new Tensor[parts.size()];
        Tensor[] bias = new Tensor[parts.size()];
        for (int i = 0; i < w.length; i++) {
            w[i] = parts.get(i).weight.value();
            bias[i] = biased ? parts.get(i).bias.value() : null;
        }
        // packed weights in different formats (a k-quant mix) are not joined: as floats they
        // would only take memory, and computing them took twice the weights' memory at once
        Tensor joinedWeight = packed ? Tensor.concatPacked(w) : Tensor.concat(1, w);
        if (joinedWeight == null) {
            return null;
        }
        Var weight = Var.param(joinedWeight);
        Var b = biased ? Var.param(Tensor.concat(0, bias)) : null;
        Tensor.evaluate(b == null ? List.of(weight.value()) : List.of(weight.value(), b.value()));
        for (int i = 0; i < w.length; i++) {
            w[i].release();
            if (biased) {
                bias[i].release();
            }
            Linear old = linears.remove(prefix + names.get(i));
            old.weight = null;
            named.remove(prefix + names.get(i) + ".weight");
            named.remove(prefix + names.get(i) + ".bias");
        }
        Linear l = new Linear(weight, b);
        l.frozen = frozen;
        linears.put(prefix + joined, l);
        named.put(prefix + joined + ".weight", weight);
        if (b != null) {
            named.put(prefix + joined + ".bias", b);
        }
        return l;
    }

    /**
     * Quantizes every projection's weight in place to {@code bits} bits with one scale per
     * {@code group} input rows (see {@link Tensor#quantized}), for inference or QLoRA. The
     * model can then no longer be saved as safetensors, and those weights no longer train.
     *
     * @param bits the bits per weight, 2 to 8
     * @param group the input rows per scale; must divide every projection's input size
     * @return this model
     */
    public Llama quantizeWeights(int bits, int group) {
        for (Map.Entry<String, Linear> e : linears.entrySet()) {
            Linear l = e.getValue();
            Tensor w = l.weight.value();
            if (w.isPacked()) {
                continue;
            }
            Tensor q = w.to(DType.FLOAT32).quantized(bits, group);
            w.release();
            l.weight = Var.of(q);
            named.remove(e.getKey() + ".weight");
        }
        return this;
    }

    // ---------------------------------------------------------------- saving

    /**
     * Saves the model as a Hugging Face model directory: {@code config.json} and {@code
     * model.safetensors}, readable by {@link #load} and by transformers. Models with packed
     * GGUF matrices cannot be saved this way.
     *
     * @param dir the directory, created if needed
     */
    public void save(Path dir) {
        if (fused != null && !config.extras().fused()) {
            throw new IllegalStateException("a model with fused projections cannot be saved");
        }
        for (Linear l : linears.values()) {
            if (l.weight.value().isPacked()) {
                throw new IllegalStateException("packed weights cannot be saved as safetensors");
            }
        }
        try {
            Files.createDirectories(dir);
            Files.writeString(dir.resolve("config.json"), Json.write(config.toHuggingFace()), StandardCharsets.UTF_8);
            Map<String, Tensor> tensors = new LinkedHashMap<>();
            java.util.Set<String> matrices = new java.util.HashSet<>();
            for (String l : linearNames(config)) {
                matrices.add(l + ".weight");
            }
            for (Map.Entry<String, Var> e : named.entrySet()) {
                Tensor t = e.getValue().value();
                if (config.extras().normOffset() && e.getKey().endsWith("norm.weight")) {
                    t = t.sub(1f);   // Gemma's files keep w for a scale of 1 + w
                }
                tensors.put(e.getKey(), matrices.contains(e.getKey()) ? t.transpose() : t);
            }
            SafeTensors.write(dir.resolve("model.safetensors"), tensors, Map.of("format", "pt"));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /**
     * Writes the model as a GGUF file that llama.cpp, Ollama and LM Studio can run, and
     * {@link #load} reads back: llama.cpp's tensor names and rotary layout, float16 or float32
     * matrices (packed ones unpacked), and the tokenizer's {@code tokenizer.ggml.*} metadata
     * when one is given. Llama 3 rope scaling goes in as llama.cpp's {@code rope_freqs}.
     *
     * @param file the {@code .gguf} file to write
     * @param tokenizer the model's tokenizer, or {@code null} to leave it out (llama.cpp
     *     needs one)
     * @param half whether matrices are stored as float16
     */
    public void saveGguf(Path file, PretrainedTokenizer tokenizer, boolean half) {
        GgufWriter.Type t = half ? GgufWriter.Type.F16 : GgufWriter.Type.F32;
        saveGguf(file, tokenizer, name -> t);
    }

    /**
     * Writes the model as a quantized GGUF file, as {@code llama-quantize} would: matrices in
     * {@code type}, norms and biases in float32, and the expert router in float32. With a
     * 4-bit type the output layer (the embedding, when the two are tied) goes in Q6_K, or Q8_0
     * where its rows do not fit Q6_K's blocks; with {@link GgufWriter.Type#Q4_K Q4_K} the value
     * and down projections do too, after llama.cpp's Q4_K_M mix.
     *
     * @param file the {@code .gguf} file to write
     * @param tokenizer the model's tokenizer, or {@code null}
     * @param type the storage type of the matrices
     */
    public void saveGguf(Path file, PretrainedTokenizer tokenizer, GgufWriter.Type type) {
        saveGguf(file, tokenizer, name -> {
            if (name.contains("ffn_gate_inp")) {
                return GgufWriter.Type.F32;
            }
            boolean four = type == GgufWriter.Type.Q4_0 || type == GgufWriter.Type.Q4_K;
            // the output layer (the embedding, when tied) stays at 6 bits, as llama-quantize keeps it
            boolean output = name.equals("output.weight") || lmHead == null && name.equals("token_embd.weight");
            if (four && output || type == GgufWriter.Type.Q4_K && (name.contains("attn_v.")
                    || name.contains("ffn_down"))) {
                return GgufWriter.Type.Q6_K;
            }
            return type;
        });
    }

    private void saveGguf(Path file, PretrainedTokenizer tokenizer,
            java.util.function.Function<String, GgufWriter.Type> types) {
        if (fused != null && !config.extras().fused()) {
            throw new IllegalStateException("a model with fused projections cannot be saved");
        }
        if (config.extras().mla().present()) {
            throw new UnsupportedOperationException("DeepSeek models cannot be written as GGUF yet; llama.cpp's "
                    + "convert_hf_to_gguf.py converts a folder saved with save");
        }
        String a = switch (config.architecture()) {
            case "qwen2", "qwen3", "phi3", "gemma", "gemma2" -> config.architecture();
            case "gemma3_text" -> "gemma3";
            case "qwen2_moe" -> "qwen2moe";
            case "qwen3_moe" -> "qwen3moe";
            default -> "llama";   // Mixtral too
        };
        LlamaConfig.Extras x = config.extras();
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("general.architecture", a);
        m.put("general.name", "brainiac-" + a);
        m.put(a + ".context_length", (long) config.maxPositions());
        m.put(a + ".embedding_length", (long) config.hidden());
        m.put(a + ".block_count", (long) config.layers());
        m.put(a + ".feed_forward_length", (long) config.intermediate());
        m.put(a + ".attention.head_count", (long) config.heads());
        m.put(a + ".attention.head_count_kv", (long) config.kvHeads());
        m.put(a + ".attention.layer_norm_rms_epsilon", config.rmsEps());
        m.put(a + ".rope.freq_base", (float) config.rope().theta());
        m.put(a + ".rope.dimension_count", (long) config.rope().dim());
        m.put(a + ".attention.key_length", (long) config.headDim());
        m.put(a + ".attention.value_length", (long) config.headDim());
        m.put(a + ".vocab_size", (long) config.vocabSize());
        if (x.slidingWindow() > 0) {
            m.put(a + ".attention.sliding_window", (long) x.slidingWindow());
            if (x.globalEvery() > 0) {
                m.put(a + ".attention.sliding_window_pattern", (long) x.globalEvery());
            }
        }
        if (x.localTheta() > 0) {
            m.put(a + ".rope.freq_base_swa", (float) x.localTheta());
        }
        if (x.queryScale() > 0) {
            m.put(a + ".attention.scale", x.queryScale());
        }
        if (x.attentionSoftcap() > 0) {
            m.put(a + ".attn_logit_softcapping", x.attentionSoftcap());
        }
        if (x.finalSoftcap() > 0) {
            m.put(a + ".final_logit_softcapping", x.finalSoftcap());
        }
        LlamaConfig.Moe moe = x.moe();
        if (moe.present()) {
            m.put(a + ".expert_count", (long) moe.experts());
            m.put(a + ".expert_used_count", (long) moe.perToken());
            m.put(a + ".expert_feed_forward_length", (long) moe.ffn());
            if (moe.sharedFfn() > 0) {
                m.put(a + ".expert_shared_feed_forward_length", (long) moe.sharedFfn());
            }
            if (!a.equals("llama")) {
                m.put(a + ".expert_weights_norm", moe.normalize());
            }
        }
        Rope.Settings r = config.rope();
        Map<String, Tensor> t = new LinkedHashMap<>();
        switch (r.type()) {
            case "default" -> {
            }
            case "longrope" -> {
                m.put(a + ".rope.scaling.original_context_length", (long) r.originalMaxPositions());
                m.put(a + ".rope.scaling.attn_factor", (float) rope.magnitude());
                t.put("rope_factors_short.weight", Tensor.of(Shape.of(r.freqFactors().length), r.freqFactors()));
                t.put("rope_factors_long.weight", Tensor.of(Shape.of(r.freqFactors().length), r.freqFactors()));
            }
            case "linear", "yarn" -> {
                m.put(a + ".rope.scaling.type", r.type());
                m.put(a + ".rope.scaling.factor", (float) r.factor());
                m.put(a + ".rope.scaling.original_context_length", (long) r.originalMaxPositions());
                if (r.type().equals("yarn")) {
                    m.put(a + ".rope.scaling.yarn_beta_fast", (float) r.betaFast());
                    m.put(a + ".rope.scaling.yarn_beta_slow", (float) r.betaSlow());
                }
            }
            default -> {
                // llama3 and others: the divisors from plain frequencies to the scaled ones
                double[] plain = new Rope(new Rope.Settings(r.dim(), r.theta(), "default", 1, 1, 4,
                        r.originalMaxPositions(), null)).frequencies();
                double[] scaled = rope.frequencies();
                float[] f = new float[plain.length];
                for (int i = 0; i < f.length; i++) {
                    f[i] = (float) (plain[i] / scaled[i]);
                }
                t.put("rope_freqs.weight", Tensor.of(Shape.of(f.length), f));
            }
        }
        if (tokenizer != null) {
            m.putAll(tokenizer.ggufMetadata());
        }
        t.put("token_embd.weight", plain(embed.value()));
        t.put("output_norm.weight", plain(norm.value()));
        if (lmHead != null) {
            t.put("output.weight", plain(lmHead.weight.value()).transpose());
        }
        boolean permuted = a.equals("llama");
        for (int i = 0; i < config.layers(); i++) {
            Map<String, String> parts = ggufParts(config, i);
            String p = "model.layers." + i + ".";
            String g = "blk." + i + ".";
            for (Map.Entry<String, String> n : ggufNorms(config).entrySet()) {
                t.put(g + n.getValue() + ".weight", plain(named.get(p + n.getKey() + ".weight").value()));
            }
            for (Map.Entry<String, String> e : parts.entrySet()) {
                Linear l = linears.get(p + e.getKey());
                int heads = e.getValue().equals("attn_q") ? config.heads()
                        : e.getValue().equals("attn_k") ? config.kvHeads() : 0;
                Tensor w = plain(l.weight.value()).transpose();   // [out, in], as llama.cpp keeps it
                Tensor bias = l.bias == null ? null : plain(l.bias.value());
                if (permuted && heads > 0) {
                    int[] order = unpermute(heads, config.headDim());
                    int[] inverse = new int[order.length];
                    for (int k = 0; k < order.length; k++) {
                        inverse[order[k]] = k;
                    }
                    Tensor idx = indices(inverse, w.device());
                    w = w.gather(0, idx);
                    bias = bias == null ? null : bias.gather(0, idx);
                }
                t.put(g + e.getValue() + ".weight", w);
                if (bias != null) {
                    t.put(g + e.getValue() + ".bias", bias);
                }
            }
            Experts ex = blocks.get(i).experts;
            if (ex != null) {
                // as llama.cpp: the router, then each projection's experts in one [experts, out, in] stack
                t.put(g + "ffn_gate_inp.weight", plain(ex.router.weight.value()).transpose());
                Linear[][] all = {ex.gate, ex.up, ex.down};
                String[] stored = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
                for (int k = 0; k < 3; k++) {
                    Tensor[] each = new Tensor[all[k].length];
                    for (int e = 0; e < each.length; e++) {
                        Tensor w = plain(all[k][e].weight.value()).transpose();
                        each[e] = w.reshape(1, w.shape().dim(0), w.shape().dim(1));
                    }
                    t.put(g + stored[k] + ".weight", Tensor.concat(0, each));
                }
                if (ex.sharedGate != null) {
                    t.put(g + "ffn_gate_shexp.weight", plain(ex.sharedGate.weight.value()).transpose());
                    t.put(g + "ffn_up_shexp.weight", plain(ex.sharedUp.weight.value()).transpose());
                    t.put(g + "ffn_down_shexp.weight", plain(ex.sharedDown.weight.value()).transpose());
                    t.put(g + "ffn_gate_inp_shexp.weight", plain(ex.sharedScale.weight.value()).reshape(config.hidden()));
                }
            }
        }
        GgufWriter.write(file, m, t, types);
    }

    /** Values a writer can read: packed matrices unpacked. */
    private static Tensor plain(Tensor t) {
        return t.isPacked() ? t.unpacked() : t;
    }

    @Override
    public String toString() {
        return "Llama[" + config.architecture() + ", " + config.layers() + " layers, " + config.hidden() + " hidden, "
                + config.heads() + "/" + config.kvHeads() + " heads, " + dtype + " on " + device + "]";
    }
}
