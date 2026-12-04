package io.github.zzuegg.brainiac.llm;

import io.github.zzuegg.brainiac.io.Gguf;
import io.github.zzuegg.brainiac.nn.HotCache;
import io.github.zzuegg.brainiac.tensor.DType;
import io.github.zzuegg.brainiac.tensor.Device;
import io.github.zzuegg.brainiac.tensor.Shape;
import io.github.zzuegg.brainiac.tensor.Tensor;
import io.github.zzuegg.brainiac.tensor.spi.ActivationOp;
import io.github.zzuegg.brainiac.tensor.spi.GgmlBlocks;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.IntStream;

/**
 * Qwen3.5 and Qwen3.6 dense models (llama.cpp's {@code qwen35} architecture) from a GGUF file,
 * for inference: three of every four blocks replace attention with a gated delta net (linear
 * attention with a recurrent state, after a short causal convolution), the fourth is full
 * attention with a sigmoid output gate, partial rotary positions and normalized queries and
 * keys. PrismML's Bonsai models are this architecture with ternary or 1-bit weights and a
 * Hadamard rotation folded into them ({@code prism.hadamard.*}); their inputs are rotated
 * back here before each such product.
 *
 * <p>The products run on {@code device}: on the CPU the weights are read in place from the
 * file in its formats (see {@link Gguf#blocks}), so the model takes about its file size in
 * memory. Everything between them (norms, the convolution, the recurrences, attention over
 * the cache) is computed on the host in float32, one sequence and token at a time, as
 * llama.cpp's graph for this architecture computes it. On any other device a dense model's
 * whole pass runs there instead ({@link Qwen35Kernels}), with its caches and states, so the
 * host waits once per pass rather than around every product. The multi-token-prediction block
 * some files carry is not used.
 */
public final class Qwen35 implements LanguageModel, SelfDrafting, AutoCloseable {

    /** The GGUF {@code general.architecture} of the dense models. */
    public static final String ARCHITECTURE = "qwen35";

    /** The GGUF {@code general.architecture} of the mixtures of experts. */
    public static final String MOE_ARCHITECTURE = "qwen35moe";

    /**
     * Prompt tokens per product, {@code -Dbrainiac.llm.chunk}: each weight is decoded once per
     * chunk, and up to {@code brainiac.cpu.blockRows} rows stay on the CPU's in-place block
     * kernels. Also the most tokens per pass that keeps the logits of every token ({@link #nextAll}).
     */
    private static final int CHUNK = Integer.getInteger("brainiac.llm.chunk", 512);

    /**
     * Prompt tokens per pass on a GPU, {@code -Dbrainiac.llm.deviceChunk}: products of more rows
     * fill its last wave of work groups better (2048 read a 27B model's prompt 6% faster than
     * 512 on an RX 9070 XT, for about 730 MB more at the peak).
     */
    private static final int DEVICE_CHUNK = Integer.getInteger("brainiac.llm.deviceChunk",
            Integer.getInteger("brainiac.llm.chunk", 2048));

    /**
     * The hyperparameters, from the file's {@code qwen35.*} or {@code qwen35moe.*} keys;
     * {@code experts} is 0 for a dense model.
     */
    public record Config(int layers, int embd, int ffn, int heads, int kvHeads, int headDim, int ropeDim,
            double ropeBase, float eps, int convKernel, int keyHeads, int keyDim, int valueHeads, int valueDim,
            boolean[] recurrent, int vocab, int experts, int expertsUsed, float expertScale) {

        /** @return the width of the convolved query, key and value of a delta-net block */
        public int convDim() {
            return 2 * keyHeads * keyDim + valueHeads * valueDim;
        }
    }

    private final Gguf gguf;
    private final Config config;
    private final Device device;
    private final GgmlBlocks embed;
    private final Hadamard embedInverse;
    private final Proj output;
    private final float[] outputNorm;
    private final Block[] blocks;
    /** The blocks' small weights on the device when a whole pass runs there, else null. */
    private final OnDevice[] onDevice;
    private final Tensor outputNormOnDevice;
    /** The multi-token-prediction block, on the device, or null. */
    private final Mtp mtp;
    /** Inverse rotary frequencies {@code base^(-2i / ropeDim)}, precomputed once per model. */
    private final double[] ropeInv;
    /** Growing on-device cos/sin table {@code [capacity, ropeDim / 2]} for zero-upload decode. */
    private volatile RopeTable ropeTable;

    private record RopeTable(int capacity, Tensor cos, Tensor sin) {
    }

    private static final int ROPE_TABLE_CHUNK = 1024;
    private static final int MAX_ROPE_TABLE = 131_072;

    private Qwen35(Gguf gguf, Config config, Device device, GgmlBlocks embed, Hadamard embedInverse, Proj output,
            float[] outputNorm, Block[] blocks, boolean wholePass, Mtp mtp) {
        this.gguf = gguf;
        this.config = config;
        this.device = device;
        this.quantizedCache = quantizedByDefault(device);
        this.embed = embed;
        this.embedInverse = embedInverse;
        this.output = output;
        this.outputNorm = outputNorm;
        this.blocks = blocks;
        int half = config.ropeDim() / 2;
        this.ropeInv = new double[half];
        for (int i = 0; i < half; i++) {
            this.ropeInv[i] = Math.pow(config.ropeBase(), -2.0 * i / config.ropeDim());
        }
        if (wholePass) {
            onDevice = new OnDevice[blocks.length];
            for (int i = 0; i < blocks.length; i++) {
                onDevice[i] = OnDevice.of(blocks[i], device);
            }
            outputNormOnDevice = vector(outputNorm, device);
            this.mtp = mtp;
        } else {
            onDevice = null;
            outputNormOnDevice = null;
            this.mtp = null;
        }
    }

    /**
     * Whether a whole forward pass runs on the device, {@code -Dbrainiac.llm.wholePass}: by
     * default on any device but the CPU, for dense models; {@code false} computes everything
     * between the products on the host instead.
     */
    private static final boolean WHOLE_PASS = !"false".equals(System.getProperty("brainiac.llm.wholePass"));

    /** Whether a file's multi-token-prediction block is loaded for drafting ({@code -Dbrainiac.llm.mtp=false}: not). */
    private static final boolean MTP = !"false".equals(System.getProperty("brainiac.llm.mtp"));

    /**
     * The position the draft block gives a pair of a hidden state and the token after it,
     * relative to the hidden state's ({@code -Dbrainiac.llm.mtpShift}, 0 or 1).
     */
    private static final int MTP_SHIFT = Integer.getInteger("brainiac.llm.mtpShift", 0);
    /**
     * Whether a draft step after the first starts from the draft block's output before its
     * final norm instead of after it, {@code -Dbrainiac.llm.mtpChainRaw=true}: for measuring
     * which one guesses the second token better.
     */
    private static final boolean MTP_CHAIN_RAW = Boolean.getBoolean("brainiac.llm.mtpChainRaw");

    /**
     * The longest pass after which the device path keeps what {@link State#truncate} needs to
     * go back to any of its tokens (the delta nets' state after each): a speculative step's.
     */
    private static final int MOST_KEPT = 64;

    /**
     * Whether {@link #load} reads this file.
     *
     * @param gguf an open GGUF file
     * @return {@code true} for the {@code qwen35} and {@code qwen35moe} architectures
     */
    public static boolean reads(Gguf gguf) {
        return ARCHITECTURE.equals(gguf.architecture()) || MOE_ARCHITECTURE.equals(gguf.architecture());
    }

    /**
     * Whether a path is a {@code .gguf} file of this architecture.
     *
     * @param path any model path
     * @return {@code true} for a {@code qwen35} or {@code qwen35moe} GGUF file
     */
    public static boolean reads(Path path) {
        if (!path.getFileName().toString().endsWith(".gguf") || !java.nio.file.Files.isRegularFile(path)) {
            return false;
        }
        try (Gguf g = Gguf.open(path, true)) {
            return reads(g);
        }
    }

    /**
     * Loads a model. The file stays mapped until {@link #close}.
     *
     * @param path the {@code .gguf} file
     * @param device where the products run
     * @return the model
     */
    public static Qwen35 load(Path path, Device device) {
        Gguf gguf = Gguf.open(path, true);
        try {
            return load(gguf, device);
        } catch (RuntimeException e) {
            gguf.close();
            throw e;
        }
    }

    /**
     * Loads a model from an open file, which must stay open while the model is used.
     *
     * @param gguf the file
     * @param device where the products run
     * @return the model
     */
    public static Qwen35 load(Gguf gguf, Device device) {
        return load(gguf, device, WHOLE_PASS && !device.equals(Device.cpu()));
    }

    /**
     * Loads a mixture-of-experts model with its routed experts on the CPU (read in place from the
     * file, zero copy) and everything else (delta nets, attention, shared experts, norms, output
     * layer and caches) on {@code device}. {@code gpuExpertLayers} keeps the first layers' routed
     * experts on {@code device} to fill leftover GPU memory.
     *
     * @param path the {@code .gguf} file
     * @param device where everything but the CPU-offloaded experts runs, usually a GPU
     * @param gpuExpertLayers how many of the first layers keep their experts on {@code device}
     * @return the model
     * @throws IllegalArgumentException if the model has no experts or {@code gpuExpertLayers < 0}
     */
    public static Qwen35 loadExpertsOnCpu(Path path, Device device, int gpuExpertLayers) {
        if (gpuExpertLayers < 0) {
            throw new IllegalArgumentException("gpuExpertLayers is " + gpuExpertLayers);
        }
        Gguf gguf = Gguf.open(path, true);
        try {
            return loadExpertsOnCpu(gguf, device, gpuExpertLayers);
        } catch (RuntimeException e) {
            gguf.close();
            throw e;
        }
    }

    /**
     * As {@link #loadExpertsOnCpu(Path, Device, int)}, from an already open file which must stay
     * open while the model is used.
     *
     * @param gguf the file
     * @param device where everything but the CPU-offloaded experts runs
     * @param gpuExpertLayers how many of the first layers keep their experts on {@code device}
     * @return the model
     */
    public static Qwen35 loadExpertsOnCpu(Gguf gguf, Device device, int gpuExpertLayers) {
        if (gpuExpertLayers < 0) {
            throw new IllegalArgumentException("gpuExpertLayers is " + gpuExpertLayers);
        }
        if (!reads(gguf)) {
            throw new IllegalArgumentException("not a qwen35 or qwen35moe model: " + gguf.architecture());
        }
        Config c = config(gguf);
        if (c.experts() <= 0) {
            throw new IllegalArgumentException("model has no experts to keep on the CPU");
        }
        return load(gguf, device, WHOLE_PASS && !device.equals(Device.cpu()), Math.min(gpuExpertLayers, c.layers()));
    }

    /** As {@link #load(Path, Device)}, choosing where the steps between the products run; for tests. */
    static Qwen35 load(Path path, Device device, boolean wholePass) {
        Gguf gguf = Gguf.open(path, true);
        try {
            return load(gguf, device, wholePass, -1);
        } catch (RuntimeException e) {
            gguf.close();
            throw e;
        }
    }

    private static Qwen35 load(Gguf gguf, Device device, boolean wholePass) {
        return load(gguf, device, wholePass, -1);
    }

    private static Qwen35 load(Gguf gguf, Device device, boolean wholePass, int requestedGpuExpertLayers) {
        if (!reads(gguf)) {
            throw new IllegalArgumentException("not a qwen35 or qwen35moe model: " + gguf.architecture());
        }
        Config c = config(gguf);
        int fixedGpuExpertLayers = fixedGpuExpertLayers(c, device, requestedGpuExpertLayers);
        Rotations rot = Rotations.of(gguf, c);
        GgmlBlocks embed = gguf.mapped("token_embd.weight");
        String outName = gguf.contains("output.weight") ? "output.weight" : "token_embd.weight";
        Proj output = new Proj(weight(gguf, outName, device), rot.forward(outName), c.embd(), c.vocab(), device);
        Block[] blocks = new Block[c.layers()];
        Device.Memory mem = device.memory().orElse(null);
        long autoBudget = mem != null && mem.budget() > 0 ? (long) (mem.budget() * 0.84) : 0;
        long[] layerNonExpEst = fixedGpuExpertLayers < 0 && autoBudget > 0 ? estimateNonExpertSuffix(gguf, c) : null;
        long measuredExpertLayer = 0;
        boolean gpuExpertsFull = false;
        for (int i = 0; i < c.layers(); i++) {
            Device expDev = device;
            if (c.experts() > 0) {
                if (fixedGpuExpertLayers >= 0) {
                    expDev = i < fixedGpuExpertLayers ? device : Device.cpu();
                } else if (autoBudget > 0) {
                    long inUse = device.memory().map(Device.Memory::inUse).orElse(0L);
                    long remNonExp = layerNonExpEst[i];
                    long nextExp = measuredExpertLayer > 0 ? measuredExpertLayer : estimateLayerExperts(gguf, i);
                    if (gpuExpertsFull || inUse + remNonExp + nextExp > autoBudget) {
                        gpuExpertsFull = true;
                        expDev = Device.cpu();
                    }
                }
            }
            long before = expDev.equals(device) && c.experts() > 0 && fixedGpuExpertLayers < 0 && autoBudget > 0
                    ? device.memory().map(Device.Memory::inUse).orElse(0L) : 0L;
            blocks[i] = Block.load(gguf, c, i, device, expDev, rot);
            if (expDev.equals(device) && c.experts() > 0 && fixedGpuExpertLayers < 0 && autoBudget > 0) {
                long after = device.memory().map(Device.Memory::inUse).orElse(0L);
                long delta = Math.max(0L, after - before);
                if (delta > measuredExpertLayer) {
                    measuredExpertLayer = delta;
                }
            }
        }
        boolean whole = wholePass && Qwen35Kernels.GROUP % c.keyDim() == 0;
        String nextn = "blk." + c.layers() + ".nextn.eh_proj.weight";
        Mtp mtp = whole && c.experts() == 0 && MTP && gguf.contains(nextn) ? Mtp.load(gguf, c, device, rot, output) : null;
        return new Qwen35(gguf, c, device, embed, rot.inverse("token_embd.weight"), output,
                floats(gguf, "output_norm.weight"), blocks, whole, mtp);
    }

    /** Returns an explicit gpuExpertLayers count, or -1 for automatic VRAM-budgeted placement. */
    private static int fixedGpuExpertLayers(Config c, Device device, int requested) {
        if (c.experts() <= 0 || device.kind() != Device.Kind.GPU) {
            return c.layers();
        }
        if (requested >= 0) {
            return Math.min(requested, c.layers());
        }
        String prop = System.getProperty("brainiac.llm.gpuExpertLayers");
        if (prop != null) {
            return Math.max(0, Math.min(Integer.parseInt(prop), c.layers()));
        }
        return -1;
    }

    /** Suffix sums of estimated GPU bytes for non-expert weights in blocks {@code i..layers-1}. */
    private static long[] estimateNonExpertSuffix(Gguf gguf, Config c) {
        long[] perLayer = new long[c.layers()];
        for (String name : gguf.names()) {
            if (!name.startsWith("blk.") || name.contains("_exps.")) {
                continue;
            }
            int dot = name.indexOf('.', 4);
            if (dot < 0) {
                continue;
            }
            int idx = Integer.parseInt(name.substring(4, dot));
            if (idx >= 0 && idx < c.layers()) {
                perLayer[idx] += estimatedGpuBytes(gguf, name);
            }
        }
        long[] suffix = new long[c.layers() + 1];
        for (int i = c.layers() - 1; i >= 0; i--) {
            suffix[i] = suffix[i + 1] + perLayer[i];
        }
        return suffix;
    }

    private static long estimateLayerExperts(Gguf gguf, int layer) {
        String p = "blk." + layer + ".";
        long total = 0;
        for (String name : gguf.names()) {
            if (name.startsWith(p) && name.contains("_exps.")) {
                total += estimatedGpuBytes(gguf, name);
            }
        }
        return total;
    }

    /** Conservative estimate of a tensor's packed/float size on a GPU. */
    private static long estimatedGpuBytes(Gguf gguf, String name) {
        long elems = gguf.shape(name).size();
        return switch (gguf.format(name)) {
            case "Q2_K", "Q3_K", "Q4_0", "Q4_1", "Q4_K", "TQ1_0", "TQ2_0", "Q1_0", "Q2_0", "PQ2_0", "PTQ1_0",
                 "IQ3_XXS", "IQ3_S", "IQ4_XS", "IQ4_NL", "MXFP4", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ1_S", "IQ1_M" ->
                elems * 9 / 16;
            case "Q5_0", "Q5_1", "Q5_K", "Q6_K", "Q8_0", "Q8_1" ->
                elems * 9 / 8;
            case "F16", "BF16" -> elems * 2;
            default -> elems * 4;
        };
    }

    /** @return the hyperparameters */
    public Config config() {
        return config;
    }

    @Override
    public int vocabSize() {
        return config.vocab();
    }

    private volatile boolean quantizedCache;
    private volatile int reservedContext = Integer.getInteger("brainiac.llm.context", 0);

    /**
     * Whether the cache is 8-bit unless set: {@code -Dbrainiac.llm.kv8}, else on Vulkan, where
     * attention reads the levels directly and long texts run 2.5 to 3 times faster with them
     * than with a full cache (perplexity +0.001).
     */
    private static boolean quantizedByDefault(Device device) {
        String set = System.getProperty("brainiac.llm.kv8");
        if (set != null) {
            return Boolean.parseBoolean(set);
        }
        return device.kind() == Device.Kind.GPU && device.name().startsWith("vulkan");
    }

    /**
     * Sets whether states made from now on keep the attention blocks' keys and values on the
     * device as 8-bit levels with a scale per head and position: a quarter of float32's
     * memory, for long texts, at a small loss of accuracy; attention reads the levels
     * directly where the backend has a kernel for it. By default on Vulkan; also {@code
     * -Dbrainiac.llm.kv8=true|false}.
     *
     * @param quantized whether to quantize the cache
     * @return this model
     */
    public Qwen35 quantizeCache(boolean quantized) {
        this.quantizedCache = quantized;
        return this;
    }

    /**
     * Sets how many positions the attention caches of states made from now on take room for
     * at once, so a long text never makes them grow (which copies them, and while it does
     * holds old and new together); 0, the default, starts small and doubles. Also
     * {@code -Dbrainiac.llm.context=n}.
     *
     * @param tokens the positions, or 0
     * @return this model
     */
    public Qwen35 reserveContext(int tokens) {
        if (tokens < 0) {
            throw new IllegalArgumentException("tokens must be at least 0, got " + tokens);
        }
        this.reservedContext = tokens;
        return this;
    }

    private KvSpec kvSpec() {
        return new KvSpec(quantizedCache, reservedContext);
    }

    @Override
    public State newState(int batch) {
        return new Cache(config, batch, kvSpec());
    }

    @Override
    public Tensor next(State state, int[][] tokens, boolean[][] padding) {
        Cache cache = (Cache) state;
        if (tokens.length != cache.rows.length) {
            throw new IllegalArgumentException(tokens.length + " sequences for a state of " + cache.rows.length);
        }
        int batch = tokens.length;
        int vocab = config.vocab();
        if (onDevice != null) {
            boolean keepLast = batch > 1 || padding != null;
            Tensor[] rowOuts = new Tensor[batch];
            for (int b = 0; b < batch; b++) {
                List<Integer> real = new ArrayList<>();
                for (int t = 0; t < tokens[b].length; t++) {
                    if (padding == null || !padding[b][t]) {
                        real.add(tokens[b][t]);
                    }
                }
                Row row = cache.rows[b];
                Tensor last = null;
                int chunk = config.experts() > 0 ? Math.min(DEVICE_CHUNK, CHUNK) : DEVICE_CHUNK;
                for (int from = 0; from < real.size(); from += chunk) {
                    int to = Math.min(real.size(), from + chunk);
                    int[] ids = new int[to - from];
                    for (int i = 0; i < ids.length; i++) {
                        ids[i] = real.get(from + i);
                    }
                    boolean wantLogits = to == real.size();
                    last = forwardOnDevice(row, embedded(ids), ids.length, false, wantLogits);
                }
                if (last == null) {
                    if (row.lastLogitsDevice != null) {
                        last = row.lastLogitsDevice.copy();
                    } else if (row.lastLogits != null) {
                        last = Tensor.of(Shape.of(1, vocab), row.lastLogits, device);
                    } else {
                        last = Tensor.zeros(Shape.of(1, vocab), DType.FLOAT32, device);
                    }
                } else if (keepLast) {
                    Tensor saved = last.copy();
                    Tensor.evaluate(List.of(saved));
                    if (row.lastLogitsDevice != null) {
                        row.lastLogitsDevice.release();
                    }
                    row.lastLogitsDevice = saved;
                } else if (row.lastLogitsDevice != null) {
                    row.lastLogitsDevice.release();
                    row.lastLogitsDevice = null;
                }
                row.lastLogits = null;
                rowOuts[b] = last;
            }
            cache.length += tokens[0].length;
            if (batch == 1) {
                return rowOuts[0];
            }
            Tensor out = Tensor.concat(0, rowOuts);
            Tensor.evaluate(List.of(out));
            for (Tensor r : rowOuts) {
                r.release();
            }
            return out;
        }
        float[] logits = new float[batch * vocab];
        for (int b = 0; b < batch; b++) {
            List<Integer> real = new ArrayList<>();
            for (int t = 0; t < tokens[b].length; t++) {
                if (padding == null || !padding[b][t]) {
                    real.add(tokens[b][t]);
                }
            }
            Row row = cache.rows[b];
            float[] last = null;
            for (int from = 0; from < real.size(); from += CHUNK) {
                int to = Math.min(real.size(), from + CHUNK);
                int[] ids = new int[to - from];
                for (int i = 0; i < ids.length; i++) {
                    ids[i] = real.get(from + i);
                }
                last = forwardHost(row, ids, false, to == real.size());
            }
            if (last == null) {
                last = row.lastLogits == null ? new float[vocab] : row.lastLogits;
            }
            row.lastLogits = last;
            System.arraycopy(last, 0, logits, b * vocab, vocab);
        }
        cache.length += tokens[0].length;
        return Tensor.of(Shape.of(batch, vocab), logits, device);
    }

    /**
     * As {@link #next} without padding, but with the logits after every new token: {@code
     * [batch, steps, vocab]}, from one pass over the prompt (as scoring a text needs).
     */
    @Override
    public Tensor nextAll(State state, int[][] tokens) {
        Cache cache = (Cache) state;
        if (tokens.length != cache.rows.length) {
            throw new IllegalArgumentException(tokens.length + " sequences for a state of " + cache.rows.length);
        }
        int batch = tokens.length;
        int steps = tokens[0].length;
        int v = config.vocab();
        if (onDevice != null) {
            Tensor[] perRow = new Tensor[batch];
            for (int b = 0; b < batch; b++) {
                Row row = cache.rows[b];
                List<Tensor> parts = new ArrayList<>();
                int chunk = config.experts() > 0 ? Math.min(DEVICE_CHUNK, CHUNK) : DEVICE_CHUNK;
                for (int from = 0; from < steps; from += chunk) {
                    int[] ids = Arrays.copyOfRange(tokens[b], from, Math.min(steps, from + chunk));
                    parts.add(forwardOnDevice(row, embedded(ids), ids.length, true, true));
                }
                if (parts.size() == 1) {
                    perRow[b] = parts.getFirst();
                } else {
                    Tensor joined = Tensor.concat(0, parts.toArray(Tensor[]::new));
                    Tensor.evaluate(List.of(joined));
                    for (Tensor p : parts) {
                        p.release();
                    }
                    perRow[b] = joined;
                }
                if (batch > 1) {
                    Tensor saved = perRow[b].slice(0, steps - 1, steps);
                    Tensor.evaluate(List.of(saved));
                    if (row.lastLogitsDevice != null) {
                        row.lastLogitsDevice.release();
                    }
                    row.lastLogitsDevice = saved;
                } else if (row.lastLogitsDevice != null) {
                    row.lastLogitsDevice.release();
                    row.lastLogitsDevice = null;
                }
                row.lastLogits = null;
            }
            cache.length += steps;
            if (batch == 1) {
                return perRow[0].reshape(1, steps, v);
            }
            Tensor out = Tensor.concat(0, perRow).reshape(batch, steps, v);
            Tensor.evaluate(List.of(out));
            for (Tensor r : perRow) {
                r.release();
            }
            return out;
        }
        float[] logits = new float[batch * steps * v];
        for (int b = 0; b < batch; b++) {
            Row row = cache.rows[b];
            for (int from = 0; from < steps; from += CHUNK) {
                int[] ids = Arrays.copyOfRange(tokens[b], from, Math.min(steps, from + CHUNK));
                float[] all = forwardHost(row, ids, true, true);
                System.arraycopy(all, 0, logits, (b * steps + from) * v, all.length);
                row.lastLogits = Arrays.copyOfRange(all, all.length - v, all.length);
            }
        }
        cache.length += steps;
        return Tensor.of(Shape.of(batch, steps, v), logits, device);
    }

    /** Host forward pass; skips the output projection when {@code wantLogits} is false. */
    private float[] forwardHost(Row row, int[] ids, boolean each, boolean wantLogits) {
        int n = ids.length;
        int d = config.embd();
        float[] x = embedded(ids);
        for (int i = 0; i < blocks.length; i++) {
            blocks[i].forward(x, n, row, i, config);
        }
        row.position += n;
        if (!wantLogits) {
            return null;
        }
        int rows = each ? n : 1;
        float[] h = Arrays.copyOfRange(x, (n - rows) * d, n * d);
        for (int t = 0; t < rows; t++) {
            rmsNorm(h, t * d, d, outputNorm, config.eps());
        }
        return output.apply(h, rows);
    }

    /** The embeddings of {@code ids}, {@code [n, embd]}. */
    private float[] embedded(int[] ids) {
        int d = config.embd();
        float[] x = new float[ids.length * d];
        float[] e = new float[d];
        for (int t = 0; t < ids.length; t++) {
            embed.decodeRow(ids[t], e);
            if (embedInverse != null) {
                embedInverse.inverse(e);
            }
            System.arraycopy(e, 0, x, t * d, d);
        }
        return x;
    }

    /**
     * The blocks and (when {@code wantLogits}) the output on the device: one upload of the
     * embeddings, every step between them recorded for the device without waiting, and the
     * logits left on the device.
     */
    private Tensor forwardOnDevice(Row row, float[] embedded, int n, boolean each, boolean wantLogits) {
        Config c = config;
        int d = c.embd();
        Tensor x = Tensor.of(Shape.of(n, d), embedded, device);
        Tensor[] rope = null;
        // what a block made and no later one reads, given back to the device after each block:
        // left to the garbage collector, the device's memory pool asks for a full collection
        // every few tokens
        List<Tensor> dead = new ArrayList<>();
        boolean keep = n > 1 && n <= MOST_KEPT;
        for (int i = 0; i < blocks.length; i++) {
            Block b = blocks[i];
            OnDevice w = onDevice[i];
            Proj[] first = b.delta() != null ? b.delta().inputs() : b.attention().inputs();
            Tensor h = dead(dead, Hadamard.shared(d, first)
                    ? first[0].rotation().fused(1, x, null, w.attnNorm(), d, c.eps())
                    : rmsNorm(x, w.attnNorm(), c.eps()));
            Tensor y;
            RecurrentOnDevice compact = null;
            Tensor keptWindow = null;
            if (b.delta() != null) {
                RecurrentOnDevice r = row.deltaOnDevice(i, c, device);
                y = b.delta().forward(h, n, r, w, c, keep, dead);
                if (keep) {
                    keptWindow = r.window;
                } else if (n > COMPACT_AFTER) {
                    compact = r;
                }
            } else {
                if (rope == null) {
                    rope = rope(row.position, n);
                }
                y = b.attention().forward(h, n, row.attentionOnDevice(i), rope, w, c, keep, dead);
            }
            dead.add(x);
            x = x.add(y);
            Tensor ffnOut;
            if (b.ffn() instanceof Dense f) {
                h = dead(dead, Hadamard.shared(d, f.gate(), f.up())
                        ? f.gate().rotation().fused(1, x, null, w.postNorm(), d, c.eps())
                        : rmsNorm(x, w.postNorm(), c.eps()));
                Tensor act;
                if (w.gateUp() != null) {
                    Tensor in = dead(dead, f.gate().rotation().forward(h, d));
                    act = f.down().rotation().fusedSwiGlu(dead(dead, in.matmul(w.gateUp())), f.down().in());
                } else {
                    Tensor gate = f.gate().apply(h, dead);
                    Tensor up = f.up().apply(h, dead);
                    act = Hadamard.shared(f.down().in(), f.down())
                            ? f.down().rotation().fused(2, gate, up, null, f.down().in(), c.eps())
                            : gate.activation(ActivationOp.SILU, 0).mul(up);
                }
                ffnOut = f.down().apply(dead(dead, act), dead);
            } else {
                Experts exp = (Experts) b.ffn();
                h = dead(dead, rmsNorm(x, w.postNorm(), c.eps()));
                ffnOut = expertsOnDevice(exp, h, w, n, c, dead);
            }
            dead.add(x);
            x = x.add(ffnOut);
            // evaluate x (and delta-net checkpoint window when keeping) in one batch before releasing dead
            Tensor.evaluate(keptWindow != null ? List.of(x, keptWindow) : List.of(x));
            if (compact != null) {
                compact.compact(dead);
            }
            Tensor.release(dead, List.of(x));
            dead.clear();
        }
        int rows = each ? n : 1;
        Tensor logits = null;
        if (row.drafting && mtp != null) {
            // every token's normalized state, for the draft block's next pairs
            Tensor all = rmsNorm(x, outputNormOnDevice, c.eps());
            if (row.hidden.isEmpty()) {
                row.hiddenStart = row.position;
            }
            row.hidden.add(all);
            if (wantLogits) {
                Tensor normed = rows == n ? all : dead(dead, all.slice(0, n - rows, n));
                logits = output.apply(normed, dead);
                Tensor.evaluate(List.of(all, logits));
            } else {
                Tensor.evaluate(List.of(all));
            }
        } else if (wantLogits) {
            Tensor last = rows == n ? x : dead(dead, x.slice(0, n - rows, n));
            Tensor normed = dead(dead, rmsNorm(last, outputNormOnDevice, c.eps()));
            logits = output.apply(normed, dead);
            Tensor.evaluate(List.of(logits));
        }
        row.lastN = keep ? n : 0;
        dead.add(x);
        if (rope != null) {
            dead.addAll(List.of(rope));
        }
        Tensor.release(dead, logits == null ? List.of() : List.of(logits));
        row.position += n;
        return logits;
    }

    /**
     * Runs a MoE block's FFN on {@code device}: the shared expert always runs on {@code device}.
     * When the routed experts live on the CPU, {@code h} is downloaded once, the shared expert is
     * flushed to overlap with CPU routing and expert execution, and the routed sum is uploaded
     * back; when the routed experts live on {@code device}, only the tiny router logits cross to
     * the host to pick top-k indices and all active experts run on {@code device}.
     */
    private Tensor expertsOnDevice(Experts exp, Tensor h, OnDevice w, int n, Config c, List<Tensor> dead) {
        int d = c.embd();
        if (exp.expertDevice().equals(Device.cpu())) {
            HotCache<ExpertKey, CachedExpert> cache = device.equals(cacheDevice) ? expertCache : null;
            if (cache == null) {
                float[] hArr = h.toArray();
                Tensor sharedOut = sharedOnDevice(exp, h, w, d, c, dead);
                if (sharedOut != null) {
                    Tensor.evaluate(List.of(sharedOut));
                    device.flush();
                }
                float[] routedArr = exp.applyRouted(hArr, n, c);
                Tensor routed = dead(dead, Tensor.of(Shape.of(n, d), routedArr, device));
                return sharedOut == null ? routed : dead(dead, routed.add(sharedOut));
            }
            return cachedExpertsOnDevice(exp, h, w, n, c, cache, dead);
        }
        if (exp.stackedGateUp() != null) {
            // Zero-sync stacked GPU MoE: route + gate/up + SwiGLU + down + weighted combine all stay on GPU
            int e = c.experts();
            int k = c.expertsUsed();
            Tensor logits = exp.router().apply(h, dead);
            Tensor routed = dead(dead, Qwen35Kernels.moeRoute(logits, n, e, k, c.expertScale()));
            Tensor sharedOut = sharedOnDevice(exp, h, w, d, c, dead);
            Proj sgu = exp.stackedGateUp();
            Proj sdn = exp.stackedDown();
            Tensor hIn = sgu.rotation() == null ? h : dead(dead, sgu.rotation().forward(h, d));
            Tensor gu = dead(dead, hIn.matmulPackedIndexed(sgu.w(), routed, n * k, sgu.in()));
            int ff = sdn.in();
            Tensor act = Hadamard.shared(ff, sdn)
                    ? dead(dead, sdn.rotation().fusedSwiGlu(gu, ff))
                    : dead(dead, Qwen35Kernels.swiglu(gu, ff));
            Tensor ye = dead(dead, act.matmulPackedIndexed(sdn.w(), routed, n * k, ff));
            return dead(dead, Qwen35Kernels.moeCombine(ye, routed, sharedOut, n, k, d));
        }
        // GPU-resident routed experts: compute router logits first (1 small sync), then queue
        // shared expert + only the active experts on GPU
        float[] logits = exp.router().apply(h, dead).toArray();
        Tensor sharedOut = sharedOnDevice(exp, h, w, d, c, dead);
        int e = c.experts();
        int k = c.expertsUsed();
        if (n == 1) {
            int[] top = new int[k];
            float[] wt = new float[k];
            routeOne(logits, 0, e, k, c.expertScale(), top, wt);
            Tensor routed = null;
            for (int j = 0; j < k; j++) {
                Tensor ye = runGpuExpert(exp, top[j], h, c, dead);
                ye = dead(dead, ye.mul(wt[j]));
                routed = routed == null ? ye : dead(dead, routed.add(ye));
            }
            return sharedOut == null ? routed : dead(dead, routed.add(sharedOut));
        }
        int[] counts = new int[e];
        int[] chosen = new int[n * k];
        float[] weights = new float[n * k];
        int[] top = new int[k];
        float[] wt = new float[k];
        for (int t = 0; t < n; t++) {
            routeOne(logits, t * e, e, k, c.expertScale(), top, wt);
            for (int j = 0; j < k; j++) {
                int ex = top[j];
                chosen[t * k + j] = ex;
                weights[t * k + j] = wt[j];
                counts[ex]++;
            }
        }
        int[] offsets = new int[e + 1];
        for (int ex = 0; ex < e; ex++) {
            offsets[ex + 1] = offsets[ex] + counts[ex];
        }
        int[] tokIdx = new int[n * k];
        float[] tokWt = new float[n * k];
        int[] pos = offsets.clone();
        for (int t = 0; t < n; t++) {
            for (int j = 0; j < k; j++) {
                int ex = chosen[t * k + j];
                int at = pos[ex]++;
                tokIdx[at] = t;
                tokWt[at] = weights[t * k + j];
            }
        }
        if (n <= 8) {
            // small-batch fast path (e.g. speculative verification): avoid per-expert host uploads,
            // gather/scatterAdd dispatches, and mid-layer GPU syncs
            Tensor[] hRows = new Tensor[n];
            for (int t = 0; t < n; t++) {
                hRows[t] = dead(dead, h.slice(0, t, t + 1));
            }
            Tensor[] byTok = new Tensor[n];
            for (int ex = 0; ex < e; ex++) {
                int start = offsets[ex];
                int m = offsets[ex + 1] - start;
                if (m == 0) {
                    continue;
                }
                if (m == 1) {
                    int t = tokIdx[start];
                    Tensor ye = runGpuExpert(exp, ex, hRows[t], c, dead);
                    ye = dead(dead, ye.mul(tokWt[start]));
                    byTok[t] = byTok[t] == null ? ye : dead(dead, byTok[t].add(ye));
                } else {
                    Tensor[] rows = new Tensor[m];
                    for (int r = 0; r < m; r++) {
                        rows[r] = hRows[tokIdx[start + r]];
                    }
                    Tensor xe = dead(dead, Tensor.concat(0, rows));
                    Tensor ye = runGpuExpert(exp, ex, xe, c, dead);
                    for (int r = 0; r < m; r++) {
                        int t = tokIdx[start + r];
                        Tensor yr = dead(dead, ye.slice(0, r, r + 1));
                        yr = dead(dead, yr.mul(tokWt[start + r]));
                        byTok[t] = byTok[t] == null ? yr : dead(dead, byTok[t].add(yr));
                    }
                }
            }
            Tensor routed = dead(dead, Tensor.concat(0, byTok));
            return sharedOut == null ? routed : dead(dead, routed.add(sharedOut));
        }
        Tensor routed = null;
        List<Tensor> batchDead = new ArrayList<>();
        int ran = 0;
        for (int ex = 0; ex < e; ex++) {
            int start = offsets[ex];
            int m = offsets[ex + 1] - start;
            if (m == 0) {
                continue;
            }
            float[] idxF = new float[m];
            float[] ws = new float[m];
            for (int r = 0; r < m; r++) {
                idxF[r] = tokIdx[start + r];
                ws[r] = tokWt[start + r];
            }
            Tensor idxT = dead(batchDead, Tensor.of(Shape.of(m), idxF, device));
            Tensor xe = dead(batchDead, h.gather(0, idxT));
            Tensor ye = runGpuExpert(exp, ex, xe, c, batchDead);
            ye = dead(batchDead, ye.mul(dead(batchDead, Tensor.of(Shape.of(m, 1), ws, device))));
            Tensor scattered = dead(batchDead, ye.scatterAdd(0, idxT, n));
            if (routed == null) {
                routed = scattered;
                batchDead.remove(batchDead.size() - 1);
            } else {
                batchDead.add(routed);
                routed = routed.add(scattered);
            }
            if (++ran % 16 == 0) {
                Tensor.evaluate(List.of(routed));
                Tensor.release(batchDead, List.of(routed));
                batchDead.clear();
            }
        }
        if (!batchDead.isEmpty() && routed != null) {
            Tensor.evaluate(List.of(routed));
            Tensor.release(batchDead, List.of(routed));
            batchDead.clear();
        }
        if (routed != null) {
            dead.add(routed);
        }
        return sharedOut == null ? routed : dead(dead, routed.add(sharedOut));
    }

    private Tensor sharedOnDevice(Experts exp, Tensor h, OnDevice w, int d, Config c, List<Tensor> dead) {
        if (exp.shared() == null) {
            return null;
        }
        Dense sh = exp.shared();
        Tensor sAct;
        if (exp.sharedGateUp() != null) {
            Tensor gu = exp.sharedGateUp().apply(h, dead);
            int ff = gu.shape().dim(1) / 2;
            sAct = Hadamard.shared(sh.down().in(), sh.down())
                    ? dead(dead, sh.down().rotation().fusedSwiGlu(gu, ff))
                    : dead(dead, Qwen35Kernels.swiglu(gu, ff));
        } else {
            Tensor sGate = sh.gate().apply(h, dead);
            Tensor sUp = sh.up().apply(h, dead);
            sAct = Hadamard.shared(sh.down().in(), sh.down())
                    ? dead(dead, sh.down().rotation().fused(2, sGate, sUp, null, sh.down().in(), c.eps()))
                    : dead(dead, sGate.activation(ActivationOp.SILU, 0).mul(sUp));
        }
        Tensor sDown = sh.down().apply(sAct, dead);
        Tensor sIn = exp.sharedRotation() == null ? h : dead(dead, exp.sharedRotation().forward(h, d));
        Tensor sScale = dead(dead, sIn.matmul(w.sharedGate()).activation(ActivationOp.SIGMOID, 0));
        return dead(dead, sDown.mul(sScale));
    }

    private static Tensor runGpuExpert(Experts exp, int ex, Tensor xe, Config c, List<Tensor> dead) {
        Tensor act;
        if (exp.gateUp() != null) {
            Tensor gu = exp.gateUp()[ex].apply(xe, dead);
            int ff = gu.shape().dim(1) / 2;
            act = Hadamard.shared(exp.down()[ex].in(), exp.down()[ex])
                    ? dead(dead, exp.down()[ex].rotation().fusedSwiGlu(gu, ff))
                    : dead(dead, Qwen35Kernels.swiglu(gu, ff));
        } else {
            Tensor g = exp.gate()[ex].apply(xe, dead);
            Tensor u = exp.up()[ex].apply(xe, dead);
            act = Hadamard.shared(exp.down()[ex].in(), exp.down()[ex])
                    ? dead(dead, exp.down()[ex].rotation().fused(2, g, u, null, exp.down()[ex].in(), c.eps()))
                    : dead(dead, g.activation(ActivationOp.SILU, 0).mul(u));
        }
        return exp.down()[ex].apply(act, dead);
    }

    /** Hybrid cached-GPU + cold-CPU execution for a CPU-offloaded MoE layer. */
    private Tensor cachedExpertsOnDevice(Experts exp, Tensor h, OnDevice w, int n, Config c,
            HotCache<ExpertKey, CachedExpert> cache, List<Tensor> dead) {
        int d = c.embd();
        int e = c.experts();
        int k = c.expertsUsed();
        float[] hArr = h.toArray();
        float[] logits = exp.router().apply(hArr, n);
        Tensor sharedOut = sharedOnDevice(exp, h, w, d, c, dead);
        if (n == 1) {
            int[] top = new int[k];
            float[] wt = new float[k];
            routeOne(logits, 0, e, k, c.expertScale(), top, wt);
            Tensor near = sharedOut;
            int[] coldIdx = new int[k];
            float[] coldWt = new float[k];
            int coldCount = 0;
            for (int j = 0; j < k; j++) {
                CachedExpert copy = cache.use(new ExpertKey(exp, top[j]), 1);
                if (copy == null) {
                    coldIdx[coldCount] = top[j];
                    coldWt[coldCount] = wt[j];
                    coldCount++;
                    continue;
                }
                Tensor ye = runCachedGpuExpert(copy, h, c, dead);
                ye = dead(dead, ye.mul(wt[j]));
                near = near == null ? ye : dead(dead, near.add(ye));
            }
            if (near != null && coldCount > 0) {
                Tensor.evaluate(List.of(near));
                device.flush();
            }
            if (coldCount == 0) {
                return near;
            }
            float[] routedArr = new float[d];
            Tensor hTensor = Tensor.of(Shape.of(1, d), hArr, Device.cpu());
            for (int j = 0; j < coldCount; j++) {
                float[] y = exp.runOne(coldIdx[j], hArr, hTensor, 1);
                float cw = coldWt[j];
                for (int i = 0; i < d; i++) {
                    routedArr[i] += cw * y[i];
                }
            }
            Tensor routed = dead(dead, Tensor.of(Shape.of(1, d), routedArr, device));
            return near == null ? routed : dead(dead, routed.add(near));
        }
        int[] counts = new int[e];
        int[] chosen = new int[n * k];
        float[] weights = new float[n * k];
        int[] top = new int[k];
        float[] wt = new float[k];
        for (int t = 0; t < n; t++) {
            routeOne(logits, t * e, e, k, c.expertScale(), top, wt);
            for (int j = 0; j < k; j++) {
                int ex = top[j];
                chosen[t * k + j] = ex;
                weights[t * k + j] = wt[j];
                counts[ex]++;
            }
        }
        int[] offsets = new int[e + 1];
        for (int ex = 0; ex < e; ex++) {
            offsets[ex + 1] = offsets[ex] + counts[ex];
        }
        int[] tokIdx = new int[n * k];
        float[] tokWt = new float[n * k];
        int[] pos = offsets.clone();
        for (int t = 0; t < n; t++) {
            for (int j = 0; j < k; j++) {
                int ex = chosen[t * k + j];
                int at = pos[ex]++;
                tokIdx[at] = t;
                tokWt[at] = weights[t * k + j];
            }
        }
        Tensor near = null;
        List<Tensor> batchDead = new ArrayList<>();
        int[] coldExperts = new int[e];
        int coldCount = 0;
        int ranGpu = 0;
        for (int ex = 0; ex < e; ex++) {
            int start = offsets[ex];
            int m = offsets[ex + 1] - start;
            if (m == 0) {
                continue;
            }
            CachedExpert copy = cache.use(new ExpertKey(exp, ex), m);
            if (copy == null) {
                coldExperts[coldCount++] = ex;
                continue;
            }
            float[] idxF = new float[m];
            float[] ws = new float[m];
            for (int r = 0; r < m; r++) {
                idxF[r] = tokIdx[start + r];
                ws[r] = tokWt[start + r];
            }
            Tensor idxT = dead(batchDead, Tensor.of(Shape.of(m), idxF, device));
            Tensor xe = dead(batchDead, h.gather(0, idxT));
            Tensor ye = runCachedGpuExpert(copy, xe, c, batchDead);
            ye = dead(batchDead, ye.mul(dead(batchDead, Tensor.of(Shape.of(m, 1), ws, device))));
            Tensor scattered = dead(batchDead, ye.scatterAdd(0, idxT, n));
            if (near == null) {
                near = scattered;
                batchDead.remove(batchDead.size() - 1);
            } else {
                batchDead.add(near);
                near = near.add(scattered);
            }
            if (++ranGpu % 16 == 0) {
                Tensor.evaluate(List.of(near));
                Tensor.release(batchDead, List.of(near));
                batchDead.clear();
            }
        }
        if (!batchDead.isEmpty() && near != null) {
            Tensor.evaluate(List.of(near));
            Tensor.release(batchDead, List.of(near));
            batchDead.clear();
        }
        if (near != null) {
            dead.add(near);
        }
        Tensor gpuOut = near == null ? sharedOut : sharedOut == null ? near : dead(dead, near.add(sharedOut));
        if (gpuOut != null && coldCount > 0) {
            Tensor.evaluate(List.of(gpuOut));
            device.flush();
        }
        if (coldCount == 0) {
            return gpuOut;
        }
        float[] routedArr = new float[n * d];
        int cc = coldCount;
        float[][] each = new float[cc][];
        if (n <= 8 || cc <= 16) {
            for (int idx = 0; idx < cc; idx++) {
                int ex = coldExperts[idx];
                int start = offsets[ex];
                int m = offsets[ex + 1] - start;
                float[] rows = new float[m * d];
                for (int r = 0; r < m; r++) {
                    System.arraycopy(hArr, tokIdx[start + r] * d, rows, r * d, d);
                }
                each[idx] = exp.runOne(ex, rows, null, m);
            }
        } else {
            IntStream.range(0, cc).parallel().forEach(idx -> {
                int ex = coldExperts[idx];
                int start = offsets[ex];
                int m = offsets[ex + 1] - start;
                float[] rows = new float[m * d];
                for (int r = 0; r < m; r++) {
                    System.arraycopy(hArr, tokIdx[start + r] * d, rows, r * d, d);
                }
                each[idx] = exp.runOne(ex, rows, null, m);
            });
        }
        for (int idx = 0; idx < cc; idx++) {
            int ex = coldExperts[idx];
            int start = offsets[ex];
            int m = offsets[ex + 1] - start;
            float[] y = each[idx];
            for (int r = 0; r < m; r++) {
                float cw = tokWt[start + r];
                int o = tokIdx[start + r] * d;
                int src = r * d;
                for (int i = 0; i < d; i++) {
                    routedArr[o + i] += cw * y[src + i];
                }
            }
        }
        Tensor routed = dead(dead, Tensor.of(Shape.of(n, d), routedArr, device));
        return gpuOut == null ? routed : dead(dead, routed.add(gpuOut));
    }

    private static Tensor runCachedGpuExpert(CachedExpert copy, Tensor xe, Config c, List<Tensor> dead) {
        Tensor act;
        if (copy.gateUp() != null) {
            Tensor gu = copy.gateUp().apply(xe, dead);
            int ff = gu.shape().dim(1) / 2;
            act = Hadamard.shared(copy.down().in(), copy.down())
                    ? dead(dead, copy.down().rotation().fusedSwiGlu(gu, ff))
                    : dead(dead, Qwen35Kernels.swiglu(gu, ff));
        } else {
            Tensor g = copy.gate().apply(xe, dead);
            Tensor u = copy.up().apply(xe, dead);
            act = Hadamard.shared(copy.down().in(), copy.down())
                    ? dead(dead, copy.down().rotation().fused(2, g, u, null, copy.down().in(), c.eps()))
                    : dead(dead, g.activation(ActivationOp.SILU, 0).mul(u));
        }
        return copy.down().apply(act, dead);
    }

    // ---------------------------------------------------------------- dynamic hot expert cache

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

    private record CachedExpert(Proj gate, Proj up, Proj gateUp, Proj down) {
        void release() {
            if (gate != null) {
                gate.w().release();
            }
            if (up != null) {
                up.w().release();
            }
            if (gateUp != null) {
                gateUp.w().release();
            }
            if (down != null) {
                down.w().release();
            }
        }
    }

    private static final java.util.concurrent.ExecutorService EXPERT_COPIER =
            java.util.concurrent.Executors.newFixedThreadPool(
                    Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors() / 8)), r -> {
                        Thread t = new Thread(r, "brainiac-qwen35-expert-copier");
                        t.setDaemon(true);
                        return t;
                    });

    private HotCache<ExpertKey, CachedExpert> expertCache;
    private Device cacheDevice;

    /**
     * Keeps GPU copies of the most used CPU-offloaded experts on {@code target}, up to
     * {@code bytes} of device memory. Preloads experts from the first CPU-offloaded blocks
     * and dynamically swaps in hotter experts across all layers in the background.
     *
     * @param target the device to cache experts on (must match the model's device)
     * @param bytes approximate device memory budget for cached experts; 0 disables caching
     * @return this model
     */
    public Qwen35 cacheExperts(Device target, long bytes) {
        java.util.Objects.requireNonNull(target, "target");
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
        int cpuLayers = 0;
        for (Block b : blocks) {
            if (b.ffn() instanceof Experts exp && exp.expertDevice().equals(Device.cpu())) {
                cpuLayers++;
            }
        }
        long perToken = (long) Math.max(1, cpuLayers) * Math.max(1, config.expertsUsed());
        expertCache = new HotCache<>(bytes,
                key -> expertGpuBytes(key.block(), key.expert()),
                key -> copyExpert(key.block(), key.expert(), target),
                CachedExpert::release,
                32 * perToken, 128 * perToken, Math.max(1, bytes / 8), EXPERT_COPIER);
        cacheDevice = target;
        List<ExpertKey> first = new ArrayList<>();
        for (Block b : blocks) {
            if (b.ffn() instanceof Experts exp && exp.expertDevice().equals(Device.cpu())) {
                for (int x = 0; x < config.experts(); x++) {
                    first.add(new ExpertKey(exp, x));
                }
            }
        }
        expertCache.preload(first);
        return this;
    }

    /** @return human-readable stats for the dynamic expert cache */
    public String expertCacheStats() {
        return expertCache == null ? "no expert cache" : expertCache.toString();
    }

    private long expertGpuBytes(Experts exp, int x) {
        long stored = exp.down()[x].w().bytes();
        if (exp.gateUp() != null) {
            stored += exp.gateUp()[x].w().bytes();
        } else {
            stored += exp.gate()[x].w().bytes() + exp.up()[x].w().bytes();
        }
        return stored * 3 / 2;
    }

    private CachedExpert copyExpert(Experts exp, int x, Device target) {
        String p = exp.prefix();
        Rotations rot = exp.rot();
        boolean joined = gguf.contains(p + "ffn_gate_up_exps.weight");
        Proj gate = null;
        Proj up = null;
        Proj gateUp = null;
        if (joined) {
            gateUp = Proj.of(gguf, gguf.slice(p + "ffn_gate_up_exps.weight", x), target, rot);
            if (gateUp.w().isPacked()) {
                Tensor.prefetchNow(List.of(gateUp.w()));
            }
        } else if (JOIN) {
            Proj gx = Proj.toJoin(gguf, gguf.slice(p + "ffn_gate_exps.weight", x), target, rot);
            Proj ux = Proj.toJoin(gguf, gguf.slice(p + "ffn_up_exps.weight", x), target, rot);
            gateUp = Proj.join(gx, ux);
            if (gateUp != null) {
                if (gateUp.w().isPacked()) {
                    Tensor.prefetchNow(List.of(gateUp.w()));
                }
            } else {
                gate = gx;
                up = ux;
                if (gate.w().isPacked()) {
                    Tensor.prefetchNow(List.of(gate.w()));
                }
                if (up.w().isPacked()) {
                    Tensor.prefetchNow(List.of(up.w()));
                }
            }
        } else {
            gate = Proj.of(gguf, gguf.slice(p + "ffn_gate_exps.weight", x), target, rot);
            up = Proj.of(gguf, gguf.slice(p + "ffn_up_exps.weight", x), target, rot);
            if (gate.w().isPacked()) {
                Tensor.prefetchNow(List.of(gate.w()));
            }
            if (up.w().isPacked()) {
                Tensor.prefetchNow(List.of(up.w()));
            }
        }
        Proj down = Proj.of(gguf, gguf.slice(p + "ffn_down_exps.weight", x), target, rot);
        if (down.w().isPacked()) {
            Tensor.prefetchNow(List.of(down.w()));
        }
        return new CachedExpert(gate, up, gateUp, down);
    }

    /** The cosines and sines of the rotary positions {@code [n, ropeDim / 2]} from {@code position}. */
    private Tensor[] rope(int position, int n) {
        int half = ropeInv.length;
        if (half > 0 && n > 0 && position >= 0 && position + n <= MAX_ROPE_TABLE) {
            RopeTable tbl = ropeTable(position + n);
            Tensor c = tbl.cos.slice(0, position, position + n).reshape(n * half);
            Tensor s = tbl.sin.slice(0, position, position + n).reshape(n * half);
            Tensor.evaluate(List.of(c, s));
            return new Tensor[] {c, s};
        }
        float[] cos = new float[Math.max(1, n * half)];
        float[] sin = new float[cos.length];
        for (int t = 0; t < n; t++) {
            for (int i = 0; i < half; i++) {
                double theta = (position + t) * ropeInv[i];
                cos[t * half + i] = (float) Math.cos(theta);
                sin[t * half + i] = (float) Math.sin(theta);
            }
        }
        return new Tensor[] {Tensor.of(Shape.of(cos.length), cos, device), Tensor.of(Shape.of(sin.length), sin, device)};
    }

    /** Returns an on-device cos/sin table covering at least {@code needed} positions, growing on demand. */
    private RopeTable ropeTable(int needed) {
        RopeTable tbl = ropeTable;
        if (tbl != null && tbl.capacity >= needed) {
            return tbl;
        }
        synchronized (this) {
            tbl = ropeTable;
            if (tbl != null && tbl.capacity >= needed) {
                return tbl;
            }
            int half = ropeInv.length;
            int cap = Math.min(MAX_ROPE_TABLE,
                    Math.max(ROPE_TABLE_CHUNK, ((needed + ROPE_TABLE_CHUNK - 1) / ROPE_TABLE_CHUNK) * ROPE_TABLE_CHUNK));
            if (tbl != null) {
                cap = Math.min(MAX_ROPE_TABLE, Math.max(cap, tbl.capacity * 2));
            }
            float[] cos = new float[cap * half];
            float[] sin = new float[cap * half];
            for (int p = 0; p < cap; p++) {
                int row = p * half;
                for (int i = 0; i < half; i++) {
                    double theta = p * ropeInv[i];
                    cos[row + i] = (float) Math.cos(theta);
                    sin[row + i] = (float) Math.sin(theta);
                }
            }
            Shape shape = Shape.of(cap, half);
            Tensor c = Tensor.of(shape, cos, device);
            Tensor s = Tensor.of(shape, sin, device);
            Tensor.evaluate(List.of(c, s));
            RopeTable built = new RopeTable(cap, c, s);
            ropeTable = built;
            return built;
        }
    }

    /** RMSNorm over the rows, in one kernel where the device has it. */
    private static Tensor rmsNorm(Tensor x, Tensor w, float eps) {
        if (x.hasRmsNorm()) {
            return x.rmsNorm(w, eps);
        }
        return x.div(x.square().mean(-1, true).add(eps).sqrt()).mul(w);
    }

    /**
     * Passes over more tokens than this leave their delta nets' states in buffers of their own
     * (see {@link RecurrentOnDevice#compact}): reading a long prompt kept every token's
     * convolution outputs and reads alive with them, 2 GB at an agent step's peak.
     */
    private static final int COMPACT_AFTER = 16;

    /** {@code t}, noted as released after the block. */
    private static Tensor dead(List<Tensor> dead, Tensor t) {
        dead.add(t);
        return t;
    }

    private static Tensor vector(float[] v, Device device) {
        return v == null ? null : Tensor.of(Shape.of(v.length), v, device);
    }

    // ---------------------------------------------------------------- drafting

    @Override
    public boolean drafts() {
        return mtp != null;
    }

    @Override
    public State draftingState() {
        if (mtp == null) {
            throw new UnsupportedOperationException("this model has no multi-token-prediction block on the device");
        }
        Cache c = new Cache(config, 1, kvSpec());
        c.rows[0].drafting = true;
        return c;
    }

    @Override
    public float[] draftStart(State state, int[] tokens) {
        return draftStart(state, tokens, false);
    }

    @Override
    public int draftStartBest(State state, int[] tokens) {
        return (int) draftStart(state, tokens, true)[0];
    }

    private float[] draftStart(State state, int[] tokens, boolean best) {
        Row row = draftRow(state);
        if (row.hidden.isEmpty()) {
            throw new IllegalStateException("the model computed no state since the last draft");
        }
        int total = 0;
        for (Tensor t : row.hidden) {
            total += t.shape().dim(0);
        }
        if (total != tokens.length) {
            throw new IllegalArgumentException(tokens.length + " tokens for " + total + " states");
        }
        row.mtpCache.cut(row.mtpLength);
        int at = row.hiddenStart;
        int offset = 0;
        float[] logits = null;
        // process stored hidden chunks incrementally (capped at DEVICE_CHUNK) so long prompts
        // never materialize a full-prompt concatenation in VRAM
        for (int i = 0; i < row.hidden.size(); i++) {
            Tensor chunk = row.hidden.get(i);
            int rows = chunk.shape().dim(0);
            for (int from = 0; from < rows; from += DEVICE_CHUNK) {
                int to = Math.min(rows, from + DEVICE_CHUNK);
                int len = to - from;
                boolean lastChunk = offset + len == tokens.length;
                Tensor part = from == 0 && to == rows ? chunk : chunk.slice(0, from, to);
                int[] partTokens = Arrays.copyOfRange(tokens, offset, offset + len);
                logits = mtp.forward(this, row, part, partTokens, at + offset, best, lastChunk);
                if (part != chunk) {
                    part.release();
                }
                offset += len;
            }
            chunk.release();
        }
        row.hidden.clear();
        row.mtpLength = row.mtpCache.length();
        row.mtpNext = at + tokens.length;
        return logits;
    }

    @Override
    public float[] draftNext(State state, int token) {
        return draftNext(state, token, false);
    }

    @Override
    public int draftNextBest(State state, int token) {
        return (int) draftNext(state, token, true)[0];
    }

    private float[] draftNext(State state, int token, boolean best) {
        Row row = draftRow(state);
        float[] logits = mtp.forward(this, row, row.mtpHidden, new int[] {token}, row.mtpNext, best, true);
        row.mtpNext++;
        return logits;
    }

    @Override
    public void draftRewind(State state) {
        Row row = draftRow(state);
        row.mtpCache.cut(row.mtpLength);
    }

    private Row draftRow(State state) {
        Row row = ((Cache) state).rows[0];
        if (!row.drafting || mtp == null) {
            throw new IllegalArgumentException("not a drafting state of this model");
        }
        return row;
    }

    /**
     * The multi-token-prediction block (llama.cpp's graph_mtp for qwen35): the normalized
     * embedding of a token and the normalized final state before it, joined and projected,
     * go through one full-attention block with its own cache; its normalized output is both
     * the next draft step's state and, through the model's output layer, the guess.
     */
    private record Mtp(Proj eh, Tensor enorm, Tensor hnorm, Tensor headNorm, Attention attention, Dense ffn,
            OnDevice w) {

        static Mtp load(Gguf g, Config c, Device device, Rotations rot, Proj output) {
            String p = "blk." + c.layers() + ".";
            String headNorm = g.contains(p + "nextn.shared_head_norm.weight") ? p + "nextn.shared_head_norm.weight"
                    : "output_norm.weight";
            if (g.contains(p + "nextn.shared_head_head.weight") || g.contains(p + "nextn.embed_tokens.weight")) {
                throw new IllegalArgumentException("a draft block with its own output layer or embeddings is not supported");
            }
            Attention at = Attention.load(g, c, p, device, rot);
            Dense ffn = new Dense(Proj.of(g, p + "ffn_gate.weight", device, rot),
                    Proj.of(g, p + "ffn_up.weight", device, rot), Proj.of(g, p + "ffn_down.weight", device, rot));
            OnDevice w = new OnDevice(vector(floats(g, p + "attn_norm.weight"), device),
                    vector(floats(g, p + "post_attention_norm.weight"), device), null, null, null, null,
                    vector(at.qNorm(), device), vector(at.kNorm(), device));
            return new Mtp(Proj.of(g, p + "nextn.eh_proj.weight", device, rot),
                    vector(floats(g, p + "nextn.enorm.weight"), device), vector(floats(g, p + "nextn.hnorm.weight"), device),
                    vector(floats(g, headNorm), device), at, ffn, w);
        }

        /**
         * Reads pairs of states {@code h} and the tokens after them from position {@code at};
         * when {@code wantOutput}, returns the guess after the last (its logits, or with
         * {@code best} only the best token's index) and saves {@code row.mtpHidden}.
         */
        float[] forward(Qwen35 model, Row row, Tensor h, int[] tokens, int at, boolean best, boolean wantOutput) {
            Config c = model.config;
            Device device = model.device;
            int m = tokens.length;
            List<Tensor> dead = new ArrayList<>();
            Tensor e = dead(dead, Tensor.of(Shape.of(m, c.embd()), model.embedded(tokens), device));
            Tensor joined = dead(dead, Tensor.concat(1, dead(dead, rmsNorm(e, enorm, c.eps())),
                    dead(dead, rmsNorm(h, hnorm, c.eps()))));
            Tensor x = eh.apply(joined, dead);
            Tensor[] rope = model.rope(at + MTP_SHIFT, m);
            dead.addAll(List.of(rope));
            Tensor y = attention.forward(dead(dead, rmsNorm(x, w.attnNorm(), c.eps())), m, row.mtpCache, rope, w, c,
                    false, dead);
            if (!wantOutput) {
                Tensor.evaluate(List.of(y));
                Tensor.release(dead, List.of(h));
                return null;
            }
            x = dead(dead, x.add(y));
            Tensor hh = dead(dead, rmsNorm(x, w.postNorm(), c.eps()));
            Tensor gate = ffn.gate().apply(hh, dead);
            Tensor act = dead(dead, gate.activation(ActivationOp.SILU, 0).mul(ffn.up().apply(hh, dead)));
            Tensor out = x.add(ffn.down().apply(act, dead));
            dead.add(out);
            Tensor last = m == 1 ? out : dead(dead, out.slice(0, m - 1, m));
            Tensor normed = rmsNorm(last, headNorm, c.eps());
            Tensor all = model.output.apply(normed, dead);
            float[] logits;
            if (best) {
                // only the best token's index back to the host, not the whole vocabulary's logits
                Tensor index = all.argmax(-1);
                logits = index.toArray();
                dead.add(all);
                dead.add(index);
            } else {
                logits = all.toArray();
            }
            if (row.mtpHidden != null) {
                row.mtpHidden.release();
            }
            // the next draft step's state: the normalized output, or (for comparing) the output before the norm
            Tensor next = MTP_CHAIN_RAW ? last.copy() : normed;
            Tensor.evaluate(List.of(next));
            row.mtpHidden = next;
            if (MTP_CHAIN_RAW) {
                dead.add(normed);
            }
            Tensor.release(dead, List.of(next, h));
            return logits;
        }
    }

    /** A block's norms and small weights on the device. */
    private record OnDevice(Tensor attnNorm, Tensor postNorm, Tensor conv, Tensor dtBias, Tensor a, Tensor norm,
            Tensor qNorm, Tensor kNorm, Tensor gateUp, Tensor sharedGate) {

        OnDevice(Tensor attnNorm, Tensor postNorm, Tensor conv, Tensor dtBias, Tensor a, Tensor norm, Tensor qNorm,
                Tensor kNorm) {
            this(attnNorm, postNorm, conv, dtBias, a, norm, qNorm, kNorm, null, null);
        }

        static OnDevice of(Block b, Device device) {
            DeltaNet dn = b.delta();
            Attention at = b.attention();
            Tensor sharedGate = null;
            if (b.ffn() instanceof Experts exp && exp.sharedGate() != null) {
                float[] sg = exp.sharedGate();
                sharedGate = Tensor.of(Shape.of(sg.length, 1), sg, device);
            }
            return new OnDevice(vector(b.attnNorm(), device), vector(b.postNorm(), device),
                    dn == null ? null : vector(dn.conv(), device), dn == null ? null : vector(dn.dtBias(), device),
                    dn == null ? null : vector(dn.a(), device), dn == null ? null : vector(dn.norm(), device),
                    at == null ? null : vector(at.qNorm(), device), at == null ? null : vector(at.kNorm(), device),
                    gateUp(b.ffn()), sharedGate);
        }

        /**
         * A dense FFN's gate and up as one product {@code [d, 2F]} (one product of twice the
         * columns keeps more of the GPU busy than two), when both are packed alike, their inputs
         * rotated alike and the SwiGLU after them rotated with the down projection, on a GPU;
         * else null. (On the CPU, joining some packed formats rounds their scales again.)
         */
        private static Tensor gateUp(Ffn ffn) {
            if (!GATE_UP || !(ffn instanceof Dense f) || f.gate().device().kind() == Device.Kind.CPU
                    || f.gate().rotation() == null
                    || !Hadamard.shared(f.gate().in(), f.gate(), f.up()) || f.down().rotation() == null
                    || !Hadamard.shared(f.down().in(), f.down())) {
                return null;
            }
            Tensor joined = Tensor.concatPacked(f.gate().w(), f.up().w());
            if (joined != null) {
                // only the pass on the device reads them, and it reads the joined product
                f.gate().w().release();
                f.up().w().release();
            }
            return joined;
        }
    }

    /**
     * Whether dense FFNs read gate and up in one product ({@code -Dbrainiac.llm.gateUp=true}). Off:
     * in a 27B ternary model on an RX 9070 XT the joined product (34816 columns) took 11% longer
     * than the two apart, which run side by side in more work groups.
     */
    private static final boolean GATE_UP = "true".equals(System.getProperty("brainiac.llm.gateUp"));

    /** Whether products of one input are joined into one on a GPU (see {@link Proj#join}). */
    private static final boolean JOIN = !"false".equals(System.getProperty("brainiac.llm.join"));

    @Override
    public void close() {
        if (expertCache != null) {
            expertCache.clear();
            expertCache = null;
        }
        gguf.close();
    }

    @Override
    public String toString() {
        int linear = 0;
        for (boolean r : config.recurrent()) {
            linear += r ? 1 : 0;
        }
        String down = config.experts() > 0 ? "blk.0.ffn_down_exps.weight" : "blk.0.ffn_down.weight";
        String split = "";
        if (config.experts() > 0 && device.kind() == Device.Kind.GPU) {
            int gpuExp = 0;
            for (Block b : blocks) {
                if (b.ffn() instanceof Experts exp && !exp.expertDevice().equals(Device.cpu())) {
                    gpuExp++;
                }
            }
            split = ", " + gpuExp + "/" + config.layers() + " expert layers on GPU";
        }
        return "Qwen35[" + config.layers() + " blocks (" + linear + " delta net), width " + config.embd()
                + (config.experts() > 0 ? ", " + config.expertsUsed() + " of " + config.experts() + " experts" : "")
                + split + ", " + gguf.format(down) + "]";
    }

    // ---------------------------------------------------------------- loading

    private static Config config(Gguf g) {
        Map<String, Object> m = g.metadata();
        String a = g.architecture() + ".";
        int all = num(m, a + "block_count");
        int layers = all - (m.containsKey(a + "nextn_predict_layers") ? num(m, a + "nextn_predict_layers") : 0);
        int embd = num(m, a + "embedding_length");
        int heads = num(m, a + "attention.head_count");
        int kvHeads = m.containsKey(a + "attention.head_count_kv") ? num(m, a + "attention.head_count_kv") : heads;
        int headDim = m.containsKey(a + "attention.key_length") ? num(m, a + "attention.key_length") : embd / heads;
        int ropeDim = m.containsKey(a + "rope.dimension_count") ? num(m, a + "rope.dimension_count") : headDim;
        double base = m.containsKey(a + "rope.freq_base") ? ((Number) m.get(a + "rope.freq_base")).doubleValue() : 1e7;
        float eps = ((Number) m.get(a + "attention.layer_norm_rms_epsilon")).floatValue();
        int keyHeads = num(m, a + "ssm.group_count");
        int keyDim = num(m, a + "ssm.state_size");
        int valueHeads = num(m, a + "ssm.time_step_rank");
        int valueDim = num(m, a + "ssm.inner_size") / valueHeads;
        boolean[] recurrent = new boolean[layers];
        Object listed = m.get(a + "attention.recurrent_layers");
        if (listed instanceof List<?> list) {
            for (int i = 0; i < layers; i++) {
                Object v = list.get(i);
                recurrent[i] = v instanceof Boolean bool ? bool : ((Number) v).intValue() != 0;
            }
        } else {
            int interval = m.containsKey(a + "full_attention_interval") ? num(m, a + "full_attention_interval") : 4;
            for (int i = 0; i < layers; i++) {
                recurrent[i] = (i + 1) % interval != 0;
            }
        }
        int vocab = g.shape("token_embd.weight").dim(0);
        int experts = m.containsKey(a + "expert_count") ? num(m, a + "expert_count") : 0;
        int used = experts > 0 ? num(m, a + "expert_used_count") : 0;
        float scale = m.get(a + "expert_weights_scale") instanceof Number f ? f.floatValue() : 0;
        int ffn = m.containsKey(a + "feed_forward_length") ? num(m, a + "feed_forward_length") : 0;
        return new Config(layers, embd, ffn, heads, kvHeads, headDim, ropeDim, base, eps,
                num(m, a + "ssm.conv_kernel"), keyHeads, keyDim, valueHeads, valueDim, recurrent, vocab, experts, used,
                scale);
    }

    private static int num(Map<String, Object> m, String key) {
        Object v = m.get(key);
        if (v instanceof List<?> list) {
            v = list.get(0);   // per-layer arrays: dense models repeat one value
        }
        if (!(v instanceof Number num)) {
            throw new IllegalArgumentException("missing " + key);
        }
        return num.intValue();
    }

    /** A weight as {@code [in, out]} on {@code device}: in place over the file on the CPU. */
    private static Tensor weight(Gguf g, String name, Device device) {
        return weight(g, name, device, false);
    }

    /** As {@link #weight(Gguf, String, Device)}; {@code later}: a GPU uploads it on first use, as one to be joined. */
    private static Tensor weight(Gguf g, String name, Device device, boolean later) {
        if (device.equals(Device.cpu())) {
            return g.blocks(name);
        }
        if (g.packable(name)) {
            return g.packedTransposed(name, device, null, later);
        }
        return g.tensor(name, device, DType.FLOAT32).transpose();
    }

    private static float[] floats(Gguf g, String name) {
        return g.tensor(name, Device.cpu(), DType.FLOAT32).toArray();
    }

    // ---------------------------------------------------------------- the Hadamard rotation

    /**
     * PrismML's folded rotation ({@code prism.hadamard.*}, llama.cpp's load_hparams_hadamard):
     * a folded weight is {@code W D H}, the signs {@code D} and the normalized Sylvester
     * Hadamard matrix {@code H} (in blocks along the input) folded in, so its input becomes
     * {@code H (D x)}; a folded embedding table's rows come back as {@code D (H z)}.
     */
    private record Rotations(int block, Map<Integer, float[]> signs, Set<String> weights, Set<String> inverses,
            boolean grouped, Config config, Memo memo) {

        static Rotations of(Gguf g, Config c) {
            Map<String, Object> m = g.metadata();
            if (!m.containsKey("prism.hadamard.version")) {
                return new Rotations(0, Map.of(), Set.of(), Set.of(), false, c, new Memo());
            }
            int version = ((Number) m.get("prism.hadamard.version")).intValue();
            if (version != 1 && version != 2) {
                throw new IllegalArgumentException("unsupported prism.hadamard.version " + version);
            }
            String transform = String.valueOf(m.get("prism.hadamard.transform"));
            if (!transform.equals("normalized-sylvester-walsh-hadamard")) {
                throw new IllegalArgumentException("unsupported prism.hadamard.transform " + transform);
            }
            String axis = String.valueOf(m.get("prism.hadamard.axis"));
            if (!axis.equals("input-last-dimension")) {
                throw new IllegalArgumentException("unsupported prism.hadamard.axis " + axis);
            }
            int block = ((Number) m.get("prism.hadamard.block_size")).intValue();
            Map<Integer, float[]> signs = new HashMap<>();
            if ("explicit".equals(String.valueOf(m.get("prism.hadamard.sign_mode")))) {
                List<?> widths = (List<?>) m.get("prism.hadamard.sign_widths");
                List<?> values = (List<?>) m.get("prism.hadamard.sign_values");
                int off = 0;
                for (Object w : widths) {
                    int width = ((Number) w).intValue();
                    float[] s = new float[width];
                    for (int i = 0; i < width; i++) {
                        s[i] = ((Number) values.get(off + i)).floatValue();
                    }
                    signs.put(width, s);
                    off += width;
                }
            }
            Set<String> weights = new HashSet<>();
            for (Object w : (List<?>) m.get("prism.hadamard.weight_names")) {
                weights.add(String.valueOf(w));
            }
            Set<String> inverses = new HashSet<>();
            if (m.get("prism.hadamard.inverse_weight_names") instanceof List<?> list) {
                for (Object w : list) {
                    inverses.add(String.valueOf(w));
                }
            }
            if (Boolean.TRUE.equals(m.get("prism.hadamard.tied_output"))) {
                weights.add("token_embd.weight");   // the tied output reads the latent embedding
            }
            boolean grouped = Boolean.TRUE.equals(m.get("prism.hadamard.gdn_v_grouped"));
            return new Rotations(block, signs, weights, inverses, grouped, c, new Memo());
        }

        /** The transform of a weight's input, or null if it has none. */
        Hadamard forward(String name) {
            int slice = name.indexOf('[');   // one expert of a stack is rotated as its stack is
            if (!weights.contains(slice < 0 ? name : name.substring(0, slice))) {
                return null;
            }
            return make(name);
        }

        /** The transform of a table's looked-up rows, or null if it has none. */
        Hadamard inverse(String name) {
            if (!inverses.contains(name)) {
                return null;
            }
            return make(name);
        }

        private Hadamard make(String name) {
            int width = name.equals("token_embd.weight") || name.equals("output.weight") ? config.embd() : -1;
            return new Hadamard(block, width < 0 ? null : signs.get(width), signs,
                    grouped && name.contains(".ssm_out."),
                    config, memo);
        }
    }

    /** The rotations' signs on the device and the last rotation done, shared by a model's weights. */
    private static final class Memo {
        final Map<float[], Tensor> onDevice = new java.util.IdentityHashMap<>();
        final Map<Integer, float[]> ones = new HashMap<>();
        Tensor in;
        Tensor out;
        float[] signs;
        boolean permute;
    }

    /** One weight's rotation; the signs are found by the input width when not known up front. */
    private static final class Hadamard {
        private final int block;
        private final float[] fixedSigns;
        private final Map<Integer, float[]> signs;
        private final boolean permute;
        private final Config config;

        private final Memo memo;

        Hadamard(int block, float[] fixedSigns, Map<Integer, float[]> signs, boolean permute, Config config,
                Memo memo) {
            this.memo = memo;
            this.block = block;
            this.fixedSigns = fixedSigns;
            this.signs = signs;
            this.permute = permute;
            this.config = config;
        }

        private float[] signs(int width) {
            if (fixedSigns != null && fixedSigns.length == width) {
                return fixedSigns;
            }
            if (signs.isEmpty()) {
                return null;
            }
            float[] s = signs.get(width);
            if (s == null) {
                throw new IllegalStateException("prism.hadamard has no sign vector for width " + width);
            }
            return s;
        }

        /** {@code H (D P x)} for each of {@code rows} rows of {@code width}, in place. */
        void forward(float[] x, int rows, int width) {
            float[] s = signs(width);
            for (int r = 0; r < rows; r++) {
                int o = r * width;
                if (permute) {
                    tiledToGrouped(x, o, width);
                }
                if (s != null) {
                    for (int i = 0; i < width; i++) {
                        x[o + i] *= s[i];
                    }
                }
                for (int b = 0; b < width; b += block) {
                    wht(x, o + b, block);
                }
            }
        }

        /**
         * {@code H (D P x)} of the rows of {@code x} on its device; the projections of one input
         * by the same signs (a block's query, key, value and gates) share one rotation of it.
         */
        Tensor forward(Tensor x, int width) {
            float[] v = signs(width);
            synchronized (memo) {
                if (v == null) {
                    v = memo.ones.computeIfAbsent(width, wd -> {
                        float[] ones = new float[wd];
                        Arrays.fill(ones, 1);
                        return ones;
                    });
                }
                if (memo.in == x && memo.signs == v && memo.permute == permute) {
                    return memo.out;
                }
                float[] key = v;
                Tensor s = memo.onDevice.computeIfAbsent(v, a -> Tensor.of(Shape.of(key.length), key, x.device()));
                int nk = permute ? config.keyHeads() : 0;
                memo.out = Qwen35Kernels.rotate(x, s, width, block, nk, permute ? config.valueHeads() / nk : 1);
                memo.in = x;
                memo.signs = v;
                memo.permute = permute;
                return memo.out;
            }
        }

        /**
         * Whether these projections of one input all rotate it in the same way, by a block
         * that {@link Qwen35Kernels#ROTATE_FUSED} transforms, with no permutation.
         */
        static boolean shared(int width, Proj... ps) {
            Hadamard first = ps[0].rotation();
            if (first == null || first.permute || first.block > Qwen35Kernels.LARGEST_BLOCK
                    || Integer.bitCount(first.block) != 1 || width % first.block != 0) {
                return false;
            }
            float[] s = first.signs(width);
            for (Proj p : ps) {
                Hadamard h = p.rotation();
                if (h == null || h.permute || h.block != first.block || h.signs(width) != s || h.memo != first.memo) {
                    return false;
                }
            }
            return true;
        }

        /**
         * RMSNorm (mode 1, {@code norm}) or SwiGLU (mode 2, {@code up}) of {@code x} and this
         * rotation in one kernel; the result counts as its own rotation, so the projections
         * {@link #shared} found take it as it is.
         */
        Tensor fused(int mode, Tensor x, Tensor up, Tensor norm, int width, float eps) {
            return fused(width, s -> Qwen35Kernels.rotateFused(mode, x, up, norm, s, width, block, eps), x.device());
        }

        /** As {@link #fused} for SwiGLU of gate and up side by side in one product {@code [n, 2 width]}. */
        Tensor fusedSwiGlu(Tensor gateUp, int width) {
            return fused(width, s -> Qwen35Kernels.rotateSwiGlu(gateUp, s, width, block), gateUp.device());
        }

        private Tensor fused(int width, java.util.function.Function<Tensor, Tensor> kernel, Device device) {
            float[] v = signs(width);
            synchronized (memo) {
                if (v == null) {
                    v = memo.ones.computeIfAbsent(width, wd -> {
                        float[] ones = new float[wd];
                        Arrays.fill(ones, 1);
                        return ones;
                    });
                }
                float[] key = v;
                Tensor s = memo.onDevice.computeIfAbsent(v, a -> Tensor.of(Shape.of(key.length), key, device));
                Tensor out = kernel.apply(s);
                memo.in = out;
                memo.out = out;
                memo.signs = v;
                memo.permute = false;
                return out;
            }
        }

        /** {@code D (H z)} of one looked-up row, in place. */
        void inverse(float[] z) {
            for (int b = 0; b < z.length; b += block) {
                wht(z, b, block);
            }
            float[] s = signs(z.length);
            if (s != null) {
                for (int i = 0; i < z.length; i++) {
                    z[i] *= s[i];
                }
            }
        }

        /**
         * The value heads of a delta net's output from llama.cpp's tiled order {@code [hd, nk,
         * rep]} to the grouped order {@code [hd, rep, nk]} the rotation was folded in.
         */
        private void tiledToGrouped(float[] x, int o, int width) {
            int nk = config.keyHeads();
            int rep = config.valueHeads() / nk;
            int hd = width / config.valueHeads();
            float[] y = new float[width];
            for (int c = 0; c < rep; c++) {
                for (int b = 0; b < nk; b++) {
                    System.arraycopy(x, o + hd * (b + nk * c), y, hd * (c + rep * b), hd);
                }
            }
            System.arraycopy(y, 0, x, o, width);
        }

        /** The normalized Walsh-Hadamard transform (Sylvester order) of {@code x[o, o + n)}. */
        static void wht(float[] x, int o, int n) {
            for (int h = 1; h < n; h <<= 1) {
                for (int i = 0; i < n; i += h << 1) {
                    for (int j = i; j < i + h; j++) {
                        float a = x[o + j];
                        float b = x[o + j + h];
                        x[o + j] = a + b;
                        x[o + j + h] = a - b;
                    }
                }
            }
            float scale = (float) (1 / Math.sqrt(n));
            for (int i = 0; i < n; i++) {
                x[o + i] *= scale;
            }
        }
    }

    // ---------------------------------------------------------------- products

    /** A projection {@code x W}: {@code x} on the host, the product on the model's device. */
    private record Proj(Tensor w, Hadamard rotation, int in, int out, Device device) {

        static Proj of(Gguf g, String name, Device device, Rotations rot) {
            return of(g, name, device, rot, false);
        }

        /** As {@link #of(Gguf, String, Device, Rotations)} for a product to be {@linkplain #join joined}: not uploaded yet. */
        static Proj toJoin(Gguf g, String name, Device device, Rotations rot) {
            return of(g, name, device, rot, JOIN);
        }

        /** As {@link #toJoin} for a dense FFN's gate or up, joined only with {@link #GATE_UP}. */
        static Proj toJoinGateUp(Gguf g, String name, Device device, Rotations rot) {
            return of(g, name, device, rot, GATE_UP);
        }

        private static Proj of(Gguf g, String name, Device device, Rotations rot, boolean later) {
            Shape s = g.shape(name);
            return new Proj(weight(g, name, device, later), rot.forward(name), s.dim(1), s.dim(0), device);
        }

        float[] apply(float[] x, int rows) {
            float[] in = x;
            if (rotation != null) {
                in = x.clone();
                rotation.forward(in, rows, this.in);
            }
            return Tensor.of(Shape.of(rows, this.in), in, device).matmul(w).toArray();
        }

        /**
         * Products of one input as one product, side by side ({@code [in, sum of out]}): on a GPU
         * one product of more columns keeps more of it busy, in one dispatch instead of several.
         * Null when they are not packed alike, their inputs are not rotated alike, or on the CPU
         * ({@code -Dbrainiac.llm.join=false}: never). The parts are given back to the device.
         */
        static Proj join(Proj... ps) {
            return join(false, ps);
        }

        static Proj join(boolean later, Proj... ps) {
            Device device = ps[0].device();
            boolean plain = Arrays.stream(ps).allMatch(p -> p.rotation() == null);
            if (!JOIN || device.kind() == Device.Kind.CPU || !(plain || Hadamard.shared(ps[0].in(), ps))) {
                return null;
            }
            Tensor[] ws = new Tensor[ps.length];
            int out = 0;
            for (int i = 0; i < ps.length; i++) {
                if (ps[i].in() != ps[0].in()) {
                    return null;
                }
                ws[i] = ps[i].w();
                out += ps[i].out();
            }
            Tensor joined = Tensor.concatPacked(later, ws);
            if (joined == null) {
                return null;
            }
            for (Tensor w : ws) {
                w.release();
            }
            return new Proj(joined, ps[0].rotation(), ps[0].in(), out, device);
        }

        /** {@code x W} of rows on the device, left there; what it made is noted in {@code dead}. */
        Tensor apply(Tensor x, List<Tensor> dead) {
            Tensor in = x;
            if (rotation != null) {
                in = dead(dead, rotation.forward(x, this.in));
            }
            return dead(dead, in.matmul(w));
        }
    }

    // ---------------------------------------------------------------- blocks

    private record Block(float[] attnNorm, float[] postNorm, Ffn ffn, Attention attention, DeltaNet delta) {

        static Block load(Gguf g, Config c, int i, Device device, Device expertDevice, Rotations rot) {
            String p = "blk." + i + ".";
            Attention attention = null;
            DeltaNet delta = null;
            if (c.recurrent()[i]) {
                delta = DeltaNet.load(g, c, p, device, rot);
            } else {
                attention = Attention.load(g, c, p, device, rot);
            }
            Ffn ffn = c.experts() > 0 ? Experts.load(g, c, p, device, expertDevice, rot)
                    : new Dense(Proj.toJoinGateUp(g, p + "ffn_gate.weight", device, rot),
                            Proj.toJoinGateUp(g, p + "ffn_up.weight", device, rot),
                            Proj.of(g, p + "ffn_down.weight", device, rot));
            return new Block(floats(g, p + "attn_norm.weight"), floats(g, p + "post_attention_norm.weight"), ffn,
                    attention, delta);
        }

        void forward(float[] x, int n, Row row, int layer, Config c) {
            int d = c.embd();
            float[] h = x.clone();
            for (int t = 0; t < n; t++) {
                rmsNorm(h, t * d, d, attnNorm, c.eps());
            }
            float[] y = delta != null ? delta.forward(h, n, row.delta(layer, c), c)
                    : attention.forward(h, n, row.attention(layer), row.position, c);
            for (int i = 0; i < x.length; i++) {
                x[i] += y[i];
            }
            h = x.clone();
            for (int t = 0; t < n; t++) {
                rmsNorm(h, t * d, d, postNorm, c.eps());
            }
            float[] f = ffn.apply(h, n, c);
            for (int i = 0; i < x.length; i++) {
                x[i] += f[i];
            }
        }
    }

    /** A block's feed-forward network on {@code n} normalized rows. */
    private interface Ffn {
        float[] apply(float[] h, int n, Config c);
    }

    /** SwiGLU: {@code down(silu(gate x) * up x)}. */
    private record Dense(Proj gate, Proj up, Proj down) implements Ffn {

        @Override
        public float[] apply(float[] h, int n, Config c) {
            return down.apply(swiglu(gate.apply(h, n), up.apply(h, n)), n);
        }
    }

    private static float[] swiglu(float[] gate, float[] up) {
        if (gate.length < 1 << 16) {
            for (int i = 0; i < gate.length; i++) {
                gate[i] = silu(gate[i]) * up[i];
            }
            return gate;
        }
        IntStream.range(0, Math.ceilDiv(gate.length, 1 << 14)).parallel().forEach(p -> {
            for (int i = p << 14; i < Math.min(gate.length, (p + 1) << 14); i++) {
                gate[i] = silu(gate[i]) * up[i];
            }
        });
        return gate;
    }

    private static float[] swigluInterleaved(float[] gu, int m, int ff) {
        float[] act = new float[m * ff];
        for (int r = 0; r < m; r++) {
            int src = r * 2 * ff;
            int dst = r * ff;
            for (int i = 0; i < ff; i++) {
                float g = gu[src + i];
                act[dst + i] = silu(g) * gu[src + ff + i];
            }
        }
        return act;
    }

    /** Softmax + top-k expert selection for one token's logits starting at {@code base}. */
    private static void routeOne(float[] logits, int base, int e, int k, float scale, int[] top, float[] wt) {
        float max = Float.NEGATIVE_INFINITY;
        for (int x = 0; x < e; x++) {
            float v = logits[base + x];
            if (v > max) {
                max = v;
            }
        }
        float[] p = new float[e];
        float sum = 0;
        for (int x = 0; x < e; x++) {
            float v = (float) Math.exp(logits[base + x] - max);
            p[x] = v;
            sum += v;
        }
        boolean[] taken = new boolean[e];
        float chosen = 0;
        for (int j = 0; j < k; j++) {
            int best = -1;
            float bestP = -1;
            for (int x = 0; x < e; x++) {
                if (!taken[x] && p[x] > bestP) {
                    best = x;
                    bestP = p[x];
                }
            }
            taken[best] = true;
            top[j] = best;
            chosen += bestP / sum;
        }
        chosen = Math.max(chosen, 6.103515625e-5f);
        float inv = (scale != 0 ? scale : 1f) / (sum * chosen);
        for (int j = 0; j < k; j++) {
            wt[j] = p[top[j]] * inv;
        }
    }

    /**
     * A mixture of SwiGLU experts (llama.cpp's build_moe_ffn for qwen35moe): a softmax over the
     * router's logits picks the top {@code expertsUsed}, whose weights are renormalized to sum
     * to one (and scaled by {@code expert_weights_scale} when set); a shared expert, gated per
     * token by {@code sigmoid(x . gate_inp_shexp)}, adds to every token.
     */
    private record Experts(Proj router, Proj[] gate, Proj[] up, Proj[] gateUp, Proj[] down, Proj stackedGateUp,
            Proj stackedDown, Dense shared, Proj sharedGateUp, float[] sharedGate, Hadamard sharedRotation,
            Device expertDevice, String prefix, Rotations rot) implements Ffn {

        /** Whether GPU-resident experts are stacked into one packed tensor per layer for zero-sync dispatch. */
        private static final boolean STACK_EXPERTS = !"false".equals(System.getProperty("brainiac.llm.stackExperts"));

        static Experts load(Gguf g, Config c, String p, Device device, Device expertDevice, Rotations rot) {
            int e = c.experts();
            boolean joined = g.contains(p + "ffn_gate_up_exps.weight");
            boolean gpuExp = expertDevice.kind() == Device.Kind.GPU;
            Proj[] gate = null;
            Proj[] up = null;
            Proj[] gateUp = null;
            Proj[] down = null;
            Proj stackedGateUp = null;
            Proj stackedDown = null;
            // Try stacking all GPU experts of this layer into two contiguous packed tensors (gateUp + down)
            // when the device supports zero-sync indexed packed matmul (e.g. Vulkan).
            boolean tryStack = STACK_EXPERTS && gpuExp && JOIN && e > 1 && e <= 1024 && c.expertsUsed() <= 32
                    && (joined ? g.packable(g.slice(p + "ffn_gate_up_exps.weight", 0))
                            : g.packable(g.slice(p + "ffn_gate_exps.weight", 0))
                                    && g.packable(g.slice(p + "ffn_up_exps.weight", 0)))
                    && g.packable(g.slice(p + "ffn_down_exps.weight", 0));
            if (tryStack) {
                Proj gu0 = joined ? Proj.toJoin(g, g.slice(p + "ffn_gate_up_exps.weight", 0), expertDevice, rot)
                        : Proj.join(true, Proj.toJoin(g, g.slice(p + "ffn_gate_exps.weight", 0), expertDevice, rot),
                                Proj.toJoin(g, g.slice(p + "ffn_up_exps.weight", 0), expertDevice, rot));
                if (gu0 != null && gu0.w().hasMatmulPackedIndexed()
                        && (long) e * gu0.in() * gu0.out() <= (1L << 30)) {
                    Tensor[] guParts = new Tensor[e];
                    guParts[0] = gu0.w();
                    List<java.util.concurrent.CompletableFuture<Void>> guTasks = new ArrayList<>(e - 1);
                    for (int x = 1; x < e; x++) {
                        int idx = x;
                        guTasks.add(java.util.concurrent.CompletableFuture.runAsync(() -> {
                            Proj gux = joined
                                    ? Proj.toJoin(g, g.slice(p + "ffn_gate_up_exps.weight", idx), expertDevice, rot)
                                    : Proj.join(true,
                                            Proj.toJoin(g, g.slice(p + "ffn_gate_exps.weight", idx), expertDevice, rot),
                                            Proj.toJoin(g, g.slice(p + "ffn_up_exps.weight", idx), expertDevice, rot));
                            guParts[idx] = gux.w();
                        }, EXPERT_COPIER));
                    }
                    for (java.util.concurrent.CompletableFuture<Void> f : guTasks) {
                        f.join();
                    }
                    Tensor sg = Tensor.stackPacked(guParts);
                    for (Tensor t : guParts) {
                        t.release();
                    }
                    if (sg != null) {
                        java.util.concurrent.CompletableFuture<Void> sgUpload = java.util.concurrent.CompletableFuture
                                .runAsync(() -> Tensor.prefetchNow(List.of(sg)), EXPERT_COPIER);
                        stackedGateUp = new Proj(sg, gu0.rotation(), gu0.in(), gu0.out(), expertDevice);
                        Proj dn0 = Proj.toJoin(g, g.slice(p + "ffn_down_exps.weight", 0), expertDevice, rot);
                        Tensor[] dnParts = new Tensor[e];
                        dnParts[0] = dn0.w();
                        List<java.util.concurrent.CompletableFuture<Void>> dnTasks = new ArrayList<>(e - 1);
                        for (int x = 1; x < e; x++) {
                            int idx = x;
                            dnTasks.add(java.util.concurrent.CompletableFuture.runAsync(() -> {
                                dnParts[idx] = Proj.toJoin(g, g.slice(p + "ffn_down_exps.weight", idx),
                                        expertDevice, rot).w();
                            }, EXPERT_COPIER));
                        }
                        for (java.util.concurrent.CompletableFuture<Void> f : dnTasks) {
                            f.join();
                        }
                        sgUpload.join();
                        Tensor sd = Tensor.stackPacked(dnParts);
                        for (Tensor t : dnParts) {
                            t.release();
                        }
                        if (sd != null) {
                            Tensor.prefetchNow(List.of(sd));
                            stackedDown = new Proj(sd, dn0.rotation(), dn0.in(), dn0.out(), expertDevice);
                        } else {
                            sg.release();
                            stackedGateUp = null;
                        }
                    }
                } else if (gu0 != null) {
                    gu0.w().release();
                }
            }
            if (stackedGateUp == null) {
                if (joined) {
                    gateUp = new Proj[e];
                } else if (gpuExp && JOIN) {
                    // try joining separate gate + up experts into one GPU matmul + fused SwiGLU
                    Proj g0 = Proj.toJoin(g, g.slice(p + "ffn_gate_exps.weight", 0), expertDevice, rot);
                    Proj u0 = Proj.toJoin(g, g.slice(p + "ffn_up_exps.weight", 0), expertDevice, rot);
                    Proj gu0 = Proj.join(g0, u0);
                    if (gu0 != null) {
                        gateUp = new Proj[e];
                        gateUp[0] = gu0;
                        if (gu0.w().isPacked()) {
                            Tensor.prefetchNow(List.of(gu0.w()));
                        }
                    } else {
                        gate = new Proj[e];
                        up = new Proj[e];
                        gate[0] = g0;
                        up[0] = u0;
                        if (g0.w().isPacked()) {
                            Tensor.prefetchNow(List.of(g0.w()));
                        }
                        if (u0.w().isPacked()) {
                            Tensor.prefetchNow(List.of(u0.w()));
                        }
                    }
                } else {
                    gate = new Proj[e];
                    up = new Proj[e];
                }
                down = new Proj[e];
                if (gpuExp && e > 1) {
                    Proj[] fGate = gate;
                    Proj[] fUp = up;
                    Proj[] fGateUp = gateUp;
                    Proj[] fDown = down;
                    List<java.util.concurrent.CompletableFuture<Void>> tasks = new ArrayList<>(e);
                    for (int x = 0; x < e; x++) {
                        int idx = x;
                        tasks.add(java.util.concurrent.CompletableFuture.runAsync(() -> {
                            if (joined) {
                                fGateUp[idx] = Proj.of(g, g.slice(p + "ffn_gate_up_exps.weight", idx), expertDevice, rot);
                                if (fGateUp[idx].w().isPacked()) {
                                    Tensor.prefetchNow(List.of(fGateUp[idx].w()));
                                }
                            } else if (fGateUp != null) {
                                if (idx > 0) {
                                    Proj gx = Proj.toJoin(g, g.slice(p + "ffn_gate_exps.weight", idx), expertDevice, rot);
                                    Proj ux = Proj.toJoin(g, g.slice(p + "ffn_up_exps.weight", idx), expertDevice, rot);
                                    fGateUp[idx] = Proj.join(gx, ux);
                                    if (fGateUp[idx].w().isPacked()) {
                                        Tensor.prefetchNow(List.of(fGateUp[idx].w()));
                                    }
                                }
                            } else if (!(JOIN && idx == 0)) {
                                fGate[idx] = Proj.of(g, g.slice(p + "ffn_gate_exps.weight", idx), expertDevice, rot);
                                fUp[idx] = Proj.of(g, g.slice(p + "ffn_up_exps.weight", idx), expertDevice, rot);
                                if (fGate[idx].w().isPacked()) {
                                    Tensor.prefetchNow(List.of(fGate[idx].w()));
                                }
                                if (fUp[idx].w().isPacked()) {
                                    Tensor.prefetchNow(List.of(fUp[idx].w()));
                                }
                            }
                            fDown[idx] = Proj.of(g, g.slice(p + "ffn_down_exps.weight", idx), expertDevice, rot);
                            if (fDown[idx].w().isPacked()) {
                                Tensor.prefetchNow(List.of(fDown[idx].w()));
                            }
                        }, EXPERT_COPIER));
                    }
                    for (java.util.concurrent.CompletableFuture<Void> f : tasks) {
                        f.join();
                    }
                } else {
                    for (int x = 0; x < e; x++) {
                        if (joined) {
                            gateUp[x] = Proj.of(g, g.slice(p + "ffn_gate_up_exps.weight", x), expertDevice, rot);
                            if (gpuExp && gateUp[x].w().isPacked()) {
                                Tensor.prefetchNow(List.of(gateUp[x].w()));
                            }
                        } else if (gateUp != null) {
                            if (x > 0) {
                                Proj gx = Proj.toJoin(g, g.slice(p + "ffn_gate_exps.weight", x), expertDevice, rot);
                                Proj ux = Proj.toJoin(g, g.slice(p + "ffn_up_exps.weight", x), expertDevice, rot);
                                gateUp[x] = Proj.join(gx, ux);
                                if (gateUp[x].w().isPacked()) {
                                    Tensor.prefetchNow(List.of(gateUp[x].w()));
                                }
                            }
                        } else if (!(gpuExp && JOIN && x == 0)) {
                            gate[x] = Proj.of(g, g.slice(p + "ffn_gate_exps.weight", x), expertDevice, rot);
                            up[x] = Proj.of(g, g.slice(p + "ffn_up_exps.weight", x), expertDevice, rot);
                            if (gpuExp) {
                                if (gate[x].w().isPacked()) {
                                    Tensor.prefetchNow(List.of(gate[x].w()));
                                }
                                if (up[x].w().isPacked()) {
                                    Tensor.prefetchNow(List.of(up[x].w()));
                                }
                            }
                        }
                        down[x] = Proj.of(g, g.slice(p + "ffn_down_exps.weight", x), expertDevice, rot);
                        if (gpuExp && down[x].w().isPacked()) {
                            Tensor.prefetchNow(List.of(down[x].w()));
                        }
                    }
                }
            }
            Dense shared = null;
            Proj sharedGateUp = null;
            float[] sharedGate = null;
            Hadamard sharedRotation = null;
            if (g.contains(p + "ffn_up_shexp.weight")) {
                Proj sDown = Proj.of(g, p + "ffn_down_shexp.weight", device, rot);
                if (device.kind() == Device.Kind.GPU && JOIN) {
                    Proj sGate = Proj.toJoin(g, p + "ffn_gate_shexp.weight", device, rot);
                    Proj sUp = Proj.toJoin(g, p + "ffn_up_shexp.weight", device, rot);
                    sharedGateUp = Proj.join(sGate, sUp);
                    shared = sharedGateUp != null ? new Dense(null, null, sDown) : new Dense(sGate, sUp, sDown);
                } else {
                    shared = new Dense(Proj.of(g, p + "ffn_gate_shexp.weight", device, rot),
                            Proj.of(g, p + "ffn_up_shexp.weight", device, rot), sDown);
                }
                sharedGate = floats(g, p + "ffn_gate_inp_shexp.weight");
                sharedRotation = rot.forward(p + "ffn_gate_inp_shexp.weight");
            }
            // router lives on expertDevice so CPU-expert layers route locally with one GPU sync
            return new Experts(Proj.of(g, p + "ffn_gate_inp.weight", expertDevice, rot), gate, up, gateUp, down,
                    stackedGateUp, stackedDown, shared, sharedGateUp, sharedGate, sharedRotation, expertDevice, p, rot);
        }

        float[] applyRouted(float[] h, int n, Config c) {
            int d = c.embd();
            int e = c.experts();
            int k = c.expertsUsed();
            float[] logits = router.apply(h, n);
            float[] out = new float[n * d];
            if (n == 1) {
                int[] top = new int[k];
                float[] wt = new float[k];
                routeOne(logits, 0, e, k, c.expertScale(), top, wt);
                Tensor hTensor = expertDevice.equals(Device.cpu()) ? Tensor.of(Shape.of(1, d), h, Device.cpu()) : null;
                for (int j = 0; j < k; j++) {
                    float[] y = runOne(top[j], h, hTensor, 1);
                    float w = wt[j];
                    for (int i = 0; i < d; i++) {
                        out[i] += w * y[i];
                    }
                }
                return out;
            }
            int[] counts = new int[e];
            int[] chosen = new int[n * k];
            float[] weights = new float[n * k];
            int[] top = new int[k];
            float[] wt = new float[k];
            for (int t = 0; t < n; t++) {
                routeOne(logits, t * e, e, k, c.expertScale(), top, wt);
                for (int j = 0; j < k; j++) {
                    int x = top[j];
                    chosen[t * k + j] = x;
                    weights[t * k + j] = wt[j];
                    counts[x]++;
                }
            }
            int[] offsets = new int[e + 1];
            int activeCount = 0;
            for (int x = 0; x < e; x++) {
                offsets[x + 1] = offsets[x] + counts[x];
                if (counts[x] > 0) {
                    activeCount++;
                }
            }
            int[] active = new int[activeCount];
            int ai = 0;
            for (int x = 0; x < e; x++) {
                if (counts[x] > 0) {
                    active[ai++] = x;
                }
            }
            int[] tokIdx = new int[n * k];
            float[] tokWt = new float[n * k];
            int[] pos = offsets.clone();
            for (int t = 0; t < n; t++) {
                for (int j = 0; j < k; j++) {
                    int x = chosen[t * k + j];
                    int at = pos[x]++;
                    tokIdx[at] = t;
                    tokWt[at] = weights[t * k + j];
                }
            }
            float[][] each = new float[activeCount][];
            if (n <= 8 || activeCount <= 16) {
                for (int idx = 0; idx < activeCount; idx++) {
                    int x = active[idx];
                    int start = offsets[x];
                    int m = offsets[x + 1] - start;
                    float[] rows = new float[m * d];
                    for (int r = 0; r < m; r++) {
                        System.arraycopy(h, tokIdx[start + r] * d, rows, r * d, d);
                    }
                    each[idx] = runOne(x, rows, null, m);
                }
            } else {
                IntStream.range(0, activeCount).parallel().forEach(idx -> {
                    int x = active[idx];
                    int start = offsets[x];
                    int m = offsets[x + 1] - start;
                    float[] rows = new float[m * d];
                    for (int r = 0; r < m; r++) {
                        System.arraycopy(h, tokIdx[start + r] * d, rows, r * d, d);
                    }
                    each[idx] = runOne(x, rows, null, m);
                });
            }
            for (int idx = 0; idx < activeCount; idx++) {
                int x = active[idx];
                int start = offsets[x];
                int m = offsets[x + 1] - start;
                float[] y = each[idx];
                for (int r = 0; r < m; r++) {
                    float w = tokWt[start + r];
                    int o = tokIdx[start + r] * d;
                    int src = r * d;
                    for (int i = 0; i < d; i++) {
                        out[o + i] += w * y[src + i];
                    }
                }
            }
            return out;
        }

        private float[] runOne(int x, float[] rows, int m) {
            return runOne(x, rows, null, m);
        }

        private float[] runOne(int x, float[] rows, Tensor rowsTensor, int m) {
            float[] act;
            if (gateUp != null) {
                float[] gu = rowsTensor != null && gateUp[x].rotation() == null
                        ? rowsTensor.matmul(gateUp[x].w()).toArray() : gateUp[x].apply(rows, m);
                int ff = gu.length / m / 2;
                act = swigluInterleaved(gu, m, ff);
            } else {
                float[] g = rowsTensor != null && gate[x].rotation() == null
                        ? rowsTensor.matmul(gate[x].w()).toArray() : gate[x].apply(rows, m);
                float[] u = rowsTensor != null && up[x].rotation() == null
                        ? rowsTensor.matmul(up[x].w()).toArray() : up[x].apply(rows, m);
                act = swiglu(g, u);
            }
            return down[x].apply(act, m);
        }

        @Override
        public float[] apply(float[] h, int n, Config c) {
            int d = c.embd();
            float[] out = applyRouted(h, n, c);
            if (shared != null) {
                float[] s = shared.apply(h, n, c);
                float[] in = h;
                if (sharedRotation != null) {
                    in = h.clone();
                    sharedRotation.forward(in, n, d);
                }
                for (int t = 0; t < n; t++) {
                    float dot = 0;
                    for (int i = 0; i < d; i++) {
                        dot += in[t * d + i] * sharedGate[i];
                    }
                    float gate = sigmoid(dot);
                    for (int i = 0; i < d; i++) {
                        out[t * d + i] += gate * s[t * d + i];
                    }
                }
            }
            return out;
        }
    }

    /** Full attention with an output gate: the query projection gives each head's query and gate. */
    private record Attention(Proj q, Proj k, Proj v, Proj qkv, Proj o, float[] qNorm, float[] kNorm) {

        static Attention load(Gguf g, Config c, String p, Device device, Rotations rot) {
            Proj qkv = g.contains(p + "attn_q.weight") ? null : Proj.of(g, p + "attn_qkv.weight", device, rot);
            if (qkv == null) {
                Proj q = Proj.toJoin(g, p + "attn_q.weight", device, rot);
                Proj k = Proj.toJoin(g, p + "attn_k.weight", device, rot);
                Proj v = Proj.toJoin(g, p + "attn_v.weight", device, rot);
                Proj joined = Proj.join(q, k, v);
                return new Attention(joined == null ? q : null, joined == null ? k : null, joined == null ? v : null,
                        joined, Proj.of(g, p + "attn_output.weight", device, rot), floats(g, p + "attn_q_norm.weight"),
                        floats(g, p + "attn_k_norm.weight"));
            }
            return new Attention(qkv == null ? Proj.of(g, p + "attn_q.weight", device, rot) : null,
                    qkv == null ? Proj.of(g, p + "attn_k.weight", device, rot) : null,
                    qkv == null ? Proj.of(g, p + "attn_v.weight", device, rot) : null, qkv,
                    Proj.of(g, p + "attn_output.weight", device, rot), floats(g, p + "attn_q_norm.weight"),
                    floats(g, p + "attn_k_norm.weight"));
        }

        float[] forward(float[] h, int n, KvCache cache, int position, Config c) {
            int hd = c.headDim();
            int heads = c.heads();
            int kvHeads = c.kvHeads();
            int qw = 2 * heads * hd;
            int kw = kvHeads * hd;
            float[] qg;
            float[] ks;
            float[] vs;
            if (qkv != null) {
                float[] all = qkv.apply(h, n);
                int w = qw + 2 * kw;
                qg = new float[n * qw];
                ks = new float[n * kw];
                vs = new float[n * kw];
                for (int t = 0; t < n; t++) {
                    System.arraycopy(all, t * w, qg, t * qw, qw);
                    System.arraycopy(all, t * w + qw, ks, t * kw, kw);
                    System.arraycopy(all, t * w + qw + kw, vs, t * kw, kw);
                }
            } else {
                qg = q.apply(h, n);
                ks = k.apply(h, n);
                vs = v.apply(h, n);
            }
            float[] out = new float[n * heads * hd];
            float scale = (float) (1 / Math.sqrt(hd));
            int base = cache.length;
            for (int t = 0; t < n; t++) {
                for (int j = 0; j < kvHeads; j++) {
                    int o = t * kw + j * hd;
                    rmsNorm(ks, o, hd, kNorm, c.eps());
                    rope(ks, o, c, position + t);
                }
                cache.append(ks, t * kw, vs, t * kw, kw);
            }
            int group = heads / kvHeads;
            float[] keys = cache.keys;
            float[] values = cache.values;
            // every token's heads at once, each seeing the cache up to its own position: one
            // hand-off to the pool per layer rather than one per token
            IntStream.range(0, n * heads).parallel().forEach(th -> {
                int tt = th / heads;
                int head = th % heads;
                int pos = position + tt;
                int len = base + tt + 1;
                float[] qh = new float[hd];
                System.arraycopy(qg, tt * qw + head * 2 * hd, qh, 0, hd);
                rmsNorm(qh, 0, hd, qNorm, c.eps());
                rope(qh, 0, c, pos);
                int kvh = head / group;
                float[] s = new float[len];
                float max = Float.NEGATIVE_INFINITY;
                for (int p2 = 0; p2 < len; p2++) {
                    float dot = 0;
                    int ko = p2 * kw + kvh * hd;
                    for (int i = 0; i < hd; i++) {
                        dot += qh[i] * keys[ko + i];
                    }
                    s[p2] = dot * scale;
                    max = Math.max(max, s[p2]);
                }
                double sum = 0;
                for (int p2 = 0; p2 < len; p2++) {
                    s[p2] = (float) Math.exp(s[p2] - max);
                    sum += s[p2];
                }
                int oo = tt * heads * hd + head * hd;
                for (int p2 = 0; p2 < len; p2++) {
                    float w = (float) (s[p2] / sum);
                    int vo = p2 * kw + kvh * hd;
                    for (int i = 0; i < hd; i++) {
                        out[oo + i] += w * values[vo + i];
                    }
                }
                int go = tt * qw + head * 2 * hd + hd;
                for (int i = 0; i < hd; i++) {
                    out[oo + i] *= sigmoid(qg[go + i]);
                }
            });
            return o.apply(out, n);
        }

        /** The projections of the block's normalized input. */
        Proj[] inputs() {
            return qkv != null ? new Proj[] {qkv} : new Proj[] {q, k, v};
        }

        /** As {@link #forward(float[], int, KvCache, int, Config)} on the device, with the cache there. */
        Tensor forward(Tensor h, int n, KvOnDevice cache, Tensor[] rope, OnDevice w, Config c, boolean keep,
                List<Tensor> dead) {
            int hd = c.headDim();
            int heads = c.heads();
            int kvHeads = c.kvHeads();
            int qw = 2 * heads * hd;
            int kw = kvHeads * hd;
            Tensor qs;
            Tensor ks;
            Tensor vs;
            int qStride;
            int kStride;
            int qAt = 0;
            int kAt = 0;
            int vAt = 0;
            if (qkv != null) {
                qs = ks = vs = qkv.apply(h, dead);
                qStride = kStride = qw + 2 * kw;
                kAt = qw;
                vAt = qw + kw;
            } else {
                qs = q.apply(h, dead);
                ks = k.apply(h, dead);
                vs = v.apply(h, dead);
                qStride = qw;
                kStride = kw;
            }
            int half = c.ropeDim() / 2;
            Tensor qh = Qwen35Kernels.heads(qs, qStride, qAt, 2 * hd, w.qNorm(), rope[0], rope[1], n, heads, hd, half,
                    c.eps(), false);
            Tensor kh = Qwen35Kernels.heads(ks, kStride, kAt, hd, w.kNorm(), rope[0], rope[1], n, kvHeads, hd, half,
                    c.eps(), false);
            Tensor vh = Qwen35Kernels.heads(vs, kStride, vAt, hd, w.kNorm(), rope[0], rope[1], n, kvHeads, hd, half,
                    c.eps(), true);
            dead.add(qh);
            cache.append(kh, vh, keep, dead);
            Tensor[] out = Tensor.attention(qh, cache.keys, cache.values, (float) (1 / Math.sqrt(hd)), true,
                    cache.length());
            dead.addAll(List.of(out));
            return o.apply(dead(dead, Qwen35Kernels.gate(out[0], qs, qStride, qAt, n, heads, hd)), dead);
        }
    }

    /** NEOX rotary positions on the first {@code ropeDim} values of a head (the halves pair up). */
    private static void rope(float[] x, int o, Config c, int pos) {
        int half = c.ropeDim() / 2;
        for (int i = 0; i < half; i++) {
            double theta = pos * Math.pow(c.ropeBase(), -2.0 * i / c.ropeDim());
            float cos = (float) Math.cos(theta);
            float sin = (float) Math.sin(theta);
            float a = x[o + i];
            float b = x[o + i + half];
            x[o + i] = a * cos - b * sin;
            x[o + i + half] = a * sin + b * cos;
        }
    }

    /**
     * A gated delta net (llama.cpp's build_layer_attn_linear and ggml_gated_delta_net): the
     * query, key and value go through a causal depthwise convolution and SiLU; queries and keys
     * are L2-normalized; each value head keeps a state {@code S} ({@code valueDim x keyDim}),
     * per token decayed by {@code exp(g)}, corrected toward the value by {@code beta}, and read
     * by the query; the output is RMS-normalized and gated by {@code silu(z)}.
     */
    private record DeltaNet(Proj qkv, Proj z, Proj beta, Proj alpha, Proj betaAlpha, float[] conv, float[] dtBias,
            float[] a, float[] norm, Proj out) {

        static DeltaNet load(Gguf g, Config c, String p, Device device, Rotations rot) {
            // newer converters join [attn_qkv | attn_gate] and [ssm_beta | ssm_alpha] into one matrix each
            boolean joinedQkvz = g.contains(p + "attn_qkv_gate.weight");
            boolean joined = g.contains(p + "ssm_beta_alpha.weight");
            if (!joinedQkvz && !joined) {
                // joined here on a GPU when they can be, as such a converter would
                Proj qkv = Proj.toJoin(g, p + "attn_qkv.weight", device, rot);
                Proj z = Proj.toJoin(g, p + "attn_gate.weight", device, rot);
                Proj beta = Proj.toJoin(g, p + "ssm_beta.weight", device, rot);
                Proj alpha = Proj.toJoin(g, p + "ssm_alpha.weight", device, rot);
                Proj qkvz = Proj.join(qkv, z);
                Proj ba = Proj.join(beta, alpha);
                return new DeltaNet(qkvz != null ? qkvz : qkv, qkvz != null ? null : z, ba != null ? null : beta,
                        ba != null ? null : alpha, ba, floats(g, p + "ssm_conv1d.weight"), floats(g, p + "ssm_dt.bias"),
                        floats(g, p + "ssm_a"), floats(g, p + "ssm_norm.weight"), Proj.of(g, p + "ssm_out.weight",
                        device, rot));
            }
            return new DeltaNet(Proj.of(g, p + (joinedQkvz ? "attn_qkv_gate.weight" : "attn_qkv.weight"), device, rot),
                    joinedQkvz ? null : Proj.of(g, p + "attn_gate.weight", device, rot),
                    joined ? null : Proj.of(g, p + "ssm_beta.weight", device, rot),
                    joined ? null : Proj.of(g, p + "ssm_alpha.weight", device, rot),
                    joined ? Proj.of(g, p + "ssm_beta_alpha.weight", device, rot) : null,
                    floats(g, p + "ssm_conv1d.weight"),
                    floats(g, p + "ssm_dt.bias"), floats(g, p + "ssm_a"), floats(g, p + "ssm_norm.weight"),
                    Proj.of(g, p + "ssm_out.weight", device, rot));
        }

        float[] forward(float[] h, int n, Recurrent state, Config c) {
            int nk = c.keyHeads();
            int dk = c.keyDim();
            int nv = c.valueHeads();
            int dv = c.valueDim();
            int cd = c.convDim();
            int kernel = c.convKernel();
            float[] mixed;
            float[] gate;
            if (z == null) {
                int vd = nv * dv;
                float[] qkvz = qkv.apply(h, n);
                mixed = new float[n * cd];
                gate = new float[n * vd];
                for (int t = 0; t < n; t++) {
                    System.arraycopy(qkvz, t * (cd + vd), mixed, t * cd, cd);
                    System.arraycopy(qkvz, t * (cd + vd) + cd, gate, t * vd, vd);
                }
            } else {
                mixed = qkv.apply(h, n);
                gate = z.apply(h, n);
            }
            float[] bs;
            float[] as;
            if (betaAlpha != null) {
                float[] ba = betaAlpha.apply(h, n);
                bs = new float[n * nv];
                as = new float[n * nv];
                for (int t = 0; t < n; t++) {
                    System.arraycopy(ba, t * 2 * nv, bs, t * nv, nv);
                    System.arraycopy(ba, t * 2 * nv + nv, as, t * nv, nv);
                }
            } else {
                bs = beta.apply(h, n);
                as = alpha.apply(h, n);
            }
            float[] out = new float[n * nv * dv];
            float qScale = (float) (1 / Math.sqrt(dv));
            // the convolution over the last kernel - 1 inputs and each one, then SiLU: every
            // channel on its own, all tokens at once
            float[] xs = new float[n * cd];
            float[] conv0 = state.conv;
            // split only for a prompt: a single token's convolution is too little to hand off
            IntStream blocks = IntStream.range(0, Math.ceilDiv(cd, 64));
            (n > 1 ? blocks.parallel() : blocks).forEach(block -> {
                float[] window = new float[kernel];
                for (int ch = 64 * block; ch < Math.min(cd, 64 * block + 64); ch++) {
                    for (int i = 0; i < kernel - 1; i++) {
                        window[i] = conv0[i * cd + ch];
                    }
                    for (int t = 0; t < n; t++) {
                        window[kernel - 1] = mixed[t * cd + ch];
                        float sum = conv[ch * kernel + kernel - 1] * window[kernel - 1];
                        for (int i = 0; i < kernel - 1; i++) {
                            sum += conv[ch * kernel + i] * window[i];
                        }
                        xs[t * cd + ch] = silu(sum);
                        System.arraycopy(window, 1, window, 0, kernel - 1);
                    }
                    for (int i = 0; i < kernel - 1; i++) {
                        conv0[i * cd + ch] = window[i];
                    }
                }
            });
            IntStream tokens = IntStream.range(0, n);
            (n > 1 ? tokens.parallel() : tokens).forEach(t -> {
                for (int j = 0; j < 2 * nk; j++) {
                    l2Norm(xs, t * cd + j * dk, dk, c.eps());
                }
            });
            // each value head's state through every token in turn: one hand-off per layer
            IntStream.range(0, nv).parallel().forEach(head -> {
                int kh = head % nk;   // llama.cpp's tiled order of the value heads
                float[] m = state.ssm;
                int so = head * dv * dk;
                for (int tt = 0; tt < n; tt++) {
                    int qo = tt * cd + kh * dk;
                    int ko = tt * cd + nk * dk + kh * dk;
                    int vo = tt * cd + 2 * nk * dk + head * dv;
                    float b = sigmoid(bs[tt * nv + head]);
                    float decay = (float) Math.exp(softplus(as[tt * nv + head] + dtBias[head]) * a[head]);
                    int oo = tt * nv * dv + head * dv;
                    for (int j = 0; j < dv; j++) {
                        int r = so + j * dk;
                        float dot = 0;
                        for (int i = 0; i < dk; i++) {
                            m[r + i] *= decay;
                            dot += m[r + i] * xs[ko + i];
                        }
                        float delta = (xs[vo + j] - dot) * b;
                        float read = 0;
                        for (int i = 0; i < dk; i++) {
                            m[r + i] += xs[ko + i] * delta;
                            read += m[r + i] * xs[qo + i];
                        }
                        out[oo + j] = read * qScale;
                    }
                    rmsNorm(out, oo, dv, norm, c.eps());
                    for (int j = 0; j < dv; j++) {
                        out[oo + j] *= silu(gate[oo + j]);
                    }
                }
            });
            return this.out.apply(out, n);
        }

        /** The projections of the block's normalized input. */
        Proj[] inputs() {
            List<Proj> ps = new ArrayList<>(List.of(qkv));
            if (z != null) {
                ps.add(z);
            }
            if (betaAlpha != null) {
                ps.add(betaAlpha);
            } else {
                ps.addAll(List.of(beta, alpha));
            }
            return ps.toArray(Proj[]::new);
        }

        /** As {@link #forward(float[], int, Recurrent, Config)} on the device, with the state there. */
        Tensor forward(Tensor h, int n, RecurrentOnDevice state, OnDevice w, Config c, boolean keep,
                List<Tensor> dead) {
            int nk = c.keyHeads();
            int dk = c.keyDim();
            int nv = c.valueHeads();
            int dv = c.valueDim();
            int cd = c.convDim();
            int vd = nv * dv;
            int kernel = c.convKernel();
            Tensor mixed;
            Tensor gate;
            int mixedStride;
            int gateStride;
            int gateAt;
            if (z == null) {
                mixed = gate = qkv.apply(h, dead);
                mixedStride = gateStride = cd + vd;
                gateAt = cd;
            } else {
                mixed = qkv.apply(h, dead);
                gate = z.apply(h, dead);
                mixedStride = cd;
                gateStride = vd;
                gateAt = 0;
            }
            Tensor bs;
            Tensor as;
            int baStride;
            int alphaAt;
            if (betaAlpha != null) {
                bs = as = betaAlpha.apply(h, dead);
                baStride = 2 * nv;
                alphaAt = nv;
            } else {
                bs = beta.apply(h, dead);
                as = alpha.apply(h, dead);
                baStride = nv;
                alphaAt = 0;
            }
            state.commit();
            int states = nv * dv * dk;
            Tensor conv0 = state.conv;
            Tensor ssm0 = state.ssm;
            int ssm0At = state.ssmAt;
            dead.add(conv0);   // a row's own: forks copy their states
            if (keep) {
                // the convolution's inputs, from which its state after any of these tokens is cut;
                // evaluated together with the block's output in forwardOnDevice before dead is released
                Tensor kept = dead(dead, conv0.slice(0, 0, (kernel - 1) * cd)).reshape(kernel - 1, cd);
                Tensor raw = mixedStride == cd ? mixed : dead(dead, mixed.slice(1, 0, cd));
                Tensor window = Tensor.concat(0, kept, raw.reshape(n, cd));
                state.checkpoint(window, ssm0, ssm0At, n);
            } else {
                dead.add(ssm0);
            }
            Tensor xs = Qwen35Kernels.conv(conv0, mixed, mixedStride, w.conv(), n, cd, kernel);
            state.conv = xs;
            state.ssm = Qwen35Kernels.delta(xs, (kernel - 1) * cd, ssm0, ssm0At, false, bs, as, baStride,
                    alphaAt, w.dtBias(), w.a(), n, nk, nv, dk, dv, c.eps());
            state.ssmAt = 0;
            if (keep) {
                // the delta rule's state after fewer tokens is computed again when guesses are
                // rejected: cheaper than writing it after every token of every pass
                state.redo(j -> Qwen35Kernels.delta(xs, (kernel - 1) * cd, ssm0, ssm0At, false, bs, as, baStride,
                        alphaAt, w.dtBias(), w.a(), j, nk, nv, dk, dv, c.eps()),
                        bs == as ? List.of(xs, bs) : List.of(xs, bs, as));
                dead.removeIf(t -> t == bs || t == as);   // kept until the next pass or a step back
            }
            return this.out.apply(dead(dead, Qwen35Kernels.gatedNorm(state.ssm, states, w.norm(),
                    gate, gateStride, gateAt, n, vd, dv, c.eps())), dead);
        }
    }

    // ---------------------------------------------------------------- state

    private static final class KvCache {
        float[] keys = new float[0];
        float[] values = new float[0];
        int length;

        void append(float[] k, int ko, float[] v, int vo, int width) {
            if ((length + 1) * width > keys.length) {
                int grown = Math.max(16, length * 2) * width;
                keys = Arrays.copyOf(keys, grown);
                values = Arrays.copyOf(values, grown);
            }
            System.arraycopy(k, ko, keys, length * width, width);
            System.arraycopy(v, vo, values, length * width, width);
            length++;
        }

        KvCache copy() {
            KvCache c = new KvCache();
            c.keys = keys.clone();
            c.values = values.clone();
            c.length = length;
            return c;
        }
    }

    /** How attention caches on the device keep their keys and values. */
    private record KvSpec(boolean quantized, int reserve) {
    }

    /**
     * An attention block's keys and values on the device, {@code [1, kvHeads, capacity, hd]}:
     * each step writes its own into place, attention reads the first {@code length}, and the
     * buffers grow (doubling, or to {@link KvSpec#reserve} at once) only when full. Going back
     * is shortening {@code length}.
     */
    private static final class KvOnDevice {
        /** From how many positions a cache grows by an eighth instead of doubling ({@code -Dbrainiac.llm.gentleFrom}). */
        static final int GENTLE_FROM = Integer.getInteger("brainiac.llm.gentleFrom", 16384);

        final KvSpec spec;
        Tensor keys;
        Tensor values;
        int length;

        /** The length before the last append, kept for {@link #truncate}; -1 when not kept. */
        int before = -1;

        KvOnDevice(KvSpec spec) {
            this.spec = spec;
        }

        int length() {
            return length;
        }

        int capacity() {
            return keys == null ? 0 : keys.shape().dim(2);
        }

        /** Appends a step's keys and values; the step's own are noted in {@code dead}. */
        void append(Tensor k, Tensor v, boolean keep, List<Tensor> dead) {
            before = keep ? length : -1;
            int n = k.shape().dim(2);
            reserve(length + n, k);
            keys.write(2, length, k);
            values.write(2, length, v);
            length += n;
            dead.add(k);
            dead.add(v);
        }

        /** Room for {@code need} positions, of keys like {@code like}. */
        private void reserve(int need, Tensor like) {
            int capacity = capacity();
            if (need <= capacity) {
                return;
            }
            // doubling, but past a reservation (a text sized to fill the device) or GENTLE_FROM
            // positions only an eighth more: twice 128K positions held old and new together and
            // spilled 11 GB to the host; a 131072-token prompt without a reservation doubled at
            // its first generated token and spilled 2.5 GB
            int step = capacity == 0 ? (spec.reserve() > 0 ? spec.reserve() : 256)
                    : spec.reserve() > 0 && capacity >= spec.reserve() || capacity >= GENTLE_FROM
                            ? capacity + Math.max(1024, capacity / 8)
                    : 2 * capacity;
            int grown = Math.max(need, step);
            Shape shape = Shape.of(1, like.shape().dim(1), grown, like.shape().dim(3));
            Tensor k = spec.quantized() ? Tensor.quantizedRows(shape, like.dtype(), like.device())
                    : Tensor.zeros(shape, like.dtype(), like.device());
            Tensor v = spec.quantized() ? Tensor.quantizedRows(shape, like.dtype(), like.device())
                    : Tensor.zeros(shape, like.dtype(), like.device());
            Tensor.evaluate(List.of(k, v));
            if (length > 0 && spec.quantized()) {
                k.copyRows(keys, length);   // 8-bit rows as they are: unpacked, they took four times the room
                v.copyRows(values, length);
                Tensor.evaluate(List.of(k, v));
            } else if (length > 0) {
                Tensor ks = keys.slice(2, 0, length);
                Tensor vs = values.slice(2, 0, length);
                k.write(2, 0, ks);
                v.write(2, 0, vs);
                Tensor.evaluate(List.of(k, v));
                ks.release();
                vs.release();
            }
            if (keys != null) {
                keys.release();
                values.release();
            }
            keys = k;
            values = v;
        }

        /** Keeps the first {@code j} of the last append's positions. */
        void truncate(int j) {
            if (before < 0) {
                throw new UnsupportedOperationException("the cache kept no way back");
            }
            cut(before + j);
            before = -1;
        }

        /** Keeps the first {@code length} positions; what follows is overwritten by the next steps. */
        void cut(int length) {
            if (length < 0 || length > this.length) {
                throw new IllegalArgumentException("cannot keep " + length + " of " + this.length + " positions");
            }
            this.length = length;
        }

        void tensors(java.util.Set<Tensor> into) {
            into.add(keys);
            into.add(values);
        }

        /** Positions a copy has room for past what it holds, before it grows. */
        static final int COPY_ROOM = 1024;

        /**
         * A copy in two parts, so that a whole state's layers are copied with two waits for the
         * device instead of two each: {@link #emptyCopy} makes the buffers (to evaluate in
         * {@code fresh}), {@link #fillCopy} writes the positions (to evaluate in {@code written},
         * then release {@code after}).
         */
        KvOnDevice emptyCopy(List<Tensor> fresh) {
            KvOnDevice c = new KvOnDevice(spec);
            if (length > 0) {
                // room for what it holds and a little more, not all of this one's: a cached copy
                // with the whole reservation of a long text kept the card's memory full
                int room = Math.min(capacity(), (length + COPY_ROOM + 255) / 256 * 256);
                Shape shape = Shape.of(1, keys.shape().dim(1), room, keys.shape().dim(3));
                c.keys = spec.quantized() ? Tensor.quantizedRows(shape, keys.dtype(), keys.device())
                        : Tensor.zeros(shape, keys.dtype(), keys.device());
                c.values = spec.quantized() ? Tensor.quantizedRows(shape, values.dtype(), values.device())
                        : Tensor.zeros(shape, values.dtype(), values.device());
                fresh.add(c.keys);
                fresh.add(c.values);
            }
            return c;
        }

        void fillCopy(KvOnDevice c, List<Tensor> written, List<Tensor> after) {
            if (length > 0 && spec.quantized()) {
                // 8-bit rows as they are: unpacked to floats on the way, a state's copy for the
                // prefix cache held four times its attention cache at once
                c.keys.copyRows(keys, length);
                c.values.copyRows(values, length);
                written.add(c.keys);
                written.add(c.values);
                c.length = length;
            } else if (length > 0) {
                Tensor ks = keys.slice(2, 0, length);
                Tensor vs = values.slice(2, 0, length);
                c.keys.write(2, 0, ks);
                c.values.write(2, 0, vs);
                written.add(c.keys);
                written.add(c.values);
                after.add(ks);
                after.add(vs);
                c.length = length;
            }
        }

        KvOnDevice copy() {
            KvOnDevice c = new KvOnDevice(spec);
            // a row's own buffers, as long as these
            if (length > 0) {
                Tensor ks = keys.slice(2, 0, length);
                Tensor vs = values.slice(2, 0, length);
                c.reserve(capacity(), ks);
                c.keys.write(2, 0, ks);
                c.values.write(2, 0, vs);
                Tensor.evaluate(List.of(c.keys, c.values));
                ks.release();
                vs.release();
                c.length = length;
            }
            return c;
        }
    }

    /**
     * A delta net's states on the device, each at the front of the buffer of the step that
     * made it: the convolution's last inputs and the delta rule's {@code [nv, dv, dk]}.
     */
    private static final class RecurrentOnDevice {
        final int kernel;
        final int cd;
        final int states;
        Tensor conv;
        Tensor ssm;
        /** Where in {@code ssm} the state is: after a kept pass, the last token's. */
        int ssmAt;
        /** After a kept pass: the convolution's inputs {@code [k - 1 + n, cd]}, the state before it, and n. */
        Tensor window;
        Tensor ssmBefore;
        int ssmBeforeAt;
        int n;
        /**
         * After a kept pass: the state after its first j tokens, computed again from {@code
         * ssmBefore} (cheaper than keeping the state after every token), and what that reads.
         */
        java.util.function.IntFunction<Tensor> redo;
        List<Tensor> redoReads = List.of();

        RecurrentOnDevice(Config c, Device device) {
            kernel = c.convKernel();
            cd = c.convDim();
            states = c.valueHeads() * c.valueDim() * c.keyDim();
            conv = Tensor.zeros(Shape.of((kernel - 1) * cd), device);
            ssm = Tensor.zeros(Shape.of(states), device);
        }

        /**
         * A copy of the other's state (only the state: not the reads after it, nor the way back),
         * noted in {@code written}, to evaluate before the other steps on (its next step releases
         * the tensors a pending copy would read), and then release {@code after}.
         */
        RecurrentOnDevice(RecurrentOnDevice other, List<Tensor> written, List<Tensor> after) {
            kernel = other.kernel;
            cd = other.cd;
            states = other.states;
            conv = other.conv.copy();   // a row's own: a step releases what it replaces
            Tensor state = other.ssm.size() == states ? other.ssm : other.ssm.slice(0, other.ssmAt, other.ssmAt + states);
            ssm = state.copy();
            if (state != other.ssm) {
                after.add(state);   // the view, released once the copy is made
            }
            ssmAt = 0;
            written.add(conv);
            written.add(ssm);
        }

        /**
         * Moves the states into buffers of their own and gives the pass's (in {@code dead}): those
         * also hold every token's convolution output and read, which for a long prompt is tens of
         * megabytes a layer, kept until the next pass.
         */
        void compact(List<Tensor> dead) {
            Tensor c = conv.size() == (long) (kernel - 1) * cd ? null : conv.slice(0, 0, (kernel - 1) * cd);
            Tensor s = ssm.size() == states ? null : ssm.slice(0, ssmAt, ssmAt + states);
            if (c != null) {
                Tensor own = c.copy();
                dead.add(c);
                dead.add(conv);
                conv = own;
            }
            if (s != null) {
                Tensor own = s.copy();
                dead.add(s);
                dead.add(ssm);
                ssm = own;
                ssmAt = 0;
            }
            Tensor.evaluate(List.of(conv, ssm));   // before the buffers they come from are released
        }

        void tensors(java.util.Set<Tensor> into) {
            into.add(conv);
            into.add(ssm);
            into.add(window);
            into.add(ssmBefore);
            into.addAll(redoReads);
        }

        void checkpoint(Tensor window, Tensor ssmBefore, int ssmBeforeAt, int n) {
            this.window = window;
            this.ssmBefore = ssmBefore;
            this.ssmBeforeAt = ssmBeforeAt;
            this.n = n;
        }

        /** Notes how to compute the state after the first j tokens again, and what that reads. */
        void redo(java.util.function.IntFunction<Tensor> redo, List<Tensor> reads) {
            this.redo = redo;
            this.redoReads = reads;
        }

        /** Forgets the way back of the last pass. */
        void commit() {
            if (window != null) {
                window.release();
                ssmBefore.release();
                window = null;
                ssmBefore = null;
                forgetRedo();
            }
        }

        private void forgetRedo() {
            for (Tensor t : redoReads) {
                if (t != conv) {   // the convolution's state, still in use after a commit
                    t.release();
                }
            }
            redo = null;
            redoReads = List.of();
        }

        /** Keeps the first {@code j} tokens of the last pass. */
        void truncate(int j) {
            List<Tensor> eval = new ArrayList<>(2);
            beginTruncate(j, eval);
            if (!eval.isEmpty()) {
                Tensor.evaluate(eval);
            }
            finishTruncate(j);
        }

        private Tensor pendingConv;
        private Tensor pendingSsm;

        /** Queues truncated conv/ssm tensors into {@code eval} so all layers can be evaluated in one GPU sync. */
        void beginTruncate(int j, List<Tensor> eval) {
            if (window == null) {
                throw new UnsupportedOperationException("the delta net kept no way back");
            }
            if (j == n) {
                return;
            }
            pendingConv = window.slice(0, j, j + kernel - 1).reshape((kernel - 1) * cd);
            eval.add(pendingConv);
            if (j > 0) {
                pendingSsm = redo.apply(j);
                eval.add(pendingSsm);
            }
        }

        /** Swaps in the evaluated truncated states and releases the old buffers. */
        void finishTruncate(int j) {
            if (j == n) {
                commit();
                return;
            }
            ssm.release();
            if (j == 0) {
                ssm = ssmBefore;
                ssmAt = ssmBeforeAt;
            } else {
                ssm = pendingSsm;
                ssmAt = 0;
                ssmBefore.release();
            }
            Tensor old = conv;
            conv = pendingConv;
            pendingConv = null;
            pendingSsm = null;
            boolean read = redoReads.stream().anyMatch(t -> t == old);
            forgetRedo();
            if (!read) {
                old.release();
            }
            window.release();
            window = null;
            ssmBefore = null;
        }
    }

    private static final class Recurrent {
        final float[] conv;
        final float[] ssm;

        Recurrent(Config c) {
            conv = new float[(c.convKernel() - 1) * c.convDim()];
            ssm = new float[c.valueHeads() * c.valueDim() * c.keyDim()];
        }

        Recurrent(float[] conv, float[] ssm) {
            this.conv = conv;
            this.ssm = ssm;
        }
    }

    /** One sequence's caches and recurrent states. */
    private static final class Row {
        final Object[] layers;
        int position;
        float[] lastLogits;
        Tensor lastLogitsDevice;
        /** Tokens of the last pass that {@link State#truncate} can go back over; 0 for none. */
        int lastN;
        /** Whether the passes keep their normalized states for the draft block. */
        boolean drafting;
        /** Those states not yet paired with the tokens after them, from position {@code hiddenStart}. */
        final List<Tensor> hidden = new ArrayList<>();
        int hiddenStart;
        /** The draft block's cache, its length up to the pairs it read, its last state and next position. */
        final KvOnDevice mtpCache;
        /** How its attention caches on the device are kept. */
        final KvSpec kv;
        int mtpLength;
        Tensor mtpHidden;
        int mtpNext;

        Row(int n, KvSpec kv) {
            layers = new Object[n];
            this.kv = kv;
            mtpCache = new KvOnDevice(kv);
        }

        KvCache attention(int layer) {
            if (layers[layer] == null) {
                layers[layer] = new KvCache();
            }
            return (KvCache) layers[layer];
        }

        KvOnDevice attentionOnDevice(int layer) {
            if (layers[layer] == null) {
                layers[layer] = new KvOnDevice(kv);
            }
            return (KvOnDevice) layers[layer];
        }

        RecurrentOnDevice deltaOnDevice(int layer, Config c, Device device) {
            if (layers[layer] == null) {
                layers[layer] = new RecurrentOnDevice(c, device);
            }
            return (RecurrentOnDevice) layers[layer];
        }

        Recurrent delta(int layer, Config c) {
            if (layers[layer] == null) {
                layers[layer] = new Recurrent(c);
            }
            return (Recurrent) layers[layer];
        }

        /** Gives back the device memory of this row's states: it is not used again. */
        void release() {
            tensors().forEach(Tensor::release);
            hidden.clear();
            mtpHidden = null;
            lastLogitsDevice = null;
            java.util.Arrays.fill(layers, null);
        }

        /** The bytes of this row's states on the device. */
        long bytes() {
            long bytes = 0;
            for (Tensor t : tensors()) {
                bytes += t.bytes();
            }
            return bytes;
        }

        /** This row's tensors on the device, each once. */
        private java.util.Set<Tensor> tensors() {
            java.util.Set<Tensor> all = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
            for (Object layer : layers) {
                if (layer instanceof KvOnDevice k) {
                    k.tensors(all);
                } else if (layer instanceof RecurrentOnDevice r) {
                    r.tensors(all);
                }
            }
            mtpCache.tensors(all);
            all.addAll(hidden);
            if (mtpHidden != null) {
                all.add(mtpHidden);
            }
            if (lastLogitsDevice != null) {
                all.add(lastLogitsDevice);
            }
            all.remove(null);
            return all;
        }

        Row copy() {
            Row r = new Row(layers.length, kv);
            // the device's copies made and filled for all layers at once: two waits, not two a layer
            List<Tensor> fresh = new ArrayList<>();
            for (int i = 0; i < layers.length; i++) {
                if (layers[i] instanceof KvOnDevice k) {
                    r.layers[i] = k.emptyCopy(fresh);
                }
            }
            Tensor.evaluate(fresh);
            List<Tensor> written = new ArrayList<>();
            List<Tensor> after = new ArrayList<>();
            for (int i = 0; i < layers.length; i++) {
                if (layers[i] instanceof KvCache k) {
                    r.layers[i] = k.copy();
                } else if (layers[i] instanceof Recurrent s) {
                    r.layers[i] = new Recurrent(s.conv.clone(), s.ssm.clone());
                } else if (layers[i] instanceof KvOnDevice k) {
                    k.fillCopy((KvOnDevice) r.layers[i], written, after);
                } else if (layers[i] instanceof RecurrentOnDevice s) {
                    r.layers[i] = new RecurrentOnDevice(s, written, after);
                }
            }
            if (lastLogitsDevice != null) {
                r.lastLogitsDevice = lastLogitsDevice.copy();
                written.add(r.lastLogitsDevice);
            }
            Tensor.evaluate(written);
            after.forEach(Tensor::release);
            r.position = position;
            r.lastLogits = lastLogits;
            return r;
        }
    }

    private static final class Cache implements State {
        final Row[] rows;
        int length;

        Cache(Config c, int batch, KvSpec kv) {
            rows = new Row[batch];
            for (int b = 0; b < batch; b++) {
                rows[b] = new Row(c.layers(), kv);
            }
        }

        private Cache(Row[] rows, int length) {
            this.rows = rows;
            this.length = length;
        }

        @Override
        public int length() {
            return length;
        }

        @Override
        public State select(int[] which) {
            Row[] r = new Row[which.length];
            for (int i = 0; i < which.length; i++) {
                r[i] = rows[which[i]].copy();
            }
            close();
            return new Cache(r, length);
        }

        private boolean closed;

        /** Gives back the device memory at once instead of when the state is garbage collected. */
        @Override
        public void close() {
            if (!closed) {
                closed = true;
                for (Row row : rows) {
                    row.release();
                }
            }
        }

        @Override
        public long bytes() {
            long bytes = 0;
            for (Row row : rows) {
                bytes += row.bytes();
            }
            return bytes;
        }

        @Override
        public State fork() {
            Row[] r = new Row[rows.length];
            for (int i = 0; i < rows.length; i++) {
                r[i] = rows[i].copy();
            }
            return new Cache(r, length);
        }

        @Override
        public State truncate(int to) {
            if (to == length) {
                return this;
            }
            int dropped = length - to;
            for (Row row : rows) {
                if (dropped < 0 || dropped > row.lastN) {
                    throw new UnsupportedOperationException("a delta net's state can go back only over its last pass"
                            + " of 2 to " + MOST_KEPT + " tokens on the device");
                }
                int j = row.lastN - dropped;
                List<Tensor> eval = new ArrayList<>();
                for (Object layer : row.layers) {
                    if (layer instanceof RecurrentOnDevice r) {
                        r.beginTruncate(j, eval);
                    } else if (layer instanceof KvOnDevice k) {
                        k.truncate(j);
                    } else if (layer != null) {
                        throw new UnsupportedOperationException("a delta net's state cannot go back on the host");
                    }
                }
                if (!eval.isEmpty()) {
                    Tensor.evaluate(eval);
                }
                for (Object layer : row.layers) {
                    if (layer instanceof RecurrentOnDevice r) {
                        r.finishTruncate(j);
                    }
                }
                row.position -= dropped;
                row.lastN = 0;
                row.lastLogits = null;
                if (row.lastLogitsDevice != null) {
                    row.lastLogitsDevice.release();
                    row.lastLogitsDevice = null;
                }
                if (!row.hidden.isEmpty()) {
                    Tensor last = row.hidden.removeLast();
                    int rows = last.shape().dim(0) - dropped;
                    if (rows > 0) {
                        Tensor kept = last.slice(0, 0, rows);
                        Tensor.evaluate(List.of(kept));
                        row.hidden.add(kept);
                    }
                    last.release();
                }
            }
            length = to;
            return this;
        }
    }

    // ---------------------------------------------------------------- arithmetic

    private static void rmsNorm(float[] x, int o, int n, float[] w, float eps) {
        double ss = 0;
        for (int i = 0; i < n; i++) {
            ss += (double) x[o + i] * x[o + i];
        }
        float r = (float) (1 / Math.sqrt(ss / n + eps));
        for (int i = 0; i < n; i++) {
            x[o + i] = x[o + i] * r * w[i];
        }
    }

    /** {@code x / sqrt(sum x^2 + eps)}, as llama.cpp's build_gdn_l2_norm. */
    private static void l2Norm(float[] x, int o, int n, float eps) {
        double ss = 0;
        for (int i = 0; i < n; i++) {
            ss += (double) x[o + i] * x[o + i];
        }
        float r = (float) (1 / Math.sqrt(ss + eps));
        for (int i = 0; i < n; i++) {
            x[o + i] *= r;
        }
    }

    private static float silu(float v) {
        return v / (1 + (float) Math.exp(-v));
    }

    private static float sigmoid(float v) {
        return 1 / (1 + (float) Math.exp(-v));
    }

    private static float softplus(float v) {
        return v > 20 ? v : (float) Math.log1p(Math.exp(v));
    }
}
