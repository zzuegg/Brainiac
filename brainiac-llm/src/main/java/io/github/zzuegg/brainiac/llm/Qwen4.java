package io.github.zzuegg.brainiac.llm;

import io.github.zzuegg.brainiac.io.Gguf;
import io.github.zzuegg.brainiac.nn.HotCache;
import io.github.zzuegg.brainiac.tensor.DType;
import io.github.zzuegg.brainiac.tensor.Device;
import io.github.zzuegg.brainiac.tensor.Shape;
import io.github.zzuegg.brainiac.tensor.Tensor;
import io.github.zzuegg.brainiac.tensor.spi.GgmlBlocks;

import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.function.IntFunction;
import java.util.stream.IntStream;

/**
 * Qwen4 mixtures of experts (llama.cpp's {@code qwen4exp} architecture, such as Qwen4-35B-A3B)
 * from a GGUF file, for inference. Like Qwen3.5, three of every four blocks are gated delta nets
 * (linear attention with a recurrent state) and the fourth is full attention with a sigmoid
 * output gate; every block's feed-forward network is a mixture of experts with a gated shared
 * expert. Qwen4 adds:
 *
 * <ul>
 *   <li>hyper-connections: the residual is several parallel streams; before each token mixer and
 *       each feed-forward network a low-rank mixer normalizes them, gates them and averages them
 *       into the block's input, and the block's output is added back to every stream with a
 *       weight of its own. The last mixer replaces the output norm;</li>
 *   <li>per-layer n-gram embeddings: in one early block, rows of a large hashed table chosen by
 *       the last two and three tokens are gated into the streams, with a short dilated causal
 *       convolution after them;</li>
 *   <li>a sigmoid rather than SiLU gate on the delta nets' output.</li>
 * </ul>
 *
 * <p>The attention blocks attend to every earlier position. The reference attends only to the
 * 2048 or so its indexer picks, so the two agree exactly up to that many positions and differ
 * slightly beyond.
 *
 * <p>With the file of its multi-token-prediction block ({@code -Dbrainiac.llm.mtp=<file>}) the
 * model drafts its own next tokens ({@link SelfDrafting}); only a {@link #draftingState} keeps
 * what drafting needs, and only it can {@linkplain LanguageModel.State#truncate go back}, over
 * its last pass of up to 64 tokens.
 *
 * <p>The model runs on {@code device}, one sequence at a time, as llama.cpp's graph for this
 * architecture computes it. On the CPU the weights are read in place from the file in its
 * formats (see {@link Gguf#blocks}), so the model takes about its file size in memory. On a
 * GPU everything but the routed experts runs on the device, and the routed experts of as many
 * blocks as fit; when not all do, part of that memory instead holds the most used experts of the
 * other blocks. Such a block waits for the device once, to hand its expert input to the CPU,
 * which runs the experts the device does not hold.
 */
public final class Qwen4 implements LanguageModel, SelfDrafting, AutoCloseable {

    /** The GGUF {@code general.architecture} of these models. */
    public static final String ARCHITECTURE = "qwen4exp";

    /**
     * Prompt tokens per product, {@code -Dbrainiac.llm.chunk}: each weight is decoded once per
     * chunk. Also the most tokens per pass that keeps the logits of every token ({@link #nextAll}).
     */
    private static final int CHUNK = Integer.getInteger("brainiac.llm.chunk", 512);

    /** The share of a GPU's memory budget the model fills. */
    private static final double GPU_SHARE = 0.9;

    /** Left free on a GPU for the passes' states and intermediate values. */
    private static final long WORKSPACE = 5L << 29;

    /** The longest pass after which a drafting state can go back to any of its tokens. */
    private static final int MOST_KEPT = 64;

    /** Tokens per pass of the draft block. */
    private static final int DRAFT_CHUNK = 64;

    /** Up to this many tokens a pass, the CPU shares all their experts' products out at once. */
    private static final int FEW = 16;

    /** The share of the experts' GPU memory that goes to whole blocks when not all fit. */
    private static final double WHOLE_BLOCKS_SHARE = 0.78;

    /** Makes cached experts' copies beside the passes. */
    private static final ExecutorService EXPERT_LOADER = Executors.newFixedThreadPool(2, r -> {
        Thread t = new Thread(r, "brainiac-qwen4-expert-loader");
        t.setDaemon(true);
        return t;
    });    /**
     * The hyperparameters, from the file's {@code qwen4exp.*} keys.
     *
     * @param layers the blocks (without a multi-token-prediction block)
     * @param embd the width of a residual stream
     * @param heads the attention heads
     * @param kvHeads the key and value heads
     * @param headDim the width of an attention head
     * @param ropeDim the rotated values at the front of a head
     * @param ropeBase the rotary base
     * @param eps the norms' epsilon
     * @param convKernel the delta nets' convolution width
     * @param keyHeads the delta nets' key heads
     * @param keyDim the width of a delta net key head
     * @param valueHeads the delta nets' value heads
     * @param valueDim the width of a delta net value head
     * @param recurrent which blocks are delta nets
     * @param vocab the vocabulary size
     * @param experts the experts per block
     * @param expertsUsed the experts each token uses
     * @param expertScale a scale of the experts' weights, or 0 for none
     * @param streams the hyper-connection streams
     * @param rank the width of the hyper-connection mixers' low-rank step
     * @param pleLayer the block with the n-gram embeddings, or -1
     * @param pleNgram the longest n-gram hashed
     * @param plePerGram the table rows per n-gram length
     * @param pleKernel the n-gram embeddings' convolution width
     * @param pleEos the token that ends an n-gram window
     * @param pleHeadDim the width of a table row
     * @param pleMultipliers the hash multipliers per position in the window
     * @param pleOffsets the first table row of each hashed head
     * @param pleRows the table rows of each hashed head
     */
    public record Config(int layers, int embd, int heads, int kvHeads, int headDim, int ropeDim, double ropeBase,
            float eps, int convKernel, int keyHeads, int keyDim, int valueHeads, int valueDim, boolean[] recurrent,
            int vocab, int experts, int expertsUsed, float expertScale, int streams, int rank, int pleLayer,
            int pleNgram, int plePerGram, int pleKernel, int pleEos, int pleHeadDim, long[] pleMultipliers,
            long[] pleOffsets, long[] pleRows) {

        /** @return the width of the convolved query, key and value of a delta-net block */
        public int convDim() {
            return 2 * keyHeads * keyDim + valueHeads * valueDim;
        }

        /** @return the width of all residual streams together */
        public int wide() {
            return streams * embd;
        }

        /** @return the hashed heads of the n-gram embeddings, 0 without them */
        public int pleHeads() {
            return pleLayer < 0 ? 0 : (pleNgram - 1) * plePerGram;
        }

        /** @return the positions of n-gram convolution history */
        int pleHistory() {
            return (pleKernel - 1) * pleNgram;
        }
    }

    private final Gguf gguf;
    private final Config config;
    private final GgmlBlocks embed;
    private final GgmlBlocks pleTable;
    private final Proj output;
    private final Mixer head;
    private final Block[] blocks;
    private final Ple ple;
    private final Device device;
    /** The draft block, or {@code null} without one. */
    private final Qwen4Draft draft;
    /** The cached experts' weights, or {@code null} where each cached expert has tensors of its own. */
    private CopyStacks stacks;
    /** The blocks' path on a GPU, or {@code null} on the CPU. */
    private final Qwen4OnDevice onDevice;

    private Qwen4(Gguf gguf, Config config, GgmlBlocks embed, GgmlBlocks pleTable, Proj output, Mixer head,
            Block[] blocks, Ple ple, Qwen4Draft draft, Device device, long cacheBytes) {
        this.gguf = gguf;
        this.config = config;
        this.embed = embed;
        this.pleTable = pleTable;
        this.output = output;
        this.head = head;
        this.blocks = blocks;
        this.ple = ple;
        this.device = device;
        this.draft = draft;
        this.onDevice = device.equals(Device.cpu()) ? null : new Qwen4OnDevice(config, device, blocks, head,
                expertCache(cacheBytes, expertBlocksOnDevice(), device), stacks, draft);
    }

    /**
     * Whether {@link #load} reads this file.
     *
     * @param gguf an open GGUF file
     * @return {@code true} for the {@code qwen4exp} architecture
     */
    public static boolean reads(Gguf gguf) {
        return ARCHITECTURE.equals(gguf.architecture());
    }

    /**
     * Whether a path is a {@code .gguf} file (or the first of a split) of this architecture.
     *
     * @param path any model path
     * @return {@code true} for a {@code qwen4exp} GGUF file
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
     * Loads a model, with the draft block of {@code -Dbrainiac.llm.mtp=<file>} if set. The files
     * stay mapped until {@link #close}.
     *
     * @param path the {@code .gguf} file, or the first file of a split
     * @param device where the products run
     * @return the model
     */
    public static Qwen4 load(Path path, Device device) {
        return load(path, draftProperty(), device);
    }

    /**
     * Loads a model and the file of its multi-token-prediction block. The files stay mapped
     * until {@link #close}.
     *
     * @param path the {@code .gguf} file, or the first file of a split
     * @param draft the draft block's {@code .gguf} file, or {@code null} for none
     * @param device where the products run
     * @return the model
     */
    public static Qwen4 load(Path path, Path draft, Device device) {
        Gguf gguf = Gguf.open(path, true);
        try {
            return load(gguf, draft, device);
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
    public static Qwen4 load(Gguf gguf, Device device) {
        return load(gguf, draftProperty(), device);
    }

    /** The draft block's file of {@code -Dbrainiac.llm.mtp}, or null without one. */
    private static Path draftProperty() {
        String file = System.getProperty("brainiac.llm.mtp", "");
        return file.endsWith(".gguf") ? Path.of(file) : null;
    }

    private static Qwen4 load(Gguf gguf, Path draftFile, Device device) {
        if (!reads(gguf)) {
            throw new IllegalArgumentException("not a qwen4exp model: " + gguf.architecture());
        }
        Config c = config(gguf);
        GgmlBlocks embed = gguf.mapped("token_embd.weight");
        String outName = gguf.contains("output.weight") ? "output.weight" : "token_embd.weight";
        Proj output = new Proj(weight(gguf, outName, device), c.embd(), c.vocab(), device);
        Mixer head = Mixer.load(gguf, "output_hc_", c, device, false);
        Block[] blocks = new Block[c.layers()];
        Qwen4Draft draft = draftFile == null ? null : Qwen4Draft.load(draftFile, c, device);
        Placement placed = placeExperts(gguf, c, device, draft == null ? 0 : draftBytes(draft, c));
        for (int i = 0; i < c.layers(); i++) {
            blocks[i] = Block.load(gguf, c, i, device, i < placed.blocks());
        }
        GgmlBlocks table = null;
        Ple ple = null;
        if (c.pleLayer() >= 0) {
            table = gguf.mapped("per_layer_token_embd.weight");
            if (table.rows() != c.pleHeadDim()) {
                throw new IllegalArgumentException("per_layer_token_embd rows hold " + table.rows() + " values, not "
                        + c.pleHeadDim());
            }
            for (int h = 0; h < c.pleHeads(); h++) {
                if (c.pleOffsets()[h] + c.pleRows()[h] > table.cols()) {
                    throw new IllegalArgumentException("n-gram head " + h + " reaches past the table's "
                            + table.cols() + " rows");
                }
            }
            if (c.pleHeads() * c.pleHeadDim() != c.embd()) {
                throw new IllegalArgumentException(c.pleHeads() + " n-gram heads of " + c.pleHeadDim()
                        + " values do not make a width of " + c.embd());
            }
            ple = Ple.load(gguf, c, c.pleLayer(), device);
        }
        return new Qwen4(gguf, c, embed, table, output, head, blocks, ple, draft, device, placed.cacheBytes());
    }

    /**
     * What drafting will take on the device beyond the draft block's experts, which are there
     * already: its other weights, and the streams it waits to read.
     */
    private static long draftBytes(Qwen4Draft draft, Config c) {
        long bytes = 4L * c.wide() * CHUNK * 8;
        for (String name : draft.gguf().names()) {
            if (name.startsWith("blk." + c.layers() + ".") && !name.contains("_exps.")) {
                bytes += Qwen35.estimatedGpuBytes(draft.gguf(), name);
            }
        }
        return bytes;
    }

    /** The routed experts on the GPU: whole blocks, from the first on, and the bytes of a cache for the others. */
    private record Placement(int blocks, long cacheBytes) {
    }

    /**
     * Where the routed experts go. All of them on the GPU if they fit; else whole blocks in most
     * of what is free ({@code -Dbrainiac.llm.gpuExpertLayers} sets the number) and a cache of the
     * most used experts of the other blocks in the rest ({@code -Dbrainiac.llm.expertCache=false}
     * for none).
     */
    private static Placement placeExperts(Gguf g, Config c, Device device, long reserved) {
        if (device.equals(Device.cpu()) || !Tensor.zeros(Shape.of(1, 1), device).hasMatmulPackedIndexed()) {
            return new Placement(0, 0);
        }
        Device.Memory memory = device.memory().orElse(null);
        Integer asked = Integer.getInteger("brainiac.llm.gpuExpertLayers");
        if (memory == null || memory.budget() <= 0) {
            return new Placement(asked == null ? 0 : Math.clamp(asked, 0, c.layers()), 0);
        }
        long free = (long) (memory.budget() * GPU_SHARE) - memory.inUse() - WORKSPACE - reserved;
        for (String name : g.names()) {
            if (!name.contains("_exps.") && !name.startsWith("per_layer_token_embd") && !name.startsWith("token_embd")) {
                free -= Qwen35.estimatedGpuBytes(g, name);
            }
        }
        long experts = 0;
        for (int i = 0; i < c.layers(); i++) {
            experts += Qwen35.estimateLayerExperts(g, i);
        }
        boolean cached = !"false".equals(System.getProperty("brainiac.llm.expertCache")) && experts > free;
        long whole = cached ? (long) (free * WHOLE_BLOCKS_SHARE) : free;
        int most = asked == null ? c.layers() : Math.clamp(asked, 0, c.layers());
        long room = asked == null ? whole : free;
        int layers = 0;
        while (layers < most && room >= Qwen35.estimateLayerExperts(g, layers)) {
            room -= Qwen35.estimateLayerExperts(g, layers);
            free -= Qwen35.estimateLayerExperts(g, layers);
            layers++;
        }
        boolean rest = !"false".equals(System.getProperty("brainiac.llm.expertCache")) && layers < c.layers();
        return new Placement(layers, rest ? Math.max(0, free) : 0);
    }

    /**
     * The cached experts' weights in one stack for each of an expert's two matrices, a part per
     * copy, so that one product can run the experts of a block together.
     */
    record CopyStacks(Tensor gateUp, Tensor down, ArrayDeque<Integer> free) {
    }

    /** A copy on the GPU of expert {@code key}, numbered {@code block * experts + expert}; null if unpackable. */
    private ExpertCopy copyExpert(int key, Device device) {
        Tensor[] w = packedExpert(key, device);
        Tensor gateUp = w[0];
        Tensor down = w[1];
        CopyStacks into = stacks;
        if (into != null) {
            Integer slot;
            synchronized (into.free()) {
                slot = into.free().poll();
            }
            if (slot == null) {
                gateUp.release();
                down.release();
                throw new IllegalStateException("every place of the expert cache is taken");   // tried again later
            }
            Runnable back = () -> {
                synchronized (into.free()) {
                    into.free().add(slot);
                }
            };
            if (into.gateUp().setPackedPart(slot, gateUp) && into.down().setPackedPart(slot, down)) {
                ExpertCopy copy = new ExpertCopy(into.gateUp().packedPart(slot, gateUp.shape().dim(0)),
                        into.down().packedPart(slot, down.shape().dim(0)), slot, back);
                gateUp.release();
                down.release();
                return copy;
            }
            back.run();   // packed unlike the others: a copy of its own
        }
        ExpertCopy copy = new ExpertCopy(gateUp, down, -1, () -> {
        });
        Tensor.prefetchNow(List.of(gateUp, down));
        return copy;
    }

    /** Expert {@code key}'s gate and up joined and its down, packed for the device but not yet there. */
    private Tensor[] packedExpert(int key, Device device) {
        String p = "blk." + key / config.experts() + ".";
        int x = key % config.experts();
        Tensor gateUp = Experts.join(gguf, gguf.slice(p + "ffn_gate_exps.weight", x),
                gguf.slice(p + "ffn_up_exps.weight", x), device);
        String down = gguf.slice(p + "ffn_down_exps.weight", x);
        if (gateUp == null || !gguf.packable(down)) {
            throw new UnsupportedOperationException("expert " + x + " of " + p + " cannot be packed");
        }
        return new Tensor[] {gateUp, gguf.packedTransposed(down, device, null, true)};
    }

    /** The cache of the most used experts, or null when there is no memory for one. */
    private HotCache<Integer, ExpertCopy> expertCache(long bytes, int fullBlocks, Device device) {
        long cachedBlocks = config.layers() - fullBlocks;
        if (bytes <= 0 || cachedBlocks <= 0) {
            return null;
        }
        long[] size = new long[config.layers()];
        for (int i = 0; i < size.length; i++) {
            size[i] = Qwen35.estimateLayerExperts(gguf, i) * 11 / 10 / config.experts();
        }
        Tensor[] like = packedExpert(fullBlocks * config.experts(), device);
        long gateBytes = like[0].packedPartBytes();
        long downBytes = like[1].packedPartBytes();
        if (gateBytes > 0 && downBytes > 0) {
            int count = (int) Math.min(bytes / (gateBytes + downBytes), cachedBlocks * config.experts());
            Tensor gateUp = count > 0 ? like[0].packedStack(count) : null;
            Tensor down = gateUp == null ? null : like[1].packedStack(count);
            if (down != null) {
                ArrayDeque<Integer> free = new ArrayDeque<>(count);
                for (int i = 0; i < count; i++) {
                    free.add(i);
                }
                stacks = new CopyStacks(gateUp, down, free);
                Arrays.fill(size, gateBytes + downBytes);
            } else if (gateUp != null) {
                gateUp.release();
            }
        }
        like[0].release();
        like[1].release();
        // refreshed between passes only (see Qwen4OnDevice), never by a use
        return new HotCache<>(bytes, key -> size[key / config.experts()], key -> copyExpert(key, device),
                ExpertCopy::release, Long.MAX_VALUE, Long.MAX_VALUE, Math.max(1, bytes / 8), EXPERT_LOADER);
    }

    /** The cache of experts on the GPU, or null. */
    HotCache<Integer, ExpertCopy> cachedExperts() {
        return onDevice == null ? null : onDevice.cache();
    }

    /** Whether the cached experts' weights are places in stacks, which short passes run together. */
    boolean cachesInStacks() {
        return stacks != null;
    }

    /** What the GPU holds of the routed experts. */
    String expertPlacement() {
        HotCache<Integer, ExpertCopy> cache = cachedExperts();
        return "experts of " + expertBlocksOnDevice() + " blocks on the GPU" + (cache == null ? "" : ", " + cache);
    }

    /** The blocks whose routed experts run on the GPU. */
    int expertBlocksOnDevice() {
        int n = 0;
        for (Block b : blocks) {
            n += b.ffn().stackedGateUp() != null ? 1 : 0;
        }
        return n;
    }

    /** @return the hyperparameters */
    public Config config() {
        return config;
    }

    @Override
    public int vocabSize() {
        return config.vocab();
    }

    @Override
    public State newState(int batch) {
        return new Cache(config, batch);
    }

    @Override
    public boolean drafts() {
        return draft != null;
    }

    @Override
    public State draftingState() {
        if (draft == null) {
            throw new UnsupportedOperationException("this model was loaded without a draft block");
        }
        Cache c = new Cache(config, 1);
        c.model = this;
        c.rows[0].draft = new Row(1);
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
        int total = 0;
        for (Tensor t : row.hidden) {
            total += t.shape().dim(0);
        }
        if (total == 0 || total != tokens.length) {
            throw new IllegalArgumentException(tokens.length + " tokens for " + total + " states");
        }
        row.draft.cutAttention(0, row.draftLength);
        int at = row.hiddenStart;
        int offset = 0;
        float[] logits = null;
        for (Tensor chunk : row.hidden) {
            int rows = chunk.shape().dim(0);
            for (int from = 0; from < rows; from += DRAFT_CHUNK) {
                int to = Math.min(rows, from + DRAFT_CHUNK);
                Tensor part = from == 0 && to == rows ? chunk : chunk.slice(0, from, to).copy();
                int[] ids = Arrays.copyOfRange(tokens, offset, offset + to - from);
                logits = draftPass(row, part, ids, at + offset, best, offset + to - from == total);
                if (part != chunk) {
                    part.release();
                }
                offset += to - from;
            }
            chunk.release();
        }
        row.hidden.clear();
        row.draftLength = row.draft.attentionLength(0);
        row.draftNext = at + total;
        return logits;
    }

    @Override
    public float[] draftNext(State state, int token) {
        Row row = draftRow(state);
        return draftPass(row, row.draftHidden, new int[] {token}, row.draftNext++, false, true);
    }

    @Override
    public int draftNextBest(State state, int token) {
        Row row = draftRow(state);
        return (int) draftPass(row, row.draftHidden, new int[] {token}, row.draftNext++, true, true)[0];
    }

    @Override
    public void draftRewind(State state) {
        Row row = draftRow(state);
        row.draft.cutAttention(0, row.draftLength);
    }

    private Row draftRow(State state) {
        Row row = ((Cache) state).rows[0];
        if (row.draft == null || draft == null) {
            throw new IllegalArgumentException("not a drafting state of this model");
        }
        return row;
    }

    /**
     * The draft block over pairs of streams {@code h} {@code [n, streams * embd]} and the tokens
     * after them, from position {@code at}. With {@code want}, the guess after the last (its
     * logits, or with {@code best} only the best token's index), keeping the block's streams
     * there for the next step; else null.
     */
    private float[] draftPass(Row row, Tensor h, int[] tokens, int at, boolean best, boolean want) {
        Config c = config;
        int n = tokens.length;
        int d = c.embd();
        int s = c.streams();
        int w = c.wide();
        // the token's embedding, once per stream: [n * streams, embd]
        float[] e = new float[n * w];
        float[] one = new float[d];
        for (int t = 0; t < n; t++) {
            embed.decodeRow(tokens[t], one);
            rmsNorm(one, 0, d, draft.enorm(), 0, c.eps());
            for (int j = 0; j < s; j++) {
                System.arraycopy(one, 0, e, t * w + j * d, d);
            }
        }
        row.draft.position = at;
        if (onDevice != null) {
            return onDevice.draft(this, row, h, e, n, best, want);
        }
        float[] streams = h.toArray();
        for (int t = 0; t < n; t++) {
            rmsNorm(streams, t * w, w, draft.hnorm(), 0, c.eps());
        }
        float[] joined = new float[n * s * 2 * d];
        for (int i = 0; i < n * s; i++) {
            System.arraycopy(e, i * d, joined, i * 2 * d, d);
            System.arraycopy(streams, i * d, joined, i * 2 * d + d, d);
        }
        float[] res = draft.eh().apply(joined, n * s);
        draft.block().forward(res, n, row.draft, 0, c);
        if (!want) {
            return null;
        }
        float[] last = Arrays.copyOfRange(res, (n - 1) * w, n * w);
        row.draftHidden = Tensor.of(Shape.of(1, w), last, Device.cpu());
        float[] logits = output.apply(draft.head().mix(last, 1, c).mixed(), 1);
        if (!best) {
            return logits;
        }
        int top = 0;
        for (int i = 1; i < logits.length; i++) {
            top = logits[i] > logits[top] ? i : top;
        }
        return new float[] {top};
    }

    /** Goes back to just after the first {@code j} tokens of the last pass. */
    private void rewind(Row row, int j) {
        Config c = config;
        int dropped = row.lastN - j;
        for (int i = 0; i < blocks.length; i++) {
            if (blocks[i].delta() == null) {
                row.cutAttention(i, row.attentionLength(i) - dropped);
            } else if (onDevice != null) {
                onDevice.rewind(i, row.deltaOnDevice(i, c, device), j);
            } else {
                blocks[i].delta().rewind(row.delta(i, c), j, c);
            }
        }
        if (row.pleAll != null) {
            System.arraycopy(row.pleAll, j * c.wide(), row.pleHistory, 0, row.pleHistory.length);
            row.pleAll = null;
        }
        row.recent = row.recentBefore;
        row.remember(Arrays.copyOf(row.lastIds, j), c);
        row.position -= dropped;
        row.lastLogits = null;
        row.lastN = 0;
        if (!row.hidden.isEmpty()) {
            Tensor last = row.hidden.removeLast();
            int rows = last.shape().dim(0) - dropped;
            if (rows > 0) {
                Tensor kept = last.slice(0, 0, rows).copy();
                Tensor.evaluate(List.of(kept));
                row.hidden.add(kept);
            }
            last.release();
        }
    }

    @Override
    public Tensor next(State state, int[][] tokens, boolean[][] padding) {
        Cache cache = (Cache) state;
        if (tokens.length != cache.rows.length) {
            throw new IllegalArgumentException(tokens.length + " sequences for a state of " + cache.rows.length);
        }
        float[] logits = new float[tokens.length * config.vocab()];
        for (int b = 0; b < tokens.length; b++) {
            List<Integer> real = new ArrayList<>();
            for (int t = 0; t < tokens[b].length; t++) {
                if (padding == null || !padding[b][t]) {
                    real.add(tokens[b][t]);
                }
            }
            Row row = cache.rows[b];
            float[] last = null;
            for (int from = 0; from < real.size(); from += CHUNK) {
                int[] ids = real.subList(from, Math.min(real.size(), from + CHUNK)).stream().mapToInt(Integer::intValue)
                        .toArray();
                last = forward(row, ids, false);
            }
            if (last == null) {
                last = row.lastLogits == null ? new float[config.vocab()] : row.lastLogits;
            }
            row.lastLogits = last;
            System.arraycopy(last, 0, logits, b * config.vocab(), config.vocab());
        }
        cache.length += tokens[0].length;
        return Tensor.of(Shape.of(tokens.length, config.vocab()), logits, Device.cpu());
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
        int steps = tokens[0].length;
        int v = config.vocab();
        float[] logits = new float[tokens.length * steps * v];
        for (int b = 0; b < tokens.length; b++) {
            Row row = cache.rows[b];
            for (int from = 0; from < steps; from += CHUNK) {
                int[] ids = Arrays.copyOfRange(tokens[b], from, Math.min(steps, from + CHUNK));
                float[] all = forward(row, ids, true);
                System.arraycopy(all, 0, logits, (b * steps + from) * v, all.length);
                row.lastLogits = Arrays.copyOfRange(all, all.length - v, all.length);
            }
        }
        cache.length += steps;
        return Tensor.of(Shape.of(tokens.length, steps, v), logits, Device.cpu());
    }

    /** Reads {@code ids} after what {@code row} read; the logits after the last, or after each. */
    private float[] forward(Row row, int[] ids, boolean each) {
        Config c = config;
        int n = ids.length;
        row.lastN = row.keeps(n) ? n : 0;
        row.lastIds = ids;
        row.recentBefore = row.recent;
        row.pleAll = null;
        if (row.draft != null && row.hidden.isEmpty()) {
            row.hiddenStart = row.position;
        }
        int d = c.embd();
        int s = c.streams();
        // the streams start as copies of the embedding: [n, streams, embd]
        float[] res = new float[n * s * d];
        float[] e = new float[d];
        for (int t = 0; t < n; t++) {
            embed.decodeRow(ids[t], e);
            for (int j = 0; j < s; j++) {
                System.arraycopy(e, 0, res, (t * s + j) * d, d);
            }
        }
        if (onDevice != null) {
            float[] out = onDevice.forward(this, row, res, ids, each);
            row.remember(ids, c);
            row.position += n;
            return out;
        }
        for (int i = 0; i < blocks.length; i++) {
            if (i == c.pleLayer()) {
                addNgrams(res, ids, row);
            }
            blocks[i].forward(res, n, row, i, c);
        }
        row.remember(ids, c);
        if (row.draft != null) {
            row.hidden.add(Tensor.of(Shape.of(n, s * d), res, Device.cpu()));
        }
        int rows = each ? n : 1;
        float[] last = Arrays.copyOfRange(res, (n - rows) * s * d, n * s * d);
        float[] h = head.mix(last, rows, c).mixed();
        float[] out = output.apply(h, rows);
        row.position += n;
        return out;
    }

    /** Adds the n-gram embeddings of {@code ids} to the streams {@code res}. */
    void addNgrams(float[] res, int[] ids, Row row) {
        ple.forward(res, ids.length, ngramRows(row, ids), pleTable, row, config);
    }

    Block[] blocks() {
        return blocks;
    }

    Mixer head() {
        return head;
    }

    Proj output() {
        return output;
    }

    /**
     * The n-gram table rows of each new token, {@code [n, heads]}: for each window length from
     * two up, the tokens' products with the multipliers combined by exclusive or, modulo each
     * head's row count (llama.cpp's llm_graph_input_qwen4exp_ple). A missing or end-of-text
     * token in the window, and every one before it, counts as end of text.
     */
    long[] ngramRows(State state, int[] ids) {
        return ngramRows(((Cache) state).rows[0], ids);
    }

    private long[] ngramRows(Row row, int[] ids) {
        Config c = config;
        int n = ids.length;
        int g = c.pleNgram();
        int heads = c.pleHeads();
        long[] rows = new long[n * heads];
        long[] ctx = new long[g];
        for (int i = 0; i < n; i++) {
            ctx[0] = ids[i];
            boolean cut = false;
            for (int back = 1; back < g; back++) {
                int at = i - back;
                int tok = cut ? -1 : at >= 0 ? ids[at] : row.before(-at, c);
                cut = cut || tok < 0 || tok == c.pleEos();
                ctx[back] = cut ? c.pleEos() : tok;
            }
            for (int len = 2; len <= g; len++) {
                long mixed = ctx[0] * c.pleMultipliers()[0];
                for (int j = 1; j < len; j++) {
                    mixed ^= ctx[j] * c.pleMultipliers()[j];
                }
                int base = (len - 2) * c.plePerGram();
                for (int k = 0; k < c.plePerGram(); k++) {
                    int h = base + k;
                    rows[i * heads + h] = Long.remainderUnsigned(mixed, c.pleRows()[h]) + c.pleOffsets()[h];
                }
            }
        }
        return rows;
    }

    @Override
    public void close() {
        if (cachedExperts() != null) {
            cachedExperts().clear();
        }
        if (stacks != null) {
            stacks.gateUp().release();
            stacks.down().release();
        }
        if (draft != null) {
            draft.close();
        }
        gguf.close();
    }

    @Override
    public String toString() {
        int linear = 0;
        for (boolean r : config.recurrent()) {
            linear += r ? 1 : 0;
        }
        return "Qwen4[" + config.layers() + " blocks (" + linear + " delta net), width " + config.embd() + " x "
                + config.streams() + " streams, " + config.expertsUsed() + " of " + config.experts() + " experts, "
                + gguf.format("blk.0.ffn_down_exps.weight")
                + (onDevice == null ? "" : ", " + expertPlacement()) + "]";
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
        int experts = num(m, a + "expert_count");
        int used = num(m, a + "expert_used_count");
        float scale = m.get(a + "expert_weights_scale") instanceof Number f ? f.floatValue() : 0;
        int streams = num(m, a + "hyper_connection.count");
        if (streams < 2) {
            throw new IllegalArgumentException(a + "hyper_connection.count must be above 1, got " + streams);
        }
        int rank = num(m, a + "hyper_connection.low_rank");
        int pleLayer = -1;
        int ngram = 0;
        int perGram = 0;
        int kernel = 0;
        int eos = 0;
        int pleDim = 0;
        long[] multipliers = new long[0];
        long[] offsets = new long[0];
        long[] sizes = new long[0];
        if (m.get(a + "ple.layers") instanceof List<?> ples && !ples.isEmpty()) {
            if (ples.size() != 1) {
                throw new IllegalArgumentException("only one n-gram embedding block is supported, the file lists "
                        + ples.size());
            }
            pleLayer = ((Number) ples.getFirst()).intValue();
            if (pleLayer >= layers || !recurrent[pleLayer]) {
                throw new IllegalArgumentException("the n-gram embeddings' block " + pleLayer
                        + " is not a delta net block");
            }
            ngram = num(m, a + "ple.ngram_size");
            perGram = num(m, a + "ple.heads_per_ngram");
            kernel = num(m, a + "ple.conv_kernel");
            eos = num(m, a + "ple.eos_token_id");
            pleDim = num(m, a + "embedding_length_per_layer_input");
            if (ngram < 2 || perGram < 1 || kernel < 1 || pleDim < 1) {
                throw new IllegalArgumentException("bad n-gram embedding sizes: n-gram " + ngram + ", " + perGram
                        + " heads each, kernel " + kernel + ", width " + pleDim);
            }
            int heads2 = (ngram - 1) * perGram;
            multipliers = longs(m, a + "ple.layer_multipliers", ngram);
            offsets = longs(m, a + "ple.head_offsets", heads2);
            sizes = longs(m, a + "ple.head_vocab_sizes", heads2);
            for (int h = 0; h < heads2; h++) {
                if (sizes[h] < 1 || offsets[h] < 0 || offsets[h] + sizes[h] > Integer.MAX_VALUE) {
                    throw new IllegalArgumentException("n-gram head " + h + " has a bad row range");
                }
            }
        }
        return new Config(layers, embd, heads, kvHeads, headDim, ropeDim, base, eps, num(m, a + "ssm.conv_kernel"),
                keyHeads, keyDim, valueHeads, valueDim, recurrent, vocab, experts, used, scale, streams, rank,
                pleLayer, ngram, perGram, kernel, eos, pleDim, multipliers, offsets, sizes);
    }

    private static int num(Map<String, Object> m, String key) {
        Object v = m.get(key);
        if (v instanceof List<?> list) {
            v = list.get(0);
        }
        if (!(v instanceof Number num)) {
            throw new IllegalArgumentException("missing " + key);
        }
        return num.intValue();
    }

    private static long[] longs(Map<String, Object> m, String key, int least) {
        if (!(m.get(key) instanceof List<?> list) || list.size() < least) {
            throw new IllegalArgumentException(key + " needs at least " + least + " values");
        }
        long[] out = new long[least];
        for (int i = 0; i < least; i++) {
            out[i] = ((Number) list.get(i)).longValue();
        }
        return out;
    }

    /** A weight as {@code [in, out]} on {@code device}: in place over the file on the CPU. */
    private static Tensor weight(Gguf g, String name, Device device) {
        if (device.equals(Device.cpu())) {
            return g.blocks(name);
        }
        if (g.packable(name)) {
            return g.packedTransposed(name, device);
        }
        return g.tensor(name, device, DType.FLOAT32).transpose();
    }

    private static float[] floats(Gguf g, String name) {
        return g.tensor(name, Device.cpu(), DType.FLOAT32).toArray();
    }

    // ---------------------------------------------------------------- products

    /** A projection {@code x W}: {@code x} on the host, the product on the model's device. */
    record Proj(Tensor w, int in, int out, Device device) {

        static Proj of(Gguf g, String name, Device device) {
            Shape s = g.shape(name);
            return new Proj(weight(g, name, device), s.dim(1), s.dim(0), device);
        }

        float[] apply(float[] x, int rows) {
            return Tensor.of(Shape.of(rows, in), x, device).matmul(w).toArray();
        }
    }

    // ---------------------------------------------------------------- hyper-connections

    /** What a mixer gives: the block's input {@code [n, embd]} and each stream's weight {@code [n, streams]}. */
    record Mixed(float[] mixed, float[] inject) {
    }

    /**
     * A hyper-connection mixer (llama.cpp's build_hc_mix): each stream RMS-normalized with its own
     * gains, a low-rank SiLU step to a sigmoid gate per value, and the gated streams averaged;
     * the same low-rank step also gives the weight each stream adds the block's output with.
     */
    record Mixer(float[] norm, Proj down, Proj up, Proj inject, int rank) {

        /**
         * Reads a mixer's weights {@code <prefix>norm}, {@code down} (or {@code down_inject}, the
         * down and inject rows in one matrix), {@code up} and {@code inject}.
         */
        static Mixer load(Gguf g, String prefix, Config c, Device device, boolean injects) {
            float[] norm = floats(g, prefix + "norm.weight");
            if (norm.length != c.wide()) {
                throw new IllegalArgumentException(prefix + "norm has " + norm.length + " values, not " + c.wide());
            }
            Proj up = Proj.of(g, prefix + "up.weight", device);
            if (g.contains(prefix + "down_inject.weight")) {
                Proj both = Proj.of(g, prefix + "down_inject.weight", device);
                return new Mixer(norm, both, up, null, both.out() - c.streams());
            }
            Proj down = Proj.of(g, prefix + "down.weight", device);
            return new Mixer(norm, down, up, injects ? Proj.of(g, prefix + "inject.weight", device) : null,
                    down.out());
        }

        Mixed mix(float[] res, int n, Config c) {
            int d = c.embd();
            int s = c.streams();
            int w = c.wide();
            float[] xn = res.clone();
            for (int r = 0; r < n * s; r++) {
                rmsNorm(xn, r * d, d, norm, r % s * d, c.eps());
            }
            float[] lo = down.apply(xn, n);
            int lw = down.out();
            float scale = 1f / s;
            float[] inj = null;
            if (lw > rank) {
                inj = new float[n * s];
                for (int t = 0; t < n; t++) {
                    for (int j = 0; j < s; j++) {
                        inj[t * s + j] = lo[t * lw + rank + j] * scale;
                    }
                }
            } else if (inject != null) {
                inj = inject.apply(xn, n);
                for (int i = 0; i < inj.length; i++) {
                    inj[i] *= scale;
                }
            }
            float[] act = new float[n * rank];
            for (int t = 0; t < n; t++) {
                for (int i = 0; i < rank; i++) {
                    act[t * rank + i] = silu(lo[t * lw + i] * scale);
                }
            }
            float[] gate = up.apply(act, n);
            float[] mixed = new float[n * d];
            for (int t = 0; t < n; t++) {
                for (int j = 0; j < s; j++) {
                    int o = t * w + j * d;
                    for (int i = 0; i < d; i++) {
                        mixed[t * d + i] += xn[o + i] * sigmoid(gate[o + i]);
                    }
                }
                for (int i = 0; i < d; i++) {
                    mixed[t * d + i] *= scale;
                }
            }
            return new Mixed(mixed, inj);
        }
    }

    /**
     * Adds a block's output to every stream, each with weight {@code 2 sigmoid(inject)}
     * (llama.cpp's build_hc_combine): a zero injection is a plain residual.
     */
    private static void combine(float[] res, float[] out, float[] inject, int n, Config c) {
        int d = c.embd();
        int s = c.streams();
        for (int t = 0; t < n; t++) {
            for (int j = 0; j < s; j++) {
                float w = 2 * sigmoid(inject[t * s + j]);
                int o = (t * s + j) * d;
                for (int i = 0; i < d; i++) {
                    res[o + i] += w * out[t * d + i];
                }
            }
        }
    }

    // ---------------------------------------------------------------- n-gram embeddings

    /**
     * The per-layer n-gram embeddings (llama.cpp's build_ple): the token's hashed table rows,
     * side by side, give a key per stream and one value; each stream's normalized dot product
     * with its key gates the value into it, and a depthwise causal convolution (dilated by the
     * n-gram length) of the normalized gated values, after SiLU, adds to it as well.
     */
    private record Ple(Proj key, Proj value, float[] normKey, float[] normQuery, float[] normConv, float[] conv) {

        static Ple load(Gguf g, Config c, int layer, Device device) {
            String p = "blk." + layer + ".";
            float[] conv = floats(g, p + "ple_conv1d.weight");
            if (conv.length != c.pleKernel() * c.wide()) {
                throw new IllegalArgumentException("ple_conv1d has " + conv.length + " values, not "
                        + c.pleKernel() * c.wide());
            }
            return new Ple(Proj.of(g, p + "ple_key.weight", device), Proj.of(g, p + "ple_value.weight", device),
                    floats(g, p + "ple_norm_key.weight"), floats(g, p + "ple_norm_query.weight"),
                    floats(g, p + "ple_norm_conv.weight"), conv);
        }

        void forward(float[] res, int n, long[] rows, GgmlBlocks table, Row row, Config c) {
            int d = c.embd();
            int s = c.streams();
            int w = c.wide();
            int heads = c.pleHeads();
            int hd = c.pleHeadDim();
            float[] emb = new float[n * heads * hd];
            float[] r = new float[hd];
            for (int i = 0; i < n * heads; i++) {
                table.decodeRow((int) rows[i], r);
                System.arraycopy(r, 0, emb, i * hd, hd);
            }
            float[] k = key.apply(emb, n);
            float[] v = value.apply(emb, n);
            float[] q = res.clone();
            for (int i = 0; i < n * s; i++) {
                rmsNorm(k, i * d, d, normKey, i % s * d, c.eps());
                rmsNorm(q, i * d, d, normQuery, i % s * d, c.eps());
            }
            float[] gated = new float[n * w];
            float root = (float) (1 / Math.sqrt(d));
            for (int t = 0; t < n; t++) {
                for (int j = 0; j < s; j++) {
                    int o = (t * s + j) * d;
                    float dot = 0;
                    for (int i = 0; i < d; i++) {
                        dot += k[o + i] * q[o + i];
                    }
                    dot *= root;
                    float mag = (float) Math.sqrt(Math.max(Math.abs(dot), 1e-6f));
                    float gate = sigmoid(Math.signum(dot) * mag);
                    for (int i = 0; i < d; i++) {
                        gated[o + i] = v[t * d + i] * gate;
                    }
                }
            }
            float[] normed = gated.clone();
            for (int i = 0; i < n * s; i++) {
                rmsNorm(normed, i * d, d, normConv, i % s * d, c.eps());
            }
            // the convolution reads the history of earlier passes, then this one's inputs
            int kern = c.pleKernel();
            int dil = c.pleNgram();
            int hist = c.pleHistory();
            float[] past = row.pleHistory(c);
            float[] all = new float[(hist + n) * w];
            System.arraycopy(past, 0, all, 0, hist * w);
            System.arraycopy(normed, 0, all, hist * w, n * w);
            IntStream channels = IntStream.range(0, Math.ceilDiv(w, 256));
            (n > 1 ? channels.parallel() : channels).forEach(block -> {
                for (int ch = 256 * block; ch < Math.min(w, 256 * block + 256); ch++) {
                    for (int t = 0; t < n; t++) {
                        float sum = 0;
                        for (int kk = 0; kk < kern; kk++) {
                            sum += conv[ch * kern + kk] * all[(hist + t - (kern - 1 - kk) * dil) * w + ch];
                        }
                        res[t * w + ch] += gated[t * w + ch] + silu(sum);
                    }
                }
            });
            System.arraycopy(all, n * w, past, 0, hist * w);
            if (row.keeps(n)) {
                row.pleAll = all;
            }
        }
    }

    // ---------------------------------------------------------------- blocks

    record Block(Mixer attnMix, Mixer ffnMix, Attention attention, DeltaNet delta, Experts ffn) {

        static Block load(Gguf g, Config c, int i, Device device, boolean expertsOnDevice) {
            String p = "blk." + i + ".";
            return new Block(Mixer.load(g, p + "hc_attn_", c, device, true), Mixer.load(g, p + "hc_ffn_", c, device, true),
                    c.recurrent()[i] ? null : Attention.load(g, p, device),
                    c.recurrent()[i] ? DeltaNet.load(g, p, device) : null, Experts.load(g, c, p, device, expertsOnDevice));
        }

        void forward(float[] res, int n, Row row, int layer, Config c) {
            Mixed a = attnMix.mix(res, n, c);
            float[] y = delta != null ? delta.forward(a.mixed(), n, row.delta(layer, c), row.keeps(n), c)
                    : attention.forward(a.mixed(), n, row.attention(layer), row.position, c);
            combine(res, y, a.inject(), n, c);
            Mixed f = ffnMix.mix(res, n, c);
            combine(res, ffn.apply(f.mixed(), n, c), f.inject(), n, c);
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

    /**
     * A mixture of SwiGLU experts (llama.cpp's build_moe_ffn): a softmax over the router's
     * logits picks the top {@code expertsUsed}, whose weights are renormalized to sum to one;
     * a shared expert, gated per token by {@code sigmoid(x . gate_inp_shexp)}, adds to every token.
     */
    record Experts(Proj router, Proj[] gate, Proj[] up, Proj[] down, Proj sharedGate, Proj sharedUp,
            Proj sharedDown, float[] sharedWeight, Tensor stackedGateUp, Tensor stackedDown) {

        static Experts load(Gguf g, Config c, String p, Device device, boolean onDevice) {
            int e = c.experts();
            if (g.contains(p + "ffn_gate_up_exps.weight")) {
                throw new IllegalArgumentException("joined gate and up experts are not supported");
            }
            Proj[] gate = new Proj[e];
            Proj[] up = new Proj[e];
            Proj[] down = new Proj[e];
            // the routed experts are most of the model: those that do not fit the GPU are read in place
            Device host = Device.cpu();
            for (int x = 0; x < e; x++) {
                gate[x] = Proj.of(g, g.slice(p + "ffn_gate_exps.weight", x), host);
                up[x] = Proj.of(g, g.slice(p + "ffn_up_exps.weight", x), host);
                down[x] = Proj.of(g, g.slice(p + "ffn_down_exps.weight", x), host);
            }
            Tensor gateUps = null;
            Tensor downs = null;
            if (onDevice) {
                gateUps = stacked(c, x -> join(g, g.slice(p + "ffn_gate_exps.weight", x),
                        g.slice(p + "ffn_up_exps.weight", x), device));
                downs = gateUps == null ? null : stacked(c, x -> {
                    String name = g.slice(p + "ffn_down_exps.weight", x);
                    return g.packable(name) ? g.packedTransposed(name, device, null, true) : null;
                });
                if (downs == null && gateUps != null) {
                    gateUps.release();
                    gateUps = null;
                }
            }
            boolean shared = g.contains(p + "ffn_up_shexp.weight");
            return new Experts(Proj.of(g, p + "ffn_gate_inp.weight", device), gate, up, down,
                    shared ? Proj.of(g, p + "ffn_gate_shexp.weight", device) : null,
                    shared ? Proj.of(g, p + "ffn_up_shexp.weight", device) : null,
                    shared ? Proj.of(g, p + "ffn_down_shexp.weight", device) : null,
                    shared ? floats(g, p + "ffn_gate_inp_shexp.weight") : null, gateUps, downs);
        }

        /** Expert {@code gate | up} side by side, to be one product; null when they cannot be. */
        static Tensor join(Gguf g, String gate, String up, Device device) {
            if (!g.packable(gate) || !g.packable(up)) {
                return null;
            }
            Tensor a = g.packedTransposed(gate, device, null, true);
            Tensor b = g.packedTransposed(up, device, null, true);
            Tensor joined = Tensor.concatPacked(true, a, b);
            a.release();
            b.release();
            return joined;
        }

        /** One matrix per expert, stacked into one on the GPU for a product that picks them by index. */
        private static Tensor stacked(Config c, IntFunction<Tensor> expert) {
            Tensor[] parts = IntStream.range(0, c.experts()).parallel().mapToObj(expert).toArray(Tensor[]::new);
            if (Arrays.stream(parts).anyMatch(Objects::isNull)) {
                return null;
            }
            Tensor all = Tensor.stackPacked(parts);
            for (Tensor part : parts) {
                part.release();
            }
            if (all != null) {
                Tensor.prefetchNow(List.of(all));
            }
            return all;
        }

        float[] apply(float[] h, int n, Config c) {
            int d = c.embd();
            float[] out = routed(h, router.apply(h, n), n, c);
            if (sharedUp != null) {
                float[] s = sharedDown.apply(swiglu(sharedGate.apply(h, n), sharedUp.apply(h, n)), n);
                for (int t = 0; t < n; t++) {
                    float dot = 0;
                    for (int i = 0; i < d; i++) {
                        dot += h[t * d + i] * sharedWeight[i];
                    }
                    float gate = sigmoid(dot);
                    for (int i = 0; i < d; i++) {
                        out[t * d + i] += gate * s[t * d + i];
                    }
                }
            }
            return out;
        }

        /** The rows of {@code h} that {@code tokens} name. */
        private static float[] rows(float[] h, List<Integer> tokens, int d) {
            float[] rows = new float[tokens.size() * d];
            for (int r = 0; r < tokens.size(); r++) {
                System.arraycopy(h, tokens.get(r) * d, rows, r * d, d);
            }
            return rows;
        }

        private static List<Tensor> weightsOf(Proj[] of, int[] experts) {
            return Arrays.stream(experts).mapToObj(x -> of[x].w()).toList();
        }

        /** {@code silu(gate) * up} of expert {@code x}, in one pass over its weights where the CPU can. */
        private float[] raised(int x, float[] rows, int m) {
            Tensor input = Tensor.of(Shape.of(m, gate[x].in()), rows, Device.cpu());
            if (input.hasMatmulPackedGated() && gate[x].w().isPacked() && up[x].w().isPacked()) {
                return input.matmulPackedGated(gate[x].w(), null, up[x].w(), null, 0).toArray();
            }
            return swiglu(gate[x].apply(rows, m), up[x].apply(rows, m));
        }

        /** The routed experts' weighted outputs for the rows of {@code h}, chosen by the router's logits. */
        float[] routed(float[] h, float[] logits, int n, Config c) {
            return run(h, n, route(logits, n, c), null, c);
        }

        /** Which tokens each expert reads, and with what weight, by the router's logits {@code [n, experts]}. */
        static Picks route(float[] logits, int n, Config c) {
            int e = c.experts();
            int k = c.expertsUsed();
            List<List<Integer>> tokens = new ArrayList<>();
            List<List<Float>> weights = new ArrayList<>();
            for (int x = 0; x < e; x++) {
                tokens.add(new ArrayList<>());
                weights.add(new ArrayList<>());
            }
            float[] p = new float[e];
            for (int t = 0; t < n; t++) {
                float max = Float.NEGATIVE_INFINITY;
                for (int x = 0; x < e; x++) {
                    max = Math.max(max, logits[t * e + x]);
                }
                float sum = 0;
                for (int x = 0; x < e; x++) {
                    p[x] = (float) Math.exp(logits[t * e + x] - max);
                    sum += p[x];
                }
                int[] top = new int[k];
                boolean[] taken = new boolean[e];
                float chosen = 0;
                for (int j = 0; j < k; j++) {
                    int best = -1;
                    for (int x = 0; x < e; x++) {
                        if (!taken[x] && (best < 0 || p[x] > p[best])) {
                            best = x;
                        }
                    }
                    taken[best] = true;
                    top[j] = best;
                    chosen += p[best] / sum;
                }
                chosen = Math.max(chosen, 6.103515625e-5f);
                for (int j = 0; j < k; j++) {
                    float w = p[top[j]] / sum / chosen;
                    tokens.get(top[j]).add(t);
                    weights.get(top[j]).add(c.expertScale() != 0 ? w * c.expertScale() : w);
                }
            }
            return new Picks(tokens, weights);
        }

        /**
         * The weighted outputs of the picked experts for the rows of {@code h}; those marked in
         * {@code skip} (which may be null) are left out.
         */
        float[] run(float[] h, int n, Picks picks, boolean[] skip, Config c) {
            int d = c.embd();
            int e = c.experts();
            List<List<Integer>> tokens = picks.tokens();
            List<List<Float>> weights = picks.weights();
            float[][] each = new float[e][];
            int[] used = IntStream.range(0, e)
                    .filter(x -> !tokens.get(x).isEmpty() && (skip == null || !skip[x])).toArray();
            // a few tokens: all their experts' products as one piece of work for the CPU's
            // threads; many tokens: a thread for each expert
            if (n <= FEW) {
                List<Tensor> rows = new ArrayList<>(used.length);
                for (int x : used) {
                    rows.add(Tensor.of(Shape.of(tokens.get(x).size(), d), rows(h, tokens.get(x), d), Device.cpu()));
                }
                List<Tensor> raised = Tensor.matmulPackedEach(rows, weightsOf(gate, used), weightsOf(up, used));
                List<Tensor> out = Tensor.matmulPackedEach(raised, weightsOf(down, used), null);
                for (int i = 0; i < used.length; i++) {
                    each[used[i]] = out.get(i).toArray();
                }
            } else {
                Arrays.stream(used).parallel().forEach(x -> {
                    int m = tokens.get(x).size();
                    each[x] = down[x].apply(raised(x, rows(h, tokens.get(x), d), m), m);
                });
            }
            float[] out = new float[n * d];
            for (int x = 0; x < e; x++) {
                if (each[x] == null) {
                    continue;
                }
                List<Integer> mine = tokens.get(x);
                for (int r = 0; r < mine.size(); r++) {
                    float w = weights.get(x).get(r);
                    int o = mine.get(r) * d;
                    for (int i = 0; i < d; i++) {
                        out[o + i] += w * each[x][r * d + i];
                    }
                }
            }
            return out;
        }
    }

    /** Each expert's tokens of a pass and their weights. */
    record Picks(List<List<Integer>> tokens, List<List<Float>> weights) {
    }

    /**
     * A cached expert's weights: its place {@code slot} in the {@link CopyStacks}, as views of
     * them, or -1 for tensors of its own.
     */
    record ExpertCopy(Tensor gateUp, Tensor down, int slot, Runnable freed) {
        void release() {
            gateUp.release();
            down.release();
            freed.run();
        }
    }

    /**
     * Full attention with an output gate: the query projection gives each head's query and gate
     * side by side; queries and keys are RMS-normalized and rotated on their first {@code ropeDim}
     * values.
     */
    record Attention(Proj q, Proj k, Proj v, Proj o, float[] qNorm, float[] kNorm) {

        static Attention load(Gguf g, String p, Device device) {
            return new Attention(Proj.of(g, p + "attn_q.weight", device), Proj.of(g, p + "attn_k.weight", device),
                    Proj.of(g, p + "attn_v.weight", device), Proj.of(g, p + "attn_output.weight", device),
                    floats(g, p + "attn_q_norm.weight"), floats(g, p + "attn_k_norm.weight"));
        }

        float[] forward(float[] h, int n, KvCache cache, int position, Config c) {
            int hd = c.headDim();
            int heads = c.heads();
            int kvHeads = c.kvHeads();
            int qw = 2 * heads * hd;
            int kw = kvHeads * hd;
            float[] qg = q.apply(h, n);
            float[] ks = k.apply(h, n);
            float[] vs = v.apply(h, n);
            float[] out = new float[n * heads * hd];
            float scale = (float) (1 / Math.sqrt(hd));
            int base = cache.length;
            for (int t = 0; t < n; t++) {
                for (int j = 0; j < kvHeads; j++) {
                    int o = t * kw + j * hd;
                    rmsNorm(ks, o, hd, kNorm, 0, c.eps());
                    rope(ks, o, c, position + t);
                }
                cache.append(ks, t * kw, vs, t * kw, kw);
            }
            int group = heads / kvHeads;
            float[] keys = cache.keys;
            float[] values = cache.values;
            IntStream.range(0, n * heads).parallel().forEach(th -> {
                int tt = th / heads;
                int head = th % heads;
                int pos = position + tt;
                int len = base + tt + 1;
                float[] qh = new float[hd];
                System.arraycopy(qg, tt * qw + head * 2 * hd, qh, 0, hd);
                rmsNorm(qh, 0, hd, qNorm, 0, c.eps());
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
    }

    /**
     * NEOX rotary positions on the first {@code ropeDim} values of a head (the halves pair up):
     * for text, llama.cpp's interleaved multi-section rotation, every section at the same position.
     */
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
     * A gated delta net (llama.cpp's build_layer_attn_linear for qwen4exp): as Qwen3.5's, with
     * the RMS-normalized output gated by {@code sigmoid(z)} instead of {@code silu(z)}.
     */
    record DeltaNet(Proj qkvz, Proj qkv, Proj z, Proj betaAlpha, Proj beta, Proj alpha, float[] conv,
            float[] dtBias, float[] a, float[] norm, Proj out) {

        static DeltaNet load(Gguf g, String p, Device device) {
            boolean joined = g.contains(p + "attn_qkv_gate.weight");
            boolean ba = g.contains(p + "ssm_beta_alpha.weight");
            return new DeltaNet(joined ? Proj.of(g, p + "attn_qkv_gate.weight", device) : null,
                    joined ? null : Proj.of(g, p + "attn_qkv.weight", device),
                    joined ? null : Proj.of(g, p + "attn_gate.weight", device),
                    ba ? Proj.of(g, p + "ssm_beta_alpha.weight", device) : null,
                    ba ? null : Proj.of(g, p + "ssm_beta.weight", device),
                    ba ? null : Proj.of(g, p + "ssm_alpha.weight", device),
                    floats(g, p + "ssm_conv1d.weight"), floats(g, p + "ssm_dt.bias"), floats(g, p + "ssm_a"),
                    floats(g, p + "ssm_norm.weight"), Proj.of(g, p + "ssm_out.weight", device));
        }

        float[] forward(float[] h, int n, Recurrent state, boolean keep, Config c) {
            int nk = c.keyHeads();
            int dk = c.keyDim();
            int nv = c.valueHeads();
            int dv = c.valueDim();
            int cd = c.convDim();
            int vd = nv * dv;
            int kernel = c.convKernel();
            float[] mixed;
            float[] gate;
            if (qkvz != null) {
                float[] both = qkvz.apply(h, n);
                mixed = new float[n * cd];
                gate = new float[n * vd];
                for (int t = 0; t < n; t++) {
                    System.arraycopy(both, t * (cd + vd), mixed, t * cd, cd);
                    System.arraycopy(both, t * (cd + vd) + cd, gate, t * vd, vd);
                }
            } else {
                mixed = qkv.apply(h, n);
                gate = z.apply(h, n);
            }
            float[] bs;
            float[] as;
            if (betaAlpha != null) {
                float[] both = betaAlpha.apply(h, n);
                bs = new float[n * nv];
                as = new float[n * nv];
                for (int t = 0; t < n; t++) {
                    System.arraycopy(both, t * 2 * nv, bs, t * nv, nv);
                    System.arraycopy(both, t * 2 * nv + nv, as, t * nv, nv);
                }
            } else {
                bs = beta.apply(h, n);
                as = alpha.apply(h, n);
            }
            float[] result = new float[n * vd];
            float[] xs = new float[n * cd];
            float[] conv0 = state.conv;
            float[] window = null;
            if (keep) {
                // the convolution's inputs and the state before, to go back to any of these tokens
                window = Arrays.copyOf(conv0, conv0.length + n * cd);
                System.arraycopy(mixed, 0, window, conv0.length, n * cd);
            }
            IntStream blocks = IntStream.range(0, Math.ceilDiv(cd, 64));
            (n > 1 ? blocks.parallel() : blocks).forEach(block -> {
                float[] last = new float[kernel];
                for (int ch = 64 * block; ch < Math.min(cd, 64 * block + 64); ch++) {
                    for (int i = 0; i < kernel - 1; i++) {
                        last[i] = conv0[i * cd + ch];
                    }
                    for (int t = 0; t < n; t++) {
                        last[kernel - 1] = mixed[t * cd + ch];
                        float sum = 0;
                        for (int i = 0; i < kernel; i++) {
                            sum += conv[ch * kernel + i] * last[i];
                        }
                        xs[t * cd + ch] = silu(sum);
                        System.arraycopy(last, 1, last, 0, kernel - 1);
                    }
                    for (int i = 0; i < kernel - 1; i++) {
                        conv0[i * cd + ch] = last[i];
                    }
                }
            });
            IntStream tokens = IntStream.range(0, n);
            (n > 1 ? tokens.parallel() : tokens).forEach(t -> {
                for (int j = 0; j < 2 * nk; j++) {
                    l2Norm(xs, t * cd + j * dk, dk, c.eps());
                }
            });
            state.past = keep ? new Past(window, state.ssm.clone(), xs, bs, as, n) : null;
            recur(state.ssm, xs, bs, as, gate, result, n, c);
            return out.apply(result, n);
        }

        /** Keeps the first {@code j} tokens of the last pass, which kept a way back. */
        void rewind(Recurrent state, int j, Config c) {
            Past past = state.past;
            if (j == past.n()) {
                return;
            }
            System.arraycopy(past.window(), j * c.convDim(), state.conv, 0, state.conv.length);
            System.arraycopy(past.ssm(), 0, state.ssm, 0, state.ssm.length);
            recur(state.ssm, past.xs(), past.beta(), past.alpha(), null, new float[j * c.valueHeads() * c.valueDim()],
                    j, c);
            state.past = null;
        }

        /** The delta rule over {@code n} tokens, updating {@code m}; its reads go to {@code result}. */
        private void recur(float[] m, float[] xs, float[] bs, float[] as, float[] gate, float[] result, int n,
                Config c) {
            int nk = c.keyHeads();
            int dk = c.keyDim();
            int nv = c.valueHeads();
            int dv = c.valueDim();
            int cd = c.convDim();
            int vd = nv * dv;
            float qScale = (float) (1 / Math.sqrt(dk));
            IntStream.range(0, nv).parallel().forEach(head -> {
                int kh = head % nk;   // llama.cpp's tiled order of the value heads
                int so = head * dv * dk;
                for (int tt = 0; tt < n; tt++) {
                    int qo = tt * cd + kh * dk;
                    int ko = tt * cd + nk * dk + kh * dk;
                    int vo = tt * cd + 2 * nk * dk + head * dv;
                    float b = sigmoid(bs[tt * nv + head]);
                    float decay = (float) Math.exp(softplus(as[tt * nv + head] + dtBias[head]) * a[head]);
                    int oo = tt * vd + head * dv;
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
                        result[oo + j] = read * qScale;
                    }
                    rmsNorm(result, oo, dv, norm, 0, c.eps());
                    for (int j = 0; gate != null && j < dv; j++) {
                        result[oo + j] *= sigmoid(gate[oo + j]);
                    }
                }
            });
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

    /** What a CPU delta net's last pass left to go back over its tokens. */
    private record Past(float[] window, float[] ssm, float[] xs, float[] beta, float[] alpha, int n) {
    }

    private static final class Recurrent {
        final float[] conv;
        final float[] ssm;
        Past past;

        Recurrent(Config c) {
            conv = new float[(c.convKernel() - 1) * c.convDim()];
            ssm = new float[c.valueHeads() * c.valueDim() * c.keyDim()];
        }

        Recurrent(float[] conv, float[] ssm) {
            this.conv = conv;
            this.ssm = ssm;
        }
    }

    /** One sequence's caches, recurrent states, n-gram convolution history and last tokens. */
    static final class Row {
        final Object[] layers;
        int position;
        float[] lastLogits;
        /** The n-gram embeddings' convolution inputs of the last positions, oldest first. */
        float[] pleHistory;
        /** The last tokens read, newest last; -1 before the first. */
        int[] recent;
        /** A drafting state's draft memory (the draft block's cache and position), else null. */
        Row draft;
        /** The tokens of the last pass that can be gone back over; 0 for none. */
        int lastN;
        int[] lastIds;
        int[] recentBefore;
        /** The n-gram convolution's history and inputs of the last pass, to go back over it. */
        float[] pleAll;
        /** Streams not yet read by the draft block, from position {@code hiddenStart}. */
        final List<Tensor> hidden = new ArrayList<>();
        int hiddenStart;
        /** The draft cache's length up to the pairs it read, its last streams, its next position. */
        int draftLength;
        Tensor draftHidden;
        int draftNext;

        /** Whether a pass of {@code n} tokens keeps a way back. */
        boolean keeps(int n) {
            return draft != null && n <= MOST_KEPT;
        }

        int attentionLength(int layer) {
            if (layers[layer] instanceof KvCache k) {
                return k.length;
            }
            return layers[layer] instanceof Qwen35.KvOnDevice k ? k.length : 0;
        }

        /** Forgets the attention positions past {@code length}. */
        void cutAttention(int layer, int length) {
            if (layers[layer] instanceof KvCache k) {
                k.length = length;
            } else if (layers[layer] instanceof Qwen35.KvOnDevice k) {
                k.cut(length);
            }
        }

        Row(int n) {
            layers = new Object[n];
        }

        Qwen35.KvOnDevice attentionOnDevice(int layer) {
            if (layers[layer] == null) {
                layers[layer] = new Qwen35.KvOnDevice(new Qwen35.KvSpec(false, 0));
            }
            return (Qwen35.KvOnDevice) layers[layer];
        }

        Qwen4OnDevice.Recurrent deltaOnDevice(int layer, Config c, Device device) {
            if (layers[layer] == null) {
                layers[layer] = new Qwen4OnDevice.Recurrent(c, device);
            }
            return (Qwen4OnDevice.Recurrent) layers[layer];
        }

        /** The tensors the next pass reads. */
        List<Tensor> deviceTensors() {
            List<Tensor> kept = new ArrayList<>();
            for (Object layer : layers) {
                if (layer instanceof Qwen35.KvOnDevice k && k.keys != null) {
                    kept.add(k.keys);
                    kept.add(k.values);
                } else if (layer instanceof Qwen4OnDevice.Recurrent s) {
                    s.tensors(kept);
                }
            }
            kept.addAll(hidden);
            if (draftHidden != null) {
                kept.add(draftHidden);
            }
            if (draft != null) {
                kept.addAll(draft.deviceTensors());
            }
            return kept;
        }

        KvCache attention(int layer) {
            if (layers[layer] == null) {
                layers[layer] = new KvCache();
            }
            return (KvCache) layers[layer];
        }

        Recurrent delta(int layer, Config c) {
            if (layers[layer] == null) {
                layers[layer] = new Recurrent(c);
            }
            return (Recurrent) layers[layer];
        }

        float[] pleHistory(Config c) {
            if (pleHistory == null) {
                pleHistory = new float[c.pleHistory() * c.wide()];
            }
            return pleHistory;
        }

        /** The token {@code back} positions before this pass's first, or -1 if there is none. */
        int before(int back, Config c) {
            if (recent == null || back > recent.length) {
                return -1;
            }
            return recent[recent.length - back];
        }

        /** Keeps the last tokens the n-gram hash looks back over. */
        void remember(int[] ids, Config c) {
            int keep = Math.max(0, c.pleNgram() - 1);
            if (keep == 0) {
                return;
            }
            int[] r = new int[keep];
            Arrays.fill(r, -1);
            for (int i = 0; i < keep; i++) {
                int from = ids.length - keep + i;
                r[i] = from >= 0 ? ids[from] : before(-from, c);
            }
            recent = r;
        }

        Row copy(Config c) {
            Row r = new Row(layers.length);
            for (int i = 0; i < layers.length; i++) {
                if (layers[i] instanceof KvCache k) {
                    r.layers[i] = k.copy();
                } else if (layers[i] instanceof Recurrent s) {
                    r.layers[i] = new Recurrent(s.conv.clone(), s.ssm.clone());
                } else if (layers[i] instanceof Qwen35.KvOnDevice k) {
                    r.layers[i] = k.copy();
                } else if (layers[i] instanceof Qwen4OnDevice.Recurrent s) {
                    r.layers[i] = s.copy(c);
                }
            }
            r.position = position;
            r.lastLogits = lastLogits;
            r.pleHistory = pleHistory == null ? null : pleHistory.clone();
            r.recent = recent == null ? null : recent.clone();
            return r;
        }

        long bytes() {
            long bytes = 0;
            for (Object layer : layers) {
                if (layer instanceof KvCache k) {
                    bytes += 4L * (k.keys.length + k.values.length);
                } else if (layer instanceof Recurrent s) {
                    bytes += 4L * (s.conv.length + s.ssm.length);
                } else if (layer instanceof Qwen35.KvOnDevice k && k.keys != null) {
                    bytes += k.keys.bytes() + k.values.bytes();
                } else if (layer instanceof Qwen4OnDevice.Recurrent s) {
                    bytes += s.conv.bytes() + s.ssm.bytes();
                }
            }
            return bytes + (pleHistory == null ? 0 : 4L * pleHistory.length);
        }
    }

    private static final class Cache implements State {
        final Row[] rows;
        final Config config;
        int length;

        Cache(Config c, int batch) {
            config = c;
            rows = new Row[batch];
            for (int b = 0; b < batch; b++) {
                rows[b] = new Row(c.layers());
            }
        }

        /** The model of a drafting state, which can go back; null for other states. */
        Qwen4 model;

        private Cache(Config config, Row[] rows, int length) {
            this.config = config;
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
                r[i] = rows[which[i]].copy(config);
            }
            return new Cache(config, r, length);
        }

        @Override
        public State fork() {
            Row[] r = new Row[rows.length];
            for (int i = 0; i < rows.length; i++) {
                r[i] = rows[i].copy(config);
            }
            return new Cache(config, r, length);
        }

        @Override
        public State truncate(int to) {
            if (model == null) {
                return State.super.truncate(to);
            }
            int dropped = length - to;
            if (dropped == 0) {
                return this;
            }
            Row row = rows[0];
            if (dropped < 0 || dropped > row.lastN) {
                throw new UnsupportedOperationException("a delta net's state can go back only over its last pass"
                        + " of up to " + MOST_KEPT + " tokens");
            }
            model.rewind(row, row.lastN - dropped);
            length = to;
            return this;
        }

        @Override
        public long bytes() {
            long bytes = 0;
            for (Row row : rows) {
                bytes += row.bytes();
            }
            return bytes;
        }
    }

    // ---------------------------------------------------------------- arithmetic

    /** RMSNorm of {@code x[o, o + n)} with the gains {@code w[wo, wo + n)}. */
    private static void rmsNorm(float[] x, int o, int n, float[] w, int wo, float eps) {
        double ss = 0;
        for (int i = 0; i < n; i++) {
            ss += (double) x[o + i] * x[o + i];
        }
        float r = (float) (1 / Math.sqrt(ss / n + eps));
        for (int i = 0; i < n; i++) {
            x[o + i] = x[o + i] * r * w[wo + i];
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
