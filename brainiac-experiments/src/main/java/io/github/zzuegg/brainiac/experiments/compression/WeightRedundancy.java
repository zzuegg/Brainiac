package io.github.zzuegg.brainiac.experiments.compression;

import java.io.IOException;
import java.io.PrintStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.regex.Pattern;

/**
 * Scans the weight matrices of a GGUF model for computations that are redundant: work a matrix
 * product {@code y = W x} does more than once, or does for nothing, for every input {@code x}.
 *
 * <p>Self-contained (only {@code java.base}), so it runs straight from the source file without a
 * build. Run it from the repository root: since JDK 22 the source launcher wants the file's path
 * to end in its package directories.
 *
 * <pre>
 * java -Xmx8g brainiac-experiments/src/main/java/io/github/zzuegg/brainiac/experiments/compression/WeightRedundancy.java model.gguf [--filter REGEX] [--max-tensors N]
 *      [--out report.md] [--csv tensors.csv] [--threads N] [--no-near]
 * </pre>
 *
 * <p>For every matrix (rows = outputs, columns = inputs; {@code ne0} is the input dimension) it
 * measures, from the stored (quantized) weights:
 *
 * <ul>
 *   <li><b>dead rows / columns / blocks</b>: outputs that are always 0, inputs no row reads,
 *       quantization blocks whose levels or scale are all 0;
 *   <li><b>duplicate rows</b>: rows with identical bytes, identical up to a scale and sign (so
 *       one output is a multiple of another), and with identical levels but other block scales
 *       (the per-block partial sums are shared, only the final scaling differs);
 *   <li><b>duplicate blocks at the same position</b>: two rows whose levels agree on the same
 *       input slice share that slice's partial sum; and identical stored blocks anywhere, which
 *       a codebook could store once;
 *   <li><b>near-duplicate rows</b>: |cosine| above 0.9 to 0.99, found by SimHash buckets and
 *       verified exactly (a lower bound: LSH misses a few);
 *   <li><b>shared sub-patterns</b> (the big one for low-bit formats): every run of {@code g}
 *       inputs has only {@code A^g} possible level patterns ({@code A} = 3 for ternary), far
 *       fewer than there are rows. Each distinct pattern's partial sum can be computed once per
 *       input and looked up by every row that uses it (the T-MAC / BitNet.cpp lookup-table
 *       idea). The report counts the distinct patterns actually used per position and the adds
 *       this needs against a dense or sparse product;
 *   <li><b>pattern entropy</b>: bits per weight an ideal coder of those patterns would need, vs
 *       the bits stored.
 * </ul>
 *
 * <p>Level-aware analyses cover F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q6_K, the ternary and 1-bit
 * formats TQ1_0, TQ2_0, Q1_0, Q2_0 and PrismML's PQ2_0 and PTQ1_0 (Bonsai). Other formats get
 * the byte-level checks only (identical rows and blocks).
 */
public final class WeightRedundancy {

    // ------------------------------------------------------------------ GGUF formats
    enum Fmt {
        F32(0, 1, 4), F16(1, 1, 2), Q4_0(2, 32, 18), Q4_1(3, 32, 20), Q5_0(6, 32, 22), Q5_1(7, 32, 24),
        Q8_0(8, 32, 34), Q8_1(9, 32, 36), Q2_K(10, 256, 84), Q3_K(11, 256, 110), Q4_K(12, 256, 144),
        Q5_K(13, 256, 176), Q6_K(14, 256, 210), Q8_K(15, 256, 292), IQ2_XXS(16, 256, 66), IQ2_XS(17, 256, 74),
        IQ3_XXS(18, 256, 98), IQ1_S(19, 256, 50), IQ4_NL(20, 32, 18), IQ3_S(21, 256, 110), IQ2_S(22, 256, 82),
        IQ4_XS(23, 256, 136), I8(24, 1, 1), I16(25, 1, 2), I32(26, 1, 4), I64(27, 1, 8), F64(28, 1, 8),
        IQ1_M(29, 256, 56), BF16(30, 1, 2), TQ1_0(34, 256, 54), TQ2_0(35, 256, 66), MXFP4(39, 32, 17),
        Q1_0(41, 128, 18), Q2_0(42, 64, 18), PQ2_0(142, 128, 34), PTQ1_0(143, 128, 28);

        final int id, block, bytes;

        Fmt(int id, int block, int bytes) {
            this.id = id;
            this.block = block;
            this.bytes = bytes;
        }

        static Fmt of(int id) {
            for (Fmt f : values()) {
                if (f.id == id) {
                    return f;
                }
            }
            return null;
        }

        /** Formats decoded to floats here. */
        boolean decodes() {
            return switch (this) {
                case F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q6_K, TQ1_0, TQ2_0, Q1_0, Q2_0, PQ2_0, PTQ1_0 -> true;
                default -> false;
            };
        }

        /** Formats whose values are small integer levels times scales, with the level range. */
        int minLevel() {
            return switch (this) {
                case TQ1_0, TQ2_0, Q1_0, Q2_0, PQ2_0, PTQ1_0 -> -1;
                case Q4_0 -> -8;
                case Q4_K -> 0;
                case Q6_K -> -32;
                case Q8_0 -> -128;
                default -> 0;
            };
        }

        int maxLevel() {
            return switch (this) {
                case TQ1_0, PTQ1_0, Q1_0 -> 1;
                case TQ2_0, Q2_0, PQ2_0 -> 2;
                case Q4_0 -> 7;
                case Q4_K -> 15;
                case Q6_K -> 31;
                case Q8_0 -> 127;
                default -> 0;
            };
        }

        boolean hasLevels() {
            return decodes() && this != F32 && this != F16 && this != BF16;
        }

        /** Length of a run of values sharing one scale (and offset). */
        int scaleGroup() {
            return switch (this) {
                case Q4_K -> 32;
                case Q6_K -> 16;
                default -> block;
            };
        }

        /** Levels symmetric around 0, so a pattern and its negation share one partial sum. */
        boolean symmetric() {
            return minLevel() == -maxLevel() && hasLevels();
        }
    }

    record Tensor(String name, long[] ne, Fmt fmt, int typeId, long offset) {
        long cols() {
            return ne[0];
        }

        long rows() {
            long r = 1;
            for (int i = 1; i < ne.length; i++) {
                r *= ne[i];
            }
            return r;
        }

        long rowBytes() {
            return cols() / fmt.block * fmt.bytes;
        }
    }

    // ------------------------------------------------------------------ GGUF header
    static final class Reader {
        final FileChannel ch;
        final ByteBuffer buf = ByteBuffer.allocate(1 << 20).order(ByteOrder.LITTLE_ENDIAN);
        long pos;

        Reader(FileChannel ch) throws IOException {
            this.ch = ch;
            buf.limit(0);
        }

        int u8() throws IOException {
            return take(1).get() & 0xFF;
        }

        int i32() throws IOException {
            return take(4).getInt();
        }

        long i64() throws IOException {
            return take(8).getLong();
        }

        float f32() throws IOException {
            return take(4).getFloat();
        }

        double f64() throws IOException {
            return take(8).getDouble();
        }

        String str() throws IOException {
            long n = i64();
            byte[] b = new byte[Math.toIntExact(n)];
            int at = 0;
            while (at < b.length) {
                int k = Math.min(b.length - at, 1 << 19);
                take(k).get(b, at, k);
                at += k;
            }
            return new String(b, StandardCharsets.UTF_8);
        }

        private ByteBuffer take(int n) throws IOException {
            if (buf.remaining() < n) {
                // refill from absolute file position pos
                buf.clear();
                int got = 0;
                while (got < n) {
                    int r = ch.read(buf, pos + got);
                    if (r < 0) {
                        throw new IOException("unexpected end of file");
                    }
                    got += r;
                }
                buf.flip();
            }
            pos += n;
            return buf;
        }
    }

    static final class Model {
        final Path path;
        final Map<String, Object> meta = new LinkedHashMap<>();
        final List<Tensor> tensors = new ArrayList<>();
        long dataStart;

        Model(Path path) throws IOException {
            this.path = path;
            try (FileChannel ch = FileChannel.open(path, StandardOpenOption.READ)) {
                Reader r = new Reader(ch);
                int magic = r.i32();
                if (magic != 0x46554747) {
                    throw new IOException(path + " is not a GGUF file");
                }
                int version = r.i32();
                long nt = r.i64();
                long nkv = r.i64();
                meta.put("gguf.version", version);
                for (long i = 0; i < nkv; i++) {
                    String key = r.str();
                    int type = r.i32();
                    meta.put(key, value(r, type));
                }
                for (long i = 0; i < nt; i++) {
                    String name = r.str();
                    int nd = r.i32();
                    long[] ne = new long[nd];
                    for (int d = 0; d < nd; d++) {
                        ne[d] = r.i64();
                    }
                    int type = r.i32();
                    long off = r.i64();
                    tensors.add(new Tensor(name, ne, Fmt.of(type), type, off));
                }
                long align = meta.get("general.alignment") instanceof Number n ? n.longValue() : 32;
                dataStart = (r.pos + align - 1) / align * align;
            }
        }

        private static Object value(Reader r, int type) throws IOException {
            return switch (type) {
                case 0 -> r.u8();
                case 1 -> (int) (byte) r.u8();
                case 2, 3 -> {
                    int lo = r.u8();
                    int hi = r.u8();
                    yield type == 2 ? (lo | hi << 8) : (int) (short) (lo | hi << 8);
                }
                case 4 -> r.i32() & 0xFFFFFFFFL;
                case 5 -> r.i32();
                case 6 -> r.f32();
                case 7 -> r.u8() != 0;
                case 8 -> r.str();
                case 9 -> {
                    int et = r.i32();
                    long n = r.i64();
                    if (et == 8 || n > 64) {
                        // long arrays (vocabularies) are skipped, keeping only their length
                        for (long i = 0; i < n; i++) {
                            value(r, et);
                        }
                        yield "[" + n + " items]";
                    }
                    List<Object> l = new ArrayList<>();
                    for (long i = 0; i < n; i++) {
                        l.add(value(r, et));
                    }
                    yield l;
                }
                case 10, 11 -> r.i64();
                case 12 -> r.f64();
                default -> throw new IOException("unknown metadata type " + type);
            };
        }
    }

    // ------------------------------------------------------------------ mapped tensor rows
    /** A tensor's rows, mapped in windows of under 1 GiB. */
    static final class Rows {
        final Tensor t;
        final long rows;
        final int rowBytes;
        final int rowsPerWindow;
        final MappedByteBuffer[] windows;

        Rows(FileChannel ch, long dataStart, Tensor t) throws IOException {
            this.t = t;
            this.rows = t.rows();
            this.rowBytes = Math.toIntExact(t.rowBytes());
            this.rowsPerWindow = Math.max(1, (1 << 30) / rowBytes);
            int n = Math.toIntExact((rows + rowsPerWindow - 1) / rowsPerWindow);
            windows = new MappedByteBuffer[n];
            for (int w = 0; w < n; w++) {
                long first = (long) w * rowsPerWindow;
                long count = Math.min(rowsPerWindow, rows - first);
                windows[w] = ch.map(FileChannel.MapMode.READ_ONLY, dataStart + t.offset() + first * rowBytes,
                        count * rowBytes);
                windows[w].order(ByteOrder.LITTLE_ENDIAN);
            }
        }

        ByteBuffer window(long row) {
            return windows[(int) (row / rowsPerWindow)];
        }

        int offset(long row) {
            return (int) (row % rowsPerWindow) * rowBytes;
        }
    }

    // ------------------------------------------------------------------ decoding
    static final byte[] TRITS = new byte[256 * 5];

    static {
        int[] pow3 = {1, 3, 9, 27, 81};
        for (int b = 0; b < 256; b++) {
            for (int n = 0; n < 5; n++) {
                int q = (b * pow3[n]) & 0xFF;
                TRITS[5 * b + n] = (byte) (((q * 3) >>> 8) - 1);
            }
        }
    }

    static float f16(ByteBuffer b, int at) {
        return Float.float16ToFloat(b.getShort(at));
    }

    static int u8(ByteBuffer b, int at) {
        return b.get(at) & 0xFF;
    }

    /**
     * Decodes one block at byte {@code at} of {@code b} into values {@code v[o, o + block)} and,
     * for level formats, levels {@code lv[o, o + block)}.
     */
    static void decode(Fmt f, ByteBuffer b, int at, float[] v, byte[] lv, int o) {
        switch (f) {
            case F32 -> v[o] = b.getFloat(at);
            case F16 -> v[o] = f16(b, at);
            case BF16 -> v[o] = Float.intBitsToFloat((b.getShort(at) & 0xFFFF) << 16);
            case Q8_0 -> {
                float d = f16(b, at);
                for (int j = 0; j < 32; j++) {
                    lv[o + j] = b.get(at + 2 + j);
                    v[o + j] = d * lv[o + j];
                }
            }
            case Q4_0 -> {
                float d = f16(b, at);
                for (int j = 0; j < 16; j++) {
                    int x = u8(b, at + 2 + j);
                    lv[o + j] = (byte) ((x & 0xF) - 8);
                    lv[o + j + 16] = (byte) ((x >>> 4) - 8);
                    v[o + j] = d * lv[o + j];
                    v[o + j + 16] = d * lv[o + j + 16];
                }
            }
            case Q4_K -> {
                float d = f16(b, at);
                float dmin = f16(b, at + 2);
                int sc = at + 4;
                int q = at + 16;
                int is = 0;
                int y = o;
                for (int j = 0; j < 256; j += 64) {
                    int[] sm1 = scaleMin(b, sc, is);
                    int[] sm2 = scaleMin(b, sc, is + 1);
                    float d1 = d * sm1[0], m1 = dmin * sm1[1];
                    float d2 = d * sm2[0], m2 = dmin * sm2[1];
                    for (int l = 0; l < 32; l++) {
                        int x = u8(b, q + l) & 0xF;
                        lv[y + l] = (byte) x;
                        v[y + l] = d1 * x - m1;
                    }
                    for (int l = 0; l < 32; l++) {
                        int x = u8(b, q + l) >>> 4;
                        lv[y + 32 + l] = (byte) x;
                        v[y + 32 + l] = d2 * x - m2;
                    }
                    q += 32;
                    is += 2;
                    y += 64;
                }
            }
            case Q6_K -> {
                int ql = at, qh = at + 128, sc = at + 192;
                float d = f16(b, at + 208);
                int y = o;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; l++) {
                        int is = l / 16;
                        int h = u8(b, qh + l);
                        int q1 = ((u8(b, ql + l) & 0xF) | (((h >>> 0) & 3) << 4)) - 32;
                        int q2 = ((u8(b, ql + l + 32) & 0xF) | (((h >>> 2) & 3) << 4)) - 32;
                        int q3 = ((u8(b, ql + l) >>> 4) | (((h >>> 4) & 3) << 4)) - 32;
                        int q4 = ((u8(b, ql + l + 32) >>> 4) | (((h >>> 6) & 3) << 4)) - 32;
                        lv[y + l] = (byte) q1;
                        lv[y + l + 32] = (byte) q2;
                        lv[y + l + 64] = (byte) q3;
                        lv[y + l + 96] = (byte) q4;
                        v[y + l] = d * b.get(sc + is) * q1;
                        v[y + l + 32] = d * b.get(sc + is + 2) * q2;
                        v[y + l + 64] = d * b.get(sc + is + 4) * q3;
                        v[y + l + 96] = d * b.get(sc + is + 6) * q4;
                    }
                    y += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            case PTQ1_0 -> {
                trits(b, at, 24, 2, lv, o);
                scale(lv, v, o, 128, f16(b, at + 26));
            }
            case TQ1_0 -> {
                trits(b, at, 48, 4, lv, o);
                scale(lv, v, o, 256, f16(b, at + 52));
            }
            case TQ2_0 -> {
                for (int j = 0; j < 64; j += 32) {
                    for (int l = 0; l < 4; l++) {
                        for (int m = 0; m < 32; m++) {
                            lv[o + 4 * j + 32 * l + m] = (byte) (((u8(b, at + j + m) >>> (2 * l)) & 3) - 1);
                        }
                    }
                }
                scale(lv, v, o, 256, f16(b, at + 64));
            }
            case Q2_0, PQ2_0 -> {
                for (int j = 0; j < f.block / 4; j++) {
                    int x = u8(b, at + 2 + j);
                    for (int l = 0; l < 4; l++) {
                        lv[o + 4 * j + l] = (byte) (((x >>> (2 * l)) & 3) - 1);
                    }
                }
                scale(lv, v, o, f.block, f16(b, at));
            }
            case Q1_0 -> {
                for (int j = 0; j < 16; j++) {
                    int x = u8(b, at + 2 + j);
                    for (int i = 0; i < 8; i++) {
                        lv[o + 8 * j + i] = (byte) (((x >>> i) & 1) == 1 ? 1 : -1);
                    }
                }
                scale(lv, v, o, 128, f16(b, at));
            }
            default -> throw new IllegalArgumentException(f + " is not decoded");
        }
    }

    private static void scale(byte[] lv, float[] v, int o, int n, float d) {
        for (int j = 0; j < n; j++) {
            v[o + j] = lv[o + j] * d;
        }
    }

    private static int[] scaleMin(ByteBuffer b, int q, int j) {
        if (j < 4) {
            return new int[] {u8(b, q + j) & 63, u8(b, q + j + 4) & 63};
        }
        return new int[] {(u8(b, q + j + 4) & 0xF) | ((u8(b, q + j - 4) >>> 6) << 4),
            (u8(b, q + j + 4) >>> 4) | ((u8(b, q + j) >>> 6) << 4)};
    }

    /** TQ1_0 and PTQ1_0: qs bytes of five trits, in runs of 32, 16 and 8 bytes, then qh bytes of four. */
    private static void trits(ByteBuffer b, int at, int qs, int qh, byte[] lv, int o) {
        int y = o;
        int j = 0;
        for (int c = 32; c >= 8; c /= 2) {
            for (; j + c <= qs; j += c) {
                for (int n = 0; n < 5; n++) {
                    for (int m = 0; m < c; m++) {
                        lv[y++] = TRITS[5 * u8(b, at + j + m) + n];
                    }
                }
            }
        }
        for (int n = 0; n < 4; n++) {
            for (int h = 0; h < qh; h++) {
                lv[y++] = TRITS[5 * u8(b, at + qs + h) + n];
            }
        }
    }

    // ------------------------------------------------------------------ hashing
    static long mix(long z) {
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        return z ^ (z >>> 31);
    }

    static long hashBytes(ByteBuffer b, int at, int n, long seed) {
        long h = seed;
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            h = mix(h ^ b.getLong(at + i)) + 0x9E3779B97F4A7C15L;
        }
        for (; i < n; i++) {
            h = mix(h ^ b.get(at + i)) + 0x9E3779B97F4A7C15L;
        }
        return mix(h ^ n);
    }

    static long hashLevels(byte[] lv, int o, int n, int sign, long seed) {
        long h = seed;
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            long w = 0;
            for (int k = 0; k < 8; k++) {
                w = w << 8 | ((lv[o + i + k] * sign) & 0xFF);
            }
            h = mix(h ^ w) + 0x9E3779B97F4A7C15L;
        }
        for (; i < n; i++) {
            h = mix(h ^ ((lv[o + i] * sign) & 0xFF)) + 0x9E3779B97F4A7C15L;
        }
        return mix(h ^ n);
    }

    /** Distinct values in a sorted array. */
    static long distinct(long[] a, int from, int to) {
        long d = 0;
        for (int i = from; i < to; i++) {
            if (i == from || a[i] != a[i - 1]) {
                d++;
            }
        }
        return d;
    }

    // ------------------------------------------------------------------ per-tensor result
    static final class Result {
        String name;
        Fmt fmt;
        int typeId;
        long rows, cols, bytes;
        boolean lookup; // token embedding used as a table, not a product
        double seconds;

        long zeroWeights, deadRows, deadCols, zeroBlocks, blocks;
        long dupRowsExact, dupRowsScaled, dupRowsPattern;
        long dupBlocksSamePos = -1; // rows-times-blocks whose levels repeat another row's at the same position
        long dupBlocksAnywhere = -1; // stored blocks identical to another stored block
        long nearPairs90, nearRows95, nearRows99;
        double nearMax;
        String nearExample = "";

        // shared sub-patterns, by group size
        int[] g = new int[0];
        long[] patternsUsed = new long[0]; // sum over positions of distinct (sign-normalized) nonzero patterns
        long[] precompute = new long[0]; // adds to build the partial sums of those patterns, per input
        long[] groupsNonzero = new long[0]; // rows x positions whose pattern is not all zero
        double[] entropyBits = new double[0]; // per weight, patterns coded per position
        double[] globalEntropyBits = new double[0]; // per weight, one code for all positions
        double[] randomAdds = new double[0]; // lookup adds for independent levels with the same marginals
        double levelEntropyBits; // entropy of single levels: what independent levels would need
        double[] marginal;

        double macs() {
            return lookup ? 0 : (double) rows * cols;
        }

        int bestG() {
            int best = -1;
            double cost = Double.MAX_VALUE;
            for (int i = 0; i < g.length; i++) {
                double c = lutAdds(i);
                if (c < cost) {
                    cost = c;
                    best = i;
                }
            }
            return best;
        }

        double lutAdds(int i) {
            return precompute[i] + groupsNonzero[i];
        }

        double storedBitsPerWeight() {
            return 8.0 * fmt.bytes / fmt.block;
        }
    }

    // ------------------------------------------------------------------ analysis
    final Model model;
    final int threads;
    final boolean near;
    final ExecutorService pool;
    static final int[] GROUPS = {2, 4, 8};
    static final int SIM_BITS = 128;
    static final int SIM_TAPS = 256;

    WeightRedundancy(Model model, int threads, boolean near) {
        this.model = model;
        this.threads = threads;
        this.near = near;
        this.pool = Executors.newFixedThreadPool(threads);
    }

    interface RangeTask {
        void run(int worker, long from, long to) throws Exception;
    }

    /** Runs {@code task} over {@code [0, n)} in chunks spread over the pool. */
    void parallel(long n, long chunk, RangeTask task) throws Exception {
        AtomicInteger next = new AtomicInteger();
        long chunks = (n + chunk - 1) / chunk;
        List<Future<?>> fs = new ArrayList<>();
        for (int w = 0; w < threads; w++) {
            int worker = w;
            fs.add(pool.submit(() -> {
                for (long c; (c = next.getAndIncrement()) < chunks; ) {
                    task.run(worker, c * chunk, Math.min(n, (c + 1) * chunk));
                }
                return null;
            }));
        }
        for (Future<?> f : fs) {
            f.get();
        }
    }

    Result analyze(FileChannel ch, Tensor t, boolean lookup) throws Exception {
        long start = System.nanoTime();
        Result r = new Result();
        r.name = t.name();
        r.fmt = t.fmt();
        r.typeId = t.typeId();
        r.rows = t.rows();
        r.cols = t.cols();
        r.bytes = r.rows * t.rowBytes();
        r.lookup = lookup;
        Rows rows = new Rows(ch, model.dataStart, t);
        Fmt f = t.fmt();
        int cols = Math.toIntExact(t.cols());
        int n = Math.toIntExact(r.rows);
        int nb = cols / f.block;
        int blockBytes = f.bytes;
        boolean dec = f.decodes();
        boolean lev = f.hasLevels();
        // per-block unit of the "same position" and "anywhere" checks; scalar formats use 32 values
        int unit = f.block == 1 ? 32 : f.block;
        int nu = cols / unit;
        int unitBytes = unit / f.block * blockBytes;
        r.blocks = (long) n * nu;
        boolean keepBlocks = (long) n * nu <= 60_000_000L;

        long[] rowExact = new long[n];
        long[] rowScaled = dec ? new long[n] : null;
        long[] rowPattern = lev ? new long[n] : null;
        long[] posKeys = keepBlocks ? new long[n * nu] : null; // [unit][row]
        long[] anyKeys = keepBlocks ? new long[n * nu] : null;
        long[] sim = dec && near ? new long[2 * n] : null;
        boolean[] rowDead = new boolean[n];

        long[][] colsUsed = new long[threads][(cols + 63) / 64];
        long[] zeroW = new long[threads], zeroB = new long[threads];

        // SimHash taps: SIM_BITS projections, each over SIM_TAPS random columns with random signs
        int[][] tapCol = new int[SIM_BITS][SIM_TAPS];
        boolean[][] tapNeg = new boolean[SIM_BITS][SIM_TAPS];
        Random rnd = new Random(1234);
        for (int p = 0; p < SIM_BITS; p++) {
            for (int k = 0; k < SIM_TAPS; k++) {
                tapCol[p][k] = rnd.nextInt(cols);
                tapNeg[p][k] = rnd.nextBoolean();
            }
        }

        // ---- pass 1: row by row
        ThreadLocal<float[]> vbuf = ThreadLocal.withInitial(() -> new float[cols]);
        ThreadLocal<byte[]> lbuf = ThreadLocal.withInitial(() -> new byte[cols]);
        parallel(n, 256, (w, from, to) -> {
            float[] v = vbuf.get();
            byte[] lv = lbuf.get();
            long[] used = colsUsed[w];
            for (long ri = from; ri < to; ri++) {
                int row = (int) ri;
                ByteBuffer b = rows.window(ri);
                int at = rows.offset(ri);
                rowExact[row] = hashBytes(b, at, rows.rowBytes, 1);
                if (keepBlocks) {
                    for (int u = 0; u < nu; u++) {
                        anyKeys[row * nu + u] = hashBytes(b, at + u * unitBytes, unitBytes, 7);
                    }
                }
                if (!dec) {
                    // byte-level only: an all-zero row of bytes is dead for every format here
                    boolean allZero = true;
                    for (int i = 0; i < rows.rowBytes && allZero; i++) {
                        allZero = b.get(at + i) == 0;
                    }
                    rowDead[row] = allZero;
                    if (keepBlocks) {
                        for (int u = 0; u < nu; u++) {
                            posKeys[u * n + row] = anyKeys[row * nu + u];
                        }
                    }
                    continue;
                }
                for (int k = 0; k < nb; k++) {
                    decode(f, b, at + k * blockBytes, v, lv, k * f.block);
                }
                // zeros, dead columns, norm, max
                double maxAbs = 0;
                int firstNz = -1;
                long zw = 0;
                for (int j = 0; j < cols; j++) {
                    float x = v[j];
                    if (x == 0f) {
                        zw++;
                    } else {
                        used[j >>> 6] |= 1L << j;
                        if (firstNz < 0) {
                            firstNz = j;
                        }
                        maxAbs = Math.max(maxAbs, Math.abs(x));
                    }
                }
                zeroW[w] += zw;
                rowDead[row] = firstNz < 0;
                // zero units
                for (int u = 0; u < nu; u++) {
                    boolean z = true;
                    for (int j = u * unit; j < (u + 1) * unit && z; j++) {
                        z = v[j] == 0f;
                    }
                    if (z) {
                        zeroB[w]++;
                    }
                }
                // scale- and sign-normalized row
                int sgn = firstNz >= 0 && v[firstNz] < 0 ? -1 : 1;
                long hs = 3;
                if (firstNz >= 0) {
                    double inv = sgn / maxAbs;
                    for (int j = 0; j < cols; j++) {
                        long q = Math.round(v[j] * inv * (1 << 20));
                        hs = mix(hs ^ q) + j;
                    }
                }
                rowScaled[row] = Double.isFinite(maxAbs) ? hs : mix(row + 0x5EEDL);
                if (lev) {
                    // sign-normalize the level pattern only for symmetric levels
                    int ls = 1;
                    if (f.symmetric()) {
                        for (int j = 0; j < cols; j++) {
                            if (lv[j] != 0) {
                                ls = lv[j] < 0 ? -1 : 1;
                                break;
                            }
                        }
                    }
                    rowPattern[row] = hashLevels(lv, 0, cols, ls, 5);
                }
                if (keepBlocks) {
                    for (int u = 0; u < nu; u++) {
                        long key;
                        if (lev) {
                            int ls = 1;
                            boolean any = false;
                            if (f.symmetric()) {
                                for (int j = u * unit; j < (u + 1) * unit; j++) {
                                    if (lv[j] != 0) {
                                        ls = lv[j] < 0 ? -1 : 1;
                                        any = true;
                                        break;
                                    }
                                }
                            } else {
                                any = true;
                            }
                            key = any ? hashLevels(lv, u * unit, unit, ls, 11 + u) : 0;
                        } else {
                            key = anyKeys[row * nu + u];
                        }
                        // all-zero units are counted as zero blocks, not as duplicates
                        boolean z = true;
                        for (int j = u * unit; j < (u + 1) * unit && z; j++) {
                            z = v[j] == 0f;
                        }
                        posKeys[u * n + row] = z ? Long.MIN_VALUE : key;
                    }
                }
                if (sim != null) {
                    long lo = 0, hi = 0;
                    for (int p = 0; p < SIM_BITS; p++) {
                        double s = 0;
                        int[] tc = tapCol[p];
                        boolean[] tn = tapNeg[p];
                        for (int k = 0; k < SIM_TAPS; k++) {
                            s += tn[k] ? -v[tc[k]] : v[tc[k]];
                        }
                        // sign-normalize: a row and its negation hash alike (bit 0 decides)
                        if (s > 0) {
                            if (p < 64) {
                                lo |= 1L << p;
                            } else {
                                hi |= 1L << (p - 64);
                            }
                        }
                    }
                    if ((lo & 1) != 0) {
                        lo = ~lo;
                        hi = ~hi;
                    }
                    sim[2 * row] = lo;
                    sim[2 * row + 1] = hi;
                }
            }
        });

        // ---- reduce pass 1
        for (int w = 0; w < threads; w++) {
            r.zeroWeights += zeroW[w];
            r.zeroBlocks += zeroB[w];
        }
        if (dec) {
            long[] all = new long[(cols + 63) / 64];
            for (long[] u : colsUsed) {
                for (int i = 0; i < all.length; i++) {
                    all[i] |= u[i];
                }
            }
            long usedCols = 0;
            for (long x : all) {
                usedCols += Long.bitCount(x);
            }
            r.deadCols = cols - usedCols;
        }
        long dead = 0;
        for (boolean d : rowDead) {
            if (d) {
                dead++;
            }
        }
        r.deadRows = dead;
        r.dupRowsExact = dupLive(rowExact, rowDead);
        if (rowScaled != null) {
            r.dupRowsScaled = dupLive(rowScaled, rowDead);
        }
        if (rowPattern != null) {
            r.dupRowsPattern = dupLive(rowPattern, rowDead);
        }
        if (keepBlocks) {
            long dupPos = 0;
            for (int u = 0; u < nu; u++) {
                int a = u * n, b = a + n;
                Arrays.sort(posKeys, a, b);
                int live = a;
                while (live < b && posKeys[live] == Long.MIN_VALUE) {
                    live++;
                }
                dupPos += (b - live) - distinct(posKeys, live, b);
            }
            r.dupBlocksSamePos = dupPos;
            Arrays.sort(anyKeys);
            r.dupBlocksAnywhere = anyKeys.length - distinct(anyKeys, 0, anyKeys.length);
        }



        // ---- near duplicates from SimHash bands
        if (sim != null && n > 1) {
            nearDuplicates(r, rows, sim, rowDead, n, cols);
        }

        // ---- pass 2: shared sub-patterns, position by position
        if (lev) {
            patterns(r, rows, n, cols);
        }
        r.seconds = (System.nanoTime() - start) / 1e9;
        return r;
    }

    private static long dupLive(long[] h, boolean[] dead) {
        long[] live = new long[h.length];
        int k = 0;
        for (int i = 0; i < h.length; i++) {
            if (!dead[i]) {
                live[k++] = h[i];
            }
        }
        Arrays.sort(live, 0, k);
        return k - distinct(live, 0, k);
    }

    private void nearDuplicates(Result r, Rows rows, long[] sim, boolean[] dead, int n, int cols) throws Exception {
        int band = Math.max(16, Math.min(32, 64 - Long.numberOfLeadingZeros(n) + 3));
        int bands = SIM_BITS / band;
        Set<Long> pairs = new HashSet<>();
        long[] keys = new long[n];
        int maxHam = 40; // |cos| 0.9 gives about 18 of 128 bits; random rows about 64
        for (int bnd = 0; bnd < bands && pairs.size() < 2_000_000; bnd++) {
            int k = 0;
            for (int i = 0; i < n; i++) {
                if (dead[i]) {
                    continue;
                }
                long bits = bits(sim, i, bnd * band, band);
                keys[k++] = bits << 32 | i;
            }
            Arrays.sort(keys, 0, k);
            for (int s = 0; s < k; ) {
                int e = s;
                while (e < k && (keys[e] >>> 32) == (keys[s] >>> 32)) {
                    e++;
                }
                int lim = Math.min(e, s + 64);
                for (int a = s; a < lim; a++) {
                    for (int b = a + 1; b < lim; b++) {
                        int i = (int) keys[a], j = (int) keys[b];
                        int ham = Long.bitCount(sim[2 * i] ^ sim[2 * j]) + Long.bitCount(sim[2 * i + 1] ^ sim[2 * j + 1]);
                        if (ham <= maxHam) {
                            pairs.add((long) Math.min(i, j) << 32 | Math.max(i, j));
                        }
                    }
                }
                s = e;
            }
        }
        if (pairs.isEmpty()) {
            return;
        }
        long[] ps = pairs.stream().mapToLong(Long::longValue).toArray();
        Arrays.sort(ps);
        if (ps.length > 300_000) {
            ps = Arrays.copyOf(ps, 300_000);
        }
        double[] best = new double[n];
        long[] cnt90 = new long[threads];
        double[] mx = new double[threads];
        long[] mxPair = new long[threads];
        final long[] fps = ps;
        Fmt f = rows.t.fmt();
        ThreadLocal<float[][]> bufs = ThreadLocal.withInitial(() -> new float[][] {new float[cols], new float[cols]});
        ThreadLocal<byte[]> lb = ThreadLocal.withInitial(() -> new byte[cols]);
        parallel(fps.length, 512, (w, from, to) -> {
            float[][] vb = bufs.get();
            byte[] lv = lb.get();
            for (long p = from; p < to; p++) {
                int i = (int) (fps[(int) p] >>> 32), j = (int) fps[(int) p];
                row(rows, f, i, vb[0], lv);
                row(rows, f, j, vb[1], lv);
                double dot = 0, ni = 0, nj = 0;
                for (int c = 0; c < cols; c++) {
                    dot += (double) vb[0][c] * vb[1][c];
                    ni += (double) vb[0][c] * vb[0][c];
                    nj += (double) vb[1][c] * vb[1][c];
                }
                double cos = Math.abs(dot) / Math.sqrt(ni * nj + 1e-30);
                if (cos >= 0.9) {
                    cnt90[w]++;
                }
                synchronized (best) {
                    best[i] = Math.max(best[i], cos);
                    best[j] = Math.max(best[j], cos);
                }
                if (cos > mx[w]) {
                    mx[w] = cos;
                    mxPair[w] = fps[(int) p];
                }
            }
        });
        for (int w = 0; w < threads; w++) {
            r.nearPairs90 += cnt90[w];
            if (mx[w] > r.nearMax) {
                r.nearMax = mx[w];
                r.nearExample = "rows " + (mxPair[w] >>> 32) + " and " + (int) mxPair[w];
            }
        }
        for (double c : best) {
            if (c >= 0.95) {
                r.nearRows95++;
            }
            if (c >= 0.99) {
                r.nearRows99++;
            }
        }
    }

    private static long bits(long[] sim, int i, int from, int len) {
        long out = 0;
        for (int k = 0; k < len; k++) {
            int p = from + k;
            long word = p < 64 ? sim[2 * i] : sim[2 * i + 1];
            out = out << 1 | ((word >>> (p & 63)) & 1);
        }
        return out;
    }

    private static void row(Rows rows, Fmt f, int row, float[] v, byte[] lv) {
        ByteBuffer b = rows.window(row);
        int at = rows.offset(row);
        int nb = v.length / f.block;
        for (int k = 0; k < nb; k++) {
            decode(f, b, at + k * f.bytes, v, lv, k * f.block);
        }
    }

    /**
     * For each group size g and each run of g inputs (a position), the distinct level patterns
     * the rows use there. Work goes position block by position block, all rows at a time.
     */
    private void patterns(Result r, Rows rows, int n, int cols) throws Exception {
        Fmt f = rows.t.fmt();
        int a = f.maxLevel() - f.minLevel() + 1;
        List<Integer> gs = new ArrayList<>();
        for (int g : GROUPS) {
            if (f.scaleGroup() % g == 0 && Math.pow(a, g) <= 65536) {
                gs.add(g);
            }
        }
        int ng = gs.size();
        r.g = gs.stream().mapToInt(Integer::intValue).toArray();
        r.patternsUsed = new long[ng];
        r.precompute = new long[ng];
        r.groupsNonzero = new long[ng];
        r.entropyBits = new double[ng];
        r.globalEntropyBits = new double[ng];
        if (ng == 0) {
            return;
        }
        int[] space = new int[ng];
        for (int i = 0; i < ng; i++) {
            space[i] = (int) Math.pow(a, r.g[i]);
        }
        int nb = cols / f.block;
        long[][] used = new long[threads][ng];
        long[][] pre = new long[threads][ng];
        long[][] nonzero = new long[threads][ng];
        double[][] ent = new double[threads][ng];
        long[][][] global = new long[threads][ng][];
        for (int w = 0; w < threads; w++) {
            for (int i = 0; i < ng; i++) {
                global[w][i] = new long[space[i]];
            }
        }
        int minLevel = f.minLevel();
        boolean sym = f.symmetric();
        parallel(nb, 1, (w, from, to) -> {
            float[] v = new float[f.block];
            byte[] lv = new byte[f.block];
            int[][][] counts = new int[ng][][];
            for (int i = 0; i < ng; i++) {
                counts[i] = new int[f.block / r.g[i]][space[i]];
            }
            for (long k = from; k < to; k++) {
                for (int i = 0; i < ng; i++) {
                    for (int[] c : counts[i]) {
                        Arrays.fill(c, 0);
                    }
                }
                for (int row = 0; row < n; row++) {
                    ByteBuffer b = rows.window(row);
                    decode(f, b, rows.offset(row) + (int) k * f.bytes, v, lv, 0);
                    for (int i = 0; i < ng; i++) {
                        int g = r.g[i];
                        int[][] c = counts[i];
                        for (int p = 0; p < f.block / g; p++) {
                            int code = 0;
                            for (int j = 0; j < g; j++) {
                                code = code * a + (lv[p * g + j] - minLevel);
                            }
                            c[p][code]++;
                        }
                    }
                }
                for (int i = 0; i < ng; i++) {
                    int g = r.g[i];
                    int zeroCode = 0;
                    for (int j = 0; j < g; j++) {
                        zeroCode = zeroCode * a + (0 - minLevel);
                    }
                    long[] gl = global[w][i];
                    for (int[] c : counts[i]) {
                        long distinct = 0;
                        long standalone = 0; // each used pattern summed on its own: nonzeros - 1 adds
                        double h = 0;
                        for (int code = 0; code < c.length; code++) {
                            int m = c[code];
                            if (m == 0) {
                                continue;
                            }
                            gl[code] += m;
                            double pr = (double) m / n;
                            h -= pr * Math.log(pr);
                            if (code == zeroCode) {
                                continue;
                            }
                            nonzero[w][i] += m;
                            if (sym) {
                                int neg = negate(code, g, a);
                                // count a pattern and its negation once: only the smaller code
                                // if both are used, else whichever is used
                                if (neg < code && c[neg] > 0) {
                                    continue;
                                }
                            }
                            distinct++;
                            standalone += Math.max(0, nonzeroDigits(code, g, a, -minLevel) - 1);
                        }
                        used[w][i] += distinct;
                        // or the whole table, each entry one add from a neighbour
                        long full = sym ? (space[i] - 1) / 2 : space[i] - 1;
                        pre[w][i] += Math.min(standalone, full);
                        ent[w][i] += h / Math.log(2);
                    }
                }
            }
        });
        for (int i = 0; i < ng; i++) {
            long[] gl = new long[space[i]];
            for (int w = 0; w < threads; w++) {
                r.patternsUsed[i] += used[w][i];
                r.precompute[i] += pre[w][i];
                r.groupsNonzero[i] += nonzero[w][i];
                r.entropyBits[i] += ent[w][i];
                for (int c = 0; c < gl.length; c++) {
                    gl[c] += global[w][i][c];
                }
            }
            r.entropyBits[i] /= cols; // sum over positions of per-position bits per row, per weight
            double total = 0;
            for (long m : gl) {
                total += m;
            }
            double h = 0;
            for (long m : gl) {
                if (m > 0) {
                    double pr = m / total;
                    h -= pr * Math.log(pr);
                }
            }
            r.globalEntropyBits[i] = h / Math.log(2) / r.g[i];
            if (i == 0) {
                // level marginals, from the narrowest patterns
                double[] marg = new double[a];
                for (int code = 0; code < gl.length; code++) {
                    int c = code;
                    for (int j = 0; j < r.g[0]; j++) {
                        marg[c % a] += gl[code];
                        c /= a;
                    }
                }
                double sum = Arrays.stream(marg).sum();
                double hm = 0;
                for (int k = 0; k < a; k++) {
                    marg[k] /= sum;
                    if (marg[k] > 0) {
                        hm -= marg[k] * Math.log(marg[k]) / Math.log(2);
                    }
                }
                r.levelEntropyBits = hm;
                r.marginal = marg;
            }
        }
        // the same counts for a matrix of independent levels with these marginals
        r.randomAdds = new double[ng];
        for (int i = 0; i < ng; i++) {
            int g = r.g[i];
            int zeroDigit = -minLevel;
            double standalone = 0, pz = 1;
            for (int j = 0; j < g; j++) {
                pz *= r.marginal[zeroDigit];
            }
            for (int code = 0; code < space[i]; code++) {
                int nz = nonzeroDigits(code, g, a, zeroDigit);
                if (nz == 0) {
                    continue;
                }
                double pr = prob(r.marginal, code, g, a);
                if (sym) {
                    int neg = negate(code, g, a);
                    if (neg < code) {
                        continue;
                    }
                    if (neg != code) {
                        pr += prob(r.marginal, neg, g, a); // the pattern or its negation
                    }
                }
                standalone += (1 - Math.pow(1 - Math.min(1, pr), n)) * Math.max(0, nz - 1);
            }
            long full = sym ? (space[i] - 1) / 2 : space[i] - 1;
            double positions = (double) cols / g;
            r.randomAdds[i] = positions * (Math.min(standalone, full) + n * (1 - pz));
        }
    }

    private static double prob(double[] marg, int code, int g, int a) {
        double pr = 1;
        for (int j = 0; j < g; j++) {
            pr *= marg[code % a];
            code /= a;
        }
        return pr;
    }

    private static int nonzeroDigits(int code, int g, int a, int zeroDigit) {
        int k = 0;
        for (int j = 0; j < g; j++) {
            if (code % a != zeroDigit) {
                k++;
            }
            code /= a;
        }
        return k;
    }

    private static int negate(int code, int g, int a) {
        // levels -1..1 coded 0..2: negation maps code digit d to 2 - d
        int out = 0;
        int mul = 1;
        for (int j = 0; j < g; j++) {
            int d = code % a;
            code /= a;
            out += (a - 1 - d) * mul;
            mul *= a;
        }
        return out;
    }

    // ------------------------------------------------------------------ report
    static String pct(double part, double whole) {
        return whole <= 0 ? "-" : String.format(Locale.ROOT, "%.2f%%", 100 * part / whole);
    }

    static String human(double x) {
        String[] u = {"", "K", "M", "G", "T"};
        int i = 0;
        while (Math.abs(x) >= 1000 && i < u.length - 1) {
            x /= 1000;
            i++;
        }
        return String.format(Locale.ROOT, i == 0 ? "%.0f%s" : "%.2f%s", x, u[i]);
    }

    static String fmtName(Result r) {
        return r.fmt == null ? "type" + r.typeId : r.fmt.name();
    }

    static void report(PrintStream out, Model m, List<Result> rs, double seconds) {
        out.println("# Weight redundancy: " + m.path.getFileName());
        out.println();
        Object arch = m.meta.get("general.architecture");
        Object name = m.meta.get("general.name");
        out.printf(Locale.ROOT, "Model: %s (%s), %d tensors analysed in %.0f s.%n%n", name, arch, rs.size(), seconds);

        double macs = 0, bytes = 0, deadRowMacs = 0, dupRowMacs = 0, patRowMacs = 0, zeroBlockMacs = 0,
                dupPosMacs = 0, nnz = 0, lutAdds = 0, lutMacs = 0, dupAnyBytes = 0, nearMacs = 0, ent = 0, entBits = 0,
                lutRandom = 0, levEnt = 0;
        for (Result r : rs) {
            double mm = r.macs();
            macs += mm;
            bytes += r.bytes;
            if (mm == 0) {
                continue;
            }
            deadRowMacs += (double) r.deadRows * r.cols;
            dupRowMacs += (double) r.dupRowsScaled * r.cols;
            patRowMacs += (double) r.dupRowsPattern * r.cols;
            double unit = (double) r.cols * r.rows / Math.max(1, r.blocks);
            zeroBlockMacs += r.zeroBlocks * unit;
            if (r.dupBlocksSamePos > 0) {
                dupPosMacs += r.dupBlocksSamePos * unit;
            }
            nearMacs += (double) r.nearRows99 * r.cols;
            if (r.dupBlocksAnywhere > 0) {
                dupAnyBytes += (double) r.dupBlocksAnywhere * r.bytes / Math.max(1, r.blocks);
            }
            nnz += (double) r.rows * r.cols - r.zeroWeights;
            int bg = r.bestG();
            if (bg >= 0) {
                lutAdds += r.lutAdds(bg);
                lutRandom += r.randomAdds[bg];
                levEnt += r.levelEntropyBits * r.rows * r.cols;
                lutMacs += mm;
                int g8 = r.g.length - 1;
                ent += r.globalEntropyBits[g8] * r.rows * r.cols;
                entBits += r.storedBitsPerWeight() * r.rows * r.cols;
            }
        }
        out.println("## Overall (matrix products per token, embeddings used as lookups left out)");
        out.println();
        out.println("| measure | work or bytes | share |");
        out.println("|---|---|---|");
        out.printf(Locale.ROOT, "| multiply-adds per token (dense) | %s | 100%% |%n", human(macs));
        out.printf(Locale.ROOT, "| zero weights (a sparse kernel could skip) | %s | %s |%n", human(macs - nnz), pct(macs - nnz, macs));
        out.printf(Locale.ROOT, "| dead output rows (always 0) | %s | %s |%n", human(deadRowMacs), pct(deadRowMacs, macs));
        out.printf(Locale.ROOT, "| rows that repeat another row up to scale and sign | %s | %s |%n", human(dupRowMacs), pct(dupRowMacs, macs));
        out.printf(Locale.ROOT, "| rows that repeat another row's levels (other scales) | %s | %s |%n", human(patRowMacs), pct(patRowMacs, macs));
        out.printf(Locale.ROOT, "| rows with a near twin, abs cosine >= 0.99 | %s | %s |%n", human(nearMacs), pct(nearMacs, macs));
        out.printf(Locale.ROOT, "| all-zero blocks | %s | %s |%n", human(zeroBlockMacs), pct(zeroBlockMacs, macs));
        out.printf(Locale.ROOT, "| blocks repeating another row's levels at the same inputs | %s | %s |%n", human(dupPosMacs), pct(dupPosMacs, macs));
        if (lutMacs > 0) {
            out.printf(Locale.ROOT, "| adds with shared sub-pattern lookups (best g per tensor), on level-format tensors | %s of %s | %s fewer |%n",
                    human(lutAdds), human(lutMacs), pct(lutMacs - lutAdds, lutMacs));
            out.printf(Locale.ROOT, "| the same for random levels with the same level frequencies (control) | %s of %s | %s fewer |%n",
                    human(lutRandom), human(lutMacs), pct(lutMacs - lutRandom, lutMacs));
            out.printf(Locale.ROOT, "| entropy of single levels (independent coding) vs stored bits | %.3f vs %.3f bits/weight | %s smaller |%n",
                    levEnt / Math.max(1, lutMacs), entBits / Math.max(1, lutMacs), pct(entBits - levEnt, entBits));
            out.printf(Locale.ROOT, "| entropy of the widest level patterns (one code book per tensor) vs stored bits | %.3f vs %.3f bits/weight | %s smaller |%n",
                    ent / Math.max(1, lutMacs), entBits / Math.max(1, lutMacs), pct(entBits - ent, entBits));
        }
        out.printf(Locale.ROOT, "| stored blocks identical to another block (codebook could drop) | %s bytes of %s | %s |%n",
                human(dupAnyBytes), human(bytes), pct(dupAnyBytes, bytes));
        out.println();

        out.println("## Per tensor");
        out.println();
        out.println("Shares are of the tensor's rows, weights or blocks. `lut g` is the group size with the fewest adds;"
                + " `adds/MAC` is lookup-table adds per dense multiply-add; `rows/pattern` is how many rows share each"
                + " distinct pattern at a position on average.");
        out.println();
        out.println("| tensor | type | rows x cols | zero w | dead rows | dead cols | dup rows (bytes / scale+sign / levels) | near >=0.99 | max abs cos | zero blk | dup blk same pos | dup blk any | lut g | adds/MAC | adds/MAC if random | rows/pattern | entropy b/w (level / patterns, one book / per position) | stored b/w | s |");
        out.println("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
        for (Result r : rs) {
            double w = (double) r.rows * r.cols;
            int bg = r.bestG();
            String lut = "-", apm = "-", rpp = "-", entS = "-", rnd = "-";
            if (bg >= 0) {
                lut = String.valueOf(r.g[bg]);
                apm = String.format(Locale.ROOT, "%.3f", r.lutAdds(bg) / w);
                rnd = String.format(Locale.ROOT, "%.3f", r.randomAdds[bg] / w);
                rpp = String.format(Locale.ROOT, "%.1f", (double) r.groupsNonzero[bg] / Math.max(1, r.patternsUsed[bg]));
                int last = r.g.length - 1;
                entS = String.format(Locale.ROOT, "%.3f / %.3f / %.3f (g=%d)", r.levelEntropyBits, r.globalEntropyBits[last],
                        r.entropyBits[last], r.g[last]);
            }
            out.printf(Locale.ROOT, "| %s%s | %s | %d x %d | %s | %d | %d | %d / %d / %d | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %.3f | %.1f |%n",
                    r.name, r.lookup ? " (lookup)" : "", fmtName(r), r.rows, r.cols,
                    r.fmt != null && r.fmt.decodes() ? pct(r.zeroWeights, w) : "-",
                    r.deadRows, r.deadCols, r.dupRowsExact, r.dupRowsScaled, r.dupRowsPattern, r.nearRows99,
                    r.fmt != null && r.fmt.decodes() && r.nearMax > 0 ? String.format(Locale.ROOT, "%.3f", r.nearMax) : "<0.9",
                    pct(r.zeroBlocks, r.blocks),
                    r.dupBlocksSamePos < 0 ? "skipped" : pct(r.dupBlocksSamePos, r.blocks),
                    r.dupBlocksAnywhere < 0 ? "skipped" : pct(r.dupBlocksAnywhere, r.blocks),
                    lut, apm, rnd, rpp, entS, r.fmt == null ? 0.0 : r.storedBitsPerWeight(), r.seconds);
        }
    }

    static void csv(Path p, List<Result> rs) throws IOException {
        StringBuilder sb = new StringBuilder(
                "tensor,type,rows,cols,lookup,zero_weights,dead_rows,dead_cols,dup_rows_exact,dup_rows_scaled,dup_rows_levels,"
                        + "near_pairs_90,near_rows_95,near_rows_99,near_max,zero_blocks,blocks,dup_blocks_same_pos,dup_blocks_any");
        for (int g : GROUPS) {
            sb.append(",patterns_g").append(g).append(",precompute_adds_g").append(g).append(",nonzero_groups_g").append(g).append(",entropy_pos_g").append(g)
                    .append(",entropy_global_g").append(g);
        }
        sb.append(",seconds\n");
        for (Result r : rs) {
            sb.append(String.join(",", r.name, fmtName(r), "" + r.rows, "" + r.cols, "" + r.lookup, "" + r.zeroWeights,
                    "" + r.deadRows, "" + r.deadCols, "" + r.dupRowsExact, "" + r.dupRowsScaled, "" + r.dupRowsPattern,
                    "" + r.nearPairs90, "" + r.nearRows95, "" + r.nearRows99, String.format(Locale.ROOT, "%.4f", r.nearMax),
                    "" + r.zeroBlocks, "" + r.blocks, "" + r.dupBlocksSamePos, "" + r.dupBlocksAnywhere));
            for (int g : GROUPS) {
                int i = -1;
                for (int k = 0; k < r.g.length; k++) {
                    if (r.g[k] == g) {
                        i = k;
                    }
                }
                if (i < 0) {
                    sb.append(",,,,,");
                } else {
                    sb.append(String.format(Locale.ROOT, ",%d,%d,%d,%.4f,%.4f", r.patternsUsed[i], r.precompute[i], r.groupsNonzero[i],
                            r.entropyBits[i], r.globalEntropyBits[i]));
                }
            }
            sb.append(String.format(Locale.ROOT, ",%.2f%n", r.seconds));
        }
        Files.writeString(p, sb.toString());
    }

    // ------------------------------------------------------------------ main
    public static void main(String[] args) throws Exception {
        if (args.length == 0) {
            System.err.println("usage: java WeightRedundancy.java model.gguf [--filter REGEX] [--max-tensors N]"
                    + " [--out report.md] [--csv tensors.csv] [--threads N] [--no-near] [--dump TENSOR ROW]");
            System.exit(2);
        }
        Path file = Path.of(args[0]);
        Pattern filter = null;
        int maxTensors = Integer.MAX_VALUE;
        Path out = null, csvOut = null;
        int threads = Runtime.getRuntime().availableProcessors();
        boolean near = true;
        String dumpTensor = null;
        long dumpRow = 0;
        for (int i = 1; i < args.length; i++) {
            switch (args[i]) {
                case "--filter" -> filter = Pattern.compile(args[++i]);
                case "--max-tensors" -> maxTensors = Integer.parseInt(args[++i]);
                case "--out" -> out = Path.of(args[++i]);
                case "--csv" -> csvOut = Path.of(args[++i]);
                case "--threads" -> threads = Integer.parseInt(args[++i]);
                case "--no-near" -> near = false;
                case "--dump" -> {
                    dumpTensor = args[++i];
                    dumpRow = Long.parseLong(args[++i]);
                }
                default -> throw new IllegalArgumentException("unknown option " + args[i]);
            }
        }
        Model m = new Model(file);
        try (FileChannel ch = FileChannel.open(file, StandardOpenOption.READ)) {
            if (dumpTensor != null) {
                for (Tensor t : m.tensors) {
                    if (t.name().equals(dumpTensor)) {
                        Rows rows = new Rows(ch, m.dataStart, t);
                        float[] v = new float[(int) t.cols()];
                        row(rows, t.fmt(), (int) dumpRow, v, new byte[v.length]);
                        StringBuilder sb = new StringBuilder();
                        for (float x : v) {
                            sb.append(x).append('\n');
                        }
                        System.out.print(sb);
                    }
                }
                return;
            }
            boolean tiedOutput = m.tensors.stream().noneMatch(t -> t.name().equals("output.weight"));
            WeightRedundancy wr = new WeightRedundancy(m, threads, near);
            List<Result> rs = new ArrayList<>();
            long t0 = System.nanoTime();
            int done = 0;
            for (Tensor t : m.tensors) {
                if (t.ne().length < 2 || t.rows() < 2 || t.cols() < 32 || (filter != null && !filter.matcher(t.name()).find())) {
                    continue;
                }
                if (done++ >= maxTensors) {
                    break;
                }
                if (t.fmt() == null || t.cols() % t.fmt().block != 0 || t.rows() > Integer.MAX_VALUE / 2) {
                    System.err.println("skip " + t.name() + " (type " + t.typeId() + ")");
                    continue;
                }
                boolean lookup = t.name().startsWith("token_embd") && !tiedOutput;
                Result r = wr.analyze(ch, t, lookup);
                rs.add(r);
                System.err.printf(Locale.ROOT, "%-40s %-7s %7d x %-6d dup %d/%d/%d near99 %d zero %.1f%% %s %.1fs%n", r.name,
                        fmtName(r), r.rows, r.cols, r.dupRowsExact, r.dupRowsScaled, r.dupRowsPattern, r.nearRows99,
                        100.0 * r.zeroWeights / ((double) r.rows * r.cols),
                        r.bestG() >= 0 ? String.format(Locale.ROOT, "lut g=%d adds/MAC %.3f", r.g[r.bestG()],
                                r.lutAdds(r.bestG()) / ((double) r.rows * r.cols)) : "", r.seconds);
            }
            wr.pool.shutdown();
            double secs = (System.nanoTime() - t0) / 1e9;
            report(System.out, m, rs, secs);
            if (out != null) {
                try (PrintStream ps = new PrintStream(Files.newOutputStream(out), true, StandardCharsets.UTF_8)) {
                    report(ps, m, rs, secs);
                }
            }
            if (csvOut != null) {
                csv(csvOut, rs);
            }
        }
    }
}
