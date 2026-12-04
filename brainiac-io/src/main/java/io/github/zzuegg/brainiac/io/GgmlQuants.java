package io.github.zzuegg.brainiac.io;

import io.github.zzuegg.brainiac.tensor.spi.RawValues;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;

/** Decodes GGML's block-quantized formats into values, block by block, as llama.cpp does. */
final class GgmlQuants {

    private static final ValueLayout.OfLong LONG = ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfInt INT = ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private GgmlQuants() {
    }

    /** Receives value {@code i} as {@code q * scale + offset}, q a whole number. */
    interface Sink {
        void put(int i, int q, float scale, float offset);

        /**
         * Says, before the values of a group starting at {@code i}, how its scale and offset
         * factor: {@code scale = scaleCode * d} and {@code offset = offsetCode * m}, products in float.
         */
        default void factors(int i, int scaleCode, int offsetCode, float d, float m) {
        }
    }

    /** A sink that keeps the levels of a row and the scale and offset of each of its groups. */
    static final class Row implements Sink {
        private final byte[] levels;
        private final float[] scales;
        private final float[] offsets;
        private final byte[] scaleCodes;
        private final byte[] offsetCodes;
        private final float[] d;
        private final float[] m;
        private final int group;
        // groups are powers of two (16 or 32) in every format: a mask and a shift, not a
        // division per value, which made decoding 1.4 to 2.5 times slower
        private final int shift;

        Row(int length, int group) {
            int groups = length / group;
            this.levels = new byte[length];
            this.scales = new float[groups];
            this.offsets = new float[groups];
            this.scaleCodes = new byte[groups];
            this.offsetCodes = new byte[groups];
            this.d = new float[groups];
            this.m = new float[groups];
            this.group = group;
            this.shift = Integer.bitCount(group) == 1 ? Integer.numberOfTrailingZeros(group) : -1;
        }

        byte[] levels() {
            return levels;
        }

        float[] scales() {
            return scales;
        }

        float[] offsets() {
            return offsets;
        }

        byte[] scaleCodes() {
            return scaleCodes;
        }

        byte[] offsetCodes() {
            return offsetCodes;
        }

        float[] d() {
            return d;
        }

        float[] m() {
            return m;
        }

        @Override
        public void factors(int i, int scaleCode, int offsetCode, float d, float m) {
            int g = groupOf(i);
            scaleCodes[g] = (byte) scaleCode;
            offsetCodes[g] = (byte) offsetCode;
            this.d[g] = d;
            this.m[g] = m;
        }

        @Override
        public void put(int i, int q, float scale, float offset) {
            levels[i] = (byte) q;
            if (startsGroup(i)) {
                scales[groupOf(i)] = scale;
                offsets[groupOf(i)] = offset;
            }
        }

        /** Sets the scale and offset of the group starting at {@code i}. */
        void group(int i, float scale, float offset) {
            scales[groupOf(i)] = scale;
            offsets[groupOf(i)] = offset;
        }

        private boolean startsGroup(int i) {
            return shift >= 0 ? (i & (group - 1)) == 0 : i % group == 0;
        }

        private int groupOf(int i) {
            return shift >= 0 ? i >>> shift : i / group;
        }
    }

    /** A sink that only computes the values, rounding as llama.cpp does. */
    private record Values(double[] y, int base) implements Sink {
        @Override
        public void put(int i, int q, float scale, float offset) {
            y[base + i] = offset == 0 ? q * scale : q * scale + offset;
        }
    }

    static double[] decode(Gguf.Format format, MemorySegment m, long count) {
        double[] y = new double[Math.toIntExact(count)];
        switch (format) {
            case I8, I16, I32, I64 -> {
                for (int i = 0; i < y.length; i++) {
                    long at = (long) i * format.bytes;
                    y[i] = switch (format) {
                        case I8 -> i8(m, at);
                        case I16 -> m.get(RawValues.SHORT, at);
                        case I32 -> m.get(INT, at);
                        default -> m.get(LONG, at);
                    };
                }
                return y;
            }
            default -> {
            }
        }
        // in pieces of whole blocks, in parallel
        int blocks = Math.toIntExact(count / format.block);
        int perTask = Math.max(1, 65536 / format.block);
        java.util.stream.IntStream.range(0, Math.ceilDiv(blocks, perTask)).parallel().forEach(task -> {
            int first = task * perTask;
            int n = Math.min(blocks, first + perTask) - first;
            levels(format, m.asSlice((long) first * format.bytes, (long) n * format.bytes), (long) n * format.block,
                    new Values(y, first * format.block));
        });
        return y;
    }

    /** A sink that computes float values, as {@link Values} does. */
    private record Floats(float[] y, int base) implements Sink {
        @Override
        public void put(int i, int q, float scale, float offset) {
            y[base + i] = offset == 0 ? q * scale : q * scale + offset;
        }
    }

    private static final ThreadLocal<byte[]> BLOCK_BYTES = ThreadLocal.withInitial(() -> new byte[0]);

    /** Decodes {@code count} values (whole blocks) of a quantized format into floats, in parallel. */
    static float[] decodeFloatsParallel(Gguf.Format format, MemorySegment m, long count) {
        float[] y = new float[Math.toIntExact(count)];
        int blocks = Math.toIntExact(count / format.block);
        int perTask = Math.max(1, 65536 / format.block);
        java.util.stream.IntStream.range(0, Math.ceilDiv(blocks, perTask)).parallel().forEach(task -> {
            int first = task * perTask;
            int n = Math.min(blocks, first + perTask) - first;
            decodeFloats(format, m.asSlice((long) first * format.bytes, (long) n * format.bytes), n * format.block, y,
                    first * format.block);
        });
        return y;
    }

    /**
     * Decodes {@code count} values, whole blocks, into floats: the values {@link #decode}
     * gives, rounded to float. The formats of most large models (MXFP4, Q8_0, Q4_K, Q6_K,
     * IQ4_XS) are decoded from an array copy of the blocks, the others block by block from
     * the segment.
     */
    static void decodeFloats(Gguf.Format format, MemorySegment m, int count, float[] y, int at) {
        int blocks = count / format.block;
        switch (format) {
            case F32 -> MemorySegment.copy(m, RawValues.FLOAT, 0, y, at, count);
            case F16, BF16 -> {
                for (int i = 0; i < count; i++) {
                    short bits = m.get(RawValues.SHORT, 2L * i);
                    y[at + i] = format == Gguf.Format.F16 ? Float.float16ToFloat(bits)
                            : Float.intBitsToFloat((bits & 0xFFFF) << 16);
                }
            }
            case MXFP4, Q8_0, Q3_K, Q4_K, Q6_K, IQ4_XS, IQ3_XXS -> {
                int bytes = Math.toIntExact((long) blocks * format.bytes);
                byte[] b = BLOCK_BYTES.get();
                if (b.length < bytes) {
                    b = new byte[bytes];
                    BLOCK_BYTES.set(b);
                }
                MemorySegment.copy(m, ValueLayout.JAVA_BYTE, 0, b, 0, bytes);
                for (int k = 0; k < blocks; k++) {
                    int from = k * format.bytes;
                    int o = at + k * format.block;
                    switch (format) {
                        case MXFP4 -> mxfp4(b, from, y, o);
                        case Q8_0 -> {
                            float d = f16(b, from);
                            for (int j = 0; j < 32; j++) {
                                y[o + j] = b[from + 2 + j] * d;
                            }
                        }
                        case Q3_K -> q3k(b, from, y, o);
                        case Q4_K -> q4k(b, from, y, o);
                        case Q6_K -> q6k(b, from, y, o);
                        case IQ3_XXS -> iq3xxs(b, from, y, o);
                        default -> iq4xs(b, from, y, o);
                    }
                }
            }
            case TQ1_0, TQ2_0, Q1_0, Q2_0, PQ2_0, PTQ1_0 -> {
                int bytes = Math.toIntExact((long) blocks * format.bytes);
                byte[] b = BLOCK_BYTES.get();
                if (b.length < bytes) {
                    b = new byte[bytes];
                    BLOCK_BYTES.set(b);
                }
                MemorySegment.copy(m, ValueLayout.JAVA_BYTE, 0, b, 0, bytes);
                byte[] lv = new byte[format.block];
                for (int k = 0; k < blocks; k++) {
                    float d = lowBit(format, b, k * format.bytes, lv);
                    int o = at + k * format.block;
                    for (int j = 0; j < format.block; j++) {
                        y[o + j] = lv[j] * d;
                    }
                }
            }
            default -> levels(format, m, count, new Floats(y, at));
        }
    }

    // ---------------------------------------------------------------- ternary and 1-bit
    // llama.cpp's TQ1_0, TQ2_0, Q1_0 and Q2_0 (ggml-quants.c) and PrismML's PQ2_0 and PTQ1_0
    // (the Bonsai models; ggml-org/llama.cpp#29077, #29672): one float16 scale per block, each
    // value a level of -1, 0 or 1 (2 for the 2-bit codes 11) times the scale.

    /** Trit {@code n} (0 to 4) of byte {@code b}, at {@code 5 b + n}: ((uint8) (b 3^n) * 3) >> 8, less 1. */
    static final byte[] TRITS = new byte[256 * 5];
    /** The four 2-bit codes of byte {@code b}, lowest first, less 1, at {@code 4 b}. */
    static final byte[] TWO_BITS = new byte[256 * 4];
    /** The eight bits of byte {@code b}, lowest first, as -1 or 1, at {@code 8 b}. */
    static final byte[] SIGNS = new byte[256 * 8];

    static {
        int[] pow3 = {1, 3, 9, 27, 81};
        for (int b = 0; b < 256; b++) {
            for (int n = 0; n < 5; n++) {
                int q = (b * pow3[n]) & 0xFF;
                TRITS[5 * b + n] = (byte) (((q * 3) >>> 8) - 1);
            }
            for (int l = 0; l < 4; l++) {
                TWO_BITS[4 * b + l] = (byte) (((b >>> (2 * l)) & 3) - 1);
            }
            for (int i = 0; i < 8; i++) {
                SIGNS[8 * b + i] = (byte) (((b >>> i) & 1) == 1 ? 1 : -1);
            }
        }
    }

    /**
     * Decodes the block at {@code at} in {@code b}, of a ternary or 1-bit format, into its
     * levels {@code lv[0, format.block)}, in llama.cpp's order.
     *
     * @return the block's scale
     */
    static float lowBit(Gguf.Format format, byte[] b, int at, byte[] lv) {
        switch (format) {
            case TQ1_0 -> {
                trits(b, at, 48, 4, lv);
                return f16(b, at + 52);
            }
            case PTQ1_0 -> {
                trits(b, at, 24, 2, lv);
                return f16(b, at + 26);
            }
            case TQ2_0 -> {
                // byte m of each 32 holds values m, 32 + m, 64 + m and 96 + m of its 128
                for (int j = 0; j < 64; j += 32) {
                    for (int l = 0; l < 4; l++) {
                        for (int m = 0; m < 32; m++) {
                            lv[4 * j + 32 * l + m] = TWO_BITS[4 * (b[at + j + m] & 0xFF) + l];
                        }
                    }
                }
                return f16(b, at + 64);
            }
            case Q2_0, PQ2_0 -> {
                for (int j = 0; j < format.block / 4; j++) {
                    System.arraycopy(TWO_BITS, 4 * (b[at + 2 + j] & 0xFF), lv, 4 * j, 4);
                }
                return f16(b, at);
            }
            case Q1_0 -> {
                for (int j = 0; j < 16; j++) {
                    System.arraycopy(SIGNS, 8 * (b[at + 2 + j] & 0xFF), lv, 8 * j, 8);
                }
                return f16(b, at);
            }
            default -> throw new IllegalArgumentException(format + " is not a ternary or 1-bit format");
        }
    }

    /**
     * TQ1_0 and PTQ1_0: {@code qs} bytes of five trits each, read in runs of 32, 16 and 8 bytes
     * (each run gives trit 0 of every byte, then trit 1, and so on), then {@code qh} bytes of
     * four trits, trit by trit.
     */
    private static void trits(byte[] b, int at, int qs, int qh, byte[] lv) {
        int y = 0;
        int j = 0;
        for (int c = 32; c >= 8; c /= 2) {
            for (; j + c <= qs; j += c) {
                for (int n = 0; n < 5; n++) {
                    for (int m = 0; m < c; m++) {
                        lv[y++] = TRITS[5 * (b[at + j + m] & 0xFF) + n];
                    }
                }
            }
        }
        for (int n = 0; n < 4; n++) {
            for (int h = 0; h < qh; h++) {
                lv[y++] = TRITS[5 * (b[at + qs + h] & 0xFF) + n];
            }
        }
    }

    /** Precomputed E8M0 scales: {@code 2^(e - 128)} for unsigned byte {@code e}, bit-exact with {@link Math#scalb}. */
    private static final float[] E8M0 = new float[256];

    static {
        for (int i = 0; i < 256; i++) {
            E8M0[i] = Math.scalb(1f, i - 128);
        }
    }

    private static void mxfp4(byte[] b, int at, float[] y, int o) {
        float d = E8M0[b[at] & 0xFF];
        for (int j = 0; j < 16; j++) {
            int q = b[at + 1 + j] & 0xFF;
            y[o + j] = MXFP4_VALUES[q & 0xF] * d;
            y[o + j + 16] = MXFP4_VALUES[q >>> 4] * d;
        }
    }

    private static void iq4xs(byte[] b, int at, float[] y, int o) {
        float d = f16(b, at);
        int high = (b[at + 2] & 0xFF) | ((b[at + 3] & 0xFF) << 8);
        for (int ib = 0; ib < 8; ib++) {
            int ls = (((b[at + 4 + ib / 2] & 0xFF) >>> (4 * (ib % 2))) & 0xF) | (((high >>> (2 * ib)) & 3) << 4);
            float scale = d * (ls - 32);
            int qs = at + 8 + 16 * ib;
            int out = o + 32 * ib;
            for (int j = 0; j < 16; j++) {
                int q = b[qs + j] & 0xFF;
                y[out + j] = IQ4[q & 0xF] * scale;
                y[out + j + 16] = IQ4[q >>> 4] * scale;
            }
        }
    }

    /** As q4k, from an array into floats. */
    private static void q4k(byte[] b, int at, float[] y, int o) {
        float d = f16(b, at);
        float min = f16(b, at + 2);
        int scales = at + 4;
        int q = at + 16;
        int out = o;
        for (int is = 0; is < 8; is += 2) {
            int s0;
            int m0;
            int s1;
            int m1;
            if (is < 4) {
                s0 = b[scales + is] & 63;
                m0 = b[scales + is + 4] & 63;
                s1 = b[scales + is + 1] & 63;
                m1 = b[scales + is + 5] & 63;
            } else {
                s0 = (b[scales + is + 4] & 0xF) | (((b[scales + is - 4] & 0xFF) >>> 6) << 4);
                m0 = ((b[scales + is + 4] & 0xFF) >>> 4) | (((b[scales + is] & 0xFF) >>> 6) << 4);
                s1 = (b[scales + is + 5] & 0xF) | (((b[scales + is - 3] & 0xFF) >>> 6) << 4);
                m1 = ((b[scales + is + 5] & 0xFF) >>> 4) | (((b[scales + is + 1] & 0xFF) >>> 6) << 4);
            }
            float d1 = d * s0;
            float o1 = -(min * m0);
            float d2 = d * s1;
            float o2 = -(min * m1);
            for (int l = 0; l < 32; l++) {
                int v = b[q + l];
                int lo = v & 0xF;
                int hi = (v >>> 4) & 0xF;
                y[out + l] = o1 == 0 ? lo * d1 : lo * d1 + o1;
                y[out + 32 + l] = o2 == 0 ? hi * d2 : hi * d2 + o2;
            }
            out += 64;
            q += 32;
        }
    }

    /** As q6k, from an array into floats. */
    private static void q6k(byte[] b, int at, float[] y, int o) {
        int ql = at;
        int qh = at + 128;
        int sc = at + 192;
        float d = f16(b, at + 208);
        int out = o;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; l++) {
                int h = b[qh + l] & 0xFF;
                int lo = b[ql + l] & 0xFF;
                int hi = b[ql + l + 32] & 0xFF;
                int g = l / 16;
                y[out + l] = (((lo & 0xF) | ((h & 3) << 4)) - 32) * (d * b[sc + g]);
                y[out + l + 32] = (((hi & 0xF) | (((h >>> 2) & 3) << 4)) - 32) * (d * b[sc + g + 2]);
                y[out + l + 64] = (((lo >>> 4) | (((h >>> 4) & 3) << 4)) - 32) * (d * b[sc + g + 4]);
                y[out + l + 96] = (((hi >>> 4) | (((h >>> 6) & 3) << 4)) - 32) * (d * b[sc + g + 6]);
            }
            out += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }

    /**
     * Rows per scale of the formats that {@link #levels} reads, or 0: 32 for the simple
     * formats, Q4_K and Q5_K; 16 for Q2_K, Q3_K and Q6_K.
     */
    static int group(Gguf.Format format) {
        return switch (format) {
            case Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, IQ4_NL, IQ4_XS, MXFP4, IQ2_XXS, IQ3_XXS, IQ3_S, IQ1_S,
                    TQ1_0, TQ2_0 -> 32;
            // one scale for the whole block: kept per 32 values, each written four times over,
            // the Bonsai models took 1.2 GB more on the device than one per block
            case Q1_0, Q2_0, PQ2_0, PTQ1_0 -> format.block;
            case Q2_K, Q3_K, Q6_K, IQ2_XS, IQ2_S, IQ1_M -> 16;
            default -> 0;
        };
    }

    /** Bits per level, as {@link #levels} gives them (unsigned where the format has an offset). */
    static int bits(Gguf.Format format) {
        return switch (format) {
            case Q2_K, TQ1_0, PTQ1_0, Q1_0 -> 2;
            case Q3_K, TQ2_0, Q2_0, PQ2_0 -> 3;   // levels -1 to 2: 2 bits do not hold a signed 2
            case Q4_0, Q4_1, Q4_K -> 4;
            case Q5_0, Q5_1, Q5_K -> 5;
            case Q6_K -> 6;
            default -> 8;
        };
    }

    /** Whether {@link #levels} reports the format's scales and offsets as {@linkplain Sink#factors factors}. */
    static boolean factored(Gguf.Format format) {
        return switch (format) {
            case Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_XXS, IQ3_S -> true;
            default -> false;
        };
    }

    /** Whether the format adds an offset per group (its levels are then unsigned). */
    static boolean offsets(Gguf.Format format) {
        return format == Gguf.Format.Q4_1 || format == Gguf.Format.Q5_1 || format == Gguf.Format.Q2_K
                || format == Gguf.Format.Q4_K || format == Gguf.Format.Q5_K;
    }

    /** Reads every value as a level, a scale and an offset. */
    static void levels(Gguf.Format format, MemorySegment m, long count, Sink y) {
        int blocks = (int) (count / format.block);
        boolean fast = format == Gguf.Format.Q3_K || format == Gguf.Format.Q4_K || format == Gguf.Format.Q6_K
                || format == Gguf.Format.Q8_0 || format == Gguf.Format.IQ3_XXS || format == Gguf.Format.IQ4_XS
                || format == Gguf.Format.MXFP4;
        if (fast && y instanceof Values v) {
            // through a row, then each value as put would compute it from the same factors
            Row row = new Row(blocks * format.block, group(format));
            levels(format, m, count, row);
            int shift = Integer.numberOfTrailingZeros(row.group);
            for (int i = 0; i < blocks * format.block; i++) {
                int g = i >>> shift;
                v.put(i, row.levels[i], row.scales[g], row.offsets[g]);
            }
            return;
        }
        if (y instanceof Row row && fast) {
            // the formats of most models, decoded from an array copy of the blocks: no bounds
            // check and no call per value
            byte[] b = new byte[Math.toIntExact((long) blocks * format.bytes)];
            MemorySegment.copy(m, ValueLayout.JAVA_BYTE, 0, b, 0, b.length);
            for (int k = 0; k < blocks; k++) {
                int at = k * format.bytes;
                int o = k * format.block;
                switch (format) {
                    case Q3_K -> q3k(b, at, row, o);
                    case Q4_K -> q4k(b, at, row, o);
                    case Q6_K -> q6k(b, at, row, o);
                    case IQ3_XXS -> iq3xxs(b, at, row, o);
                    case IQ4_XS -> iq4xs(b, at, row, o);
                    case MXFP4 -> mxfp4(b, at, row, o);
                    default -> q80(b, at, row, o);
                }
            }
            return;
        }
        for (int b = 0; b < blocks; b++) {
            long at = (long) b * format.bytes;
            int o = b * format.block;
            switch (format) {
                case Q4_0 -> q4(m, at, y, o, false);
                case Q4_1 -> q4(m, at, y, o, true);
                case Q5_0 -> q5(m, at, y, o, false);
                case Q5_1 -> q5(m, at, y, o, true);
                case Q8_0 -> {
                    float d = f16(m, at);
                    y.factors(o, 1, 0, d, 0);
                    for (int j = 0; j < 32; j++) {
                        y.put(o + j, i8(m, at + 2 + j), d, 0);
                    }
                }
                case Q8_1 -> {
                    float d = f16(m, at);
                    for (int j = 0; j < 32; j++) {
                        y.put(o + j, i8(m, at + 4 + j), d, 0);
                    }
                }
                case Q2_K -> q2k(m, at, y, o);
                case Q3_K -> q3k(m, at, y, o);
                case Q4_K -> q4k(m, at, y, o);
                case Q5_K -> q5k(m, at, y, o);
                case Q6_K -> q6k(m, at, y, o);
                case IQ4_NL -> nonLinear(m, at + 2, y, o, IQ4, f16(m, at));
                case IQ4_XS -> iq4xs(m, at, y, o);
                case IQ2_XXS -> iq2xxs(m, at, y, o);
                case IQ2_XS -> iq2xs(m, at, y, o);
                case IQ2_S -> iq2s(m, at, y, o);
                case IQ3_XXS -> iq3xxs(m, at, y, o);
                case IQ3_S -> iq3s(m, at, y, o);
                case IQ1_S -> iq1s(m, at, y, o);
                case IQ1_M -> iq1m(m, at, y, o);
                case TQ1_0, TQ2_0, Q1_0, Q2_0, PQ2_0, PTQ1_0 -> {
                    byte[] lv = new byte[format.block];
                    byte[] blk = new byte[format.bytes];
                    MemorySegment.copy(m, ValueLayout.JAVA_BYTE, at, blk, 0, format.bytes);
                    float d = lowBit(format, blk, 0, lv);
                    for (int j = 0; j < format.block; j++) {
                        y.put(o + j, lv[j], d, 0);
                    }
                }
                case MXFP4 -> nonLinear(m, at + 1, y, o, MXFP4_VALUES, Math.scalb(1f, u8(m, at) - 128));
                case Q8_K -> {
                    float d = m.get(RawValues.FLOAT, at);
                    for (int j = 0; j < 256; j++) {
                        y.put(o + j, i8(m, at + 4 + j), d, 0);
                    }
                }
                default -> throw new IllegalArgumentException("cannot decode " + format);
            }
        }
    }

    /** IQ4_NL's and IQ4_XS's sixteen levels (llama.cpp's kvalues_iq4nl). */
    private static final int[] IQ4 = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

    /** MXFP4's sixteen E2M1 values, doubled to whole numbers (the scale is halved to match). */
    private static final int[] MXFP4_VALUES = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

    /** 32 values from 16 bytes of 4-bit indices into a table: low nibbles first, then high. */
    private static void nonLinear(MemorySegment m, long qs, Sink y, int o, int[] table, float d) {
        for (int j = 0; j < 16; j++) {
            int q = u8(m, qs + j);
            y.put(o + j, table[q & 0xF], d, 0);
            y.put(o + j + 16, table[q >>> 4], d, 0);
        }
    }

    private static void iq4xs(MemorySegment m, long at, Sink y, int o) {
        float d = f16(m, at);
        int high = Short.toUnsignedInt(m.get(RawValues.SHORT, at + 2));
        long low = at + 4;
        long qs = at + 8;
        for (int ib = 0; ib < 8; ib++) {
            int ls = ((u8(m, low + ib / 2) >>> (4 * (ib % 2))) & 0xF) | (((high >>> (2 * ib)) & 3) << 4);
            int code = ls - 32;
            y.factors(o + 32 * ib, code, 0, d, 0);
            nonLinear(m, qs + 16L * ib, y, o + 32 * ib, IQ4, d * code);
        }
    }

    // ---------------------------------------------------------------- i-quants
    // Grids of whole levels from llama.cpp's ggml-common.h, as gguf-py unpacks them (iq-grids.bin):
    // iq2xxs 256x8, iq2xs 512x8, iq2s 1024x8, iq3xxs 256x4, iq3s 512x4, iq1s 2048x8.

    private static final byte[] GRIDS;
    private static final int IQ2XXS = 0;
    private static final int IQ2XS = IQ2XXS + 256 * 8;
    private static final int IQ2S = IQ2XS + 512 * 8;
    private static final int IQ3XXS = IQ2S + 1024 * 8;
    private static final int IQ3S = IQ3XXS + 256 * 4;
    private static final int IQ1S = IQ3S + 512 * 4;

    static {
        try (java.io.InputStream in = GgmlQuants.class.getResourceAsStream("iq-grids.bin")) {
            GRIDS = java.util.Objects.requireNonNull(in, "iq-grids.bin").readAllBytes();
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
        if (GRIDS.length != IQ1S + 2048 * 8) {
            throw new IllegalStateException("iq-grids.bin has " + GRIDS.length + " bytes");
        }
    }

    /** Seven sign bits and an eighth that makes their count even (llama.cpp's ksigns_iq2xs). */
    private static int signs(int index) {
        return index | ((Integer.bitCount(index) & 1) << 7);
    }

    private static int sign(int bits, int j) {
        return (bits >>> j & 1) != 0 ? -1 : 1;
    }

    private static long u32(MemorySegment m, long at) {
        return Integer.toUnsignedLong(m.get(INT, at));
    }

    private static int u16(MemorySegment m, long at) {
        return Short.toUnsignedInt(m.get(RawValues.SHORT, at));
    }

    private static void iq2xxs(MemorySegment m, long at, Sink y, int o) {
        float d = f16(m, at);
        for (int ib = 0; ib < 8; ib++) {
            long a0 = u32(m, at + 2 + 8L * ib);
            long a1 = u32(m, at + 6 + 8L * ib);
            float db = d * (0.5f + (a1 >>> 28)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                int grid = IQ2XXS + (int) (a0 >>> (8 * l) & 0xFF) * 8;
                int bits = signs((int) (a1 >>> (7 * l) & 0x7F));
                for (int j = 0; j < 8; j++) {
                    y.put(o + 32 * ib + 8 * l + j, GRIDS[grid + j] * sign(bits, j), db, 0);
                }
            }
        }
    }

    private static void iq2xs(MemorySegment m, long at, Sink y, int o) {
        float d = f16(m, at);
        long scales = at + 66;
        for (int i = 0; i < 32; i++) {   // 32 groups of 8 values, two per scale
            int q = u16(m, at + 2 + 2L * i);
            int s = u8(m, scales + i / 4) >>> (4 * (i / 2 % 2)) & 0xF;
            float db = d * (0.5f + s) * 0.25f;
            int grid = IQ2XS + (q & 511) * 8;
            int bits = signs(q >>> 9);
            for (int j = 0; j < 8; j++) {
                y.put(o + 8 * i + j, GRIDS[grid + j] * sign(bits, j), db, 0);
            }
        }
    }

    private static void iq2s(MemorySegment m, long at, Sink y, int o) {
        float d = f16(m, at);
        long qs = at + 2;
        long sg = at + 34;
        long qh = at + 66;
        long scales = at + 74;
        for (int i = 0; i < 32; i++) {
            int index = u8(m, qs + i) | (u8(m, qh + i / 4) >>> (2 * (i % 4)) & 3) << 8;
            int s = u8(m, scales + i / 4) >>> (4 * (i / 2 % 2)) & 0xF;
            float db = d * (0.5f + s) * 0.25f;
            int bits = u8(m, sg + i);
            int grid = IQ2S + index * 8;
            for (int j = 0; j < 8; j++) {
                y.put(o + 8 * i + j, GRIDS[grid + j] * sign(bits, j), db, 0);
            }
        }
    }

    private static void iq3xxs(MemorySegment m, long at, Sink y, int o) {
        float d = f16(m, at);
        float d4 = d * 0.25f;
        long qs = at + 2;
        for (int ib = 0; ib < 8; ib++) {
            long a = u32(m, at + 66 + 4L * ib);
            int code = 1 + 2 * (int) (a >>> 28);
            float db = d4 * code;
            y.factors(o + 32 * ib, code, 0, d4, 0);
            for (int l = 0; l < 4; l++) {
                int bits = signs((int) (a >>> (7 * l) & 0x7F));
                for (int j = 0; j < 8; j++) {
                    int grid = IQ3XXS + u8(m, qs + 8L * ib + 2 * l + j / 4) * 4;
                    y.put(o + 32 * ib + 8 * l + j, GRIDS[grid + j % 4] * sign(bits, j), db, 0);
                }
            }
        }
    }

    private static void iq3s(MemorySegment m, long at, Sink y, int o) {
        float d = f16(m, at);
        long qs = at + 2;
        long qh = at + 66;
        long sg = at + 74;
        long scales = at + 106;
        for (int i = 0; i < 64; i++) {   // 64 groups of 4 values
            int index = u8(m, qs + i) | (u8(m, qh + i / 8) >>> (i % 8) & 1) << 8;
            int ib = i / 8;
            int s = u8(m, scales + ib / 2) >>> (4 * (ib % 2)) & 0xF;
            int code = 1 + 2 * s;
            float db = d * code;
            if ((i & 7) == 0) {
                y.factors(o + 4 * i, code, 0, d, 0);
            }
            int grid = IQ3S + index * 4;
            for (int j = 0; j < 4; j++) {
                int v = 4 * i + j;
                y.put(o + v, GRIDS[grid + j] * sign(u8(m, sg + v / 8), v % 8), db, 0);
            }
        }
    }

    /** IQ1_S: levels -1, 0, 1 shifted by 1/8 of the step, kept as 8 times the level plus or minus 1. */
    private static void iq1s(MemorySegment m, long at, Sink y, int o) {
        float d = f16(m, at);
        long qs = at + 2;
        for (int ib = 0; ib < 8; ib++) {
            int h = u16(m, at + 34 + 2L * ib);
            float dl = d * (2 * (h >>> 12 & 7) + 1) / 8;
            int delta = (h & 0x8000) == 0 ? 1 : -1;
            for (int l = 0; l < 4; l++) {
                int grid = IQ1S + (u8(m, qs + 4L * ib + l) | (h >>> (3 * l) & 7) << 8) * 8;
                for (int j = 0; j < 8; j++) {
                    y.put(o + 32 * ib + 8 * l + j, 8 * GRIDS[grid + j] + delta, dl, 0);
                }
            }
        }
    }

    private static void iq1m(MemorySegment m, long at, Sink y, int o) {
        long qs = at;
        long qh = at + 32;
        int[] sc = new int[4];
        for (int k = 0; k < 4; k++) {
            sc[k] = u16(m, at + 48 + 2L * k);
        }
        short bits = (short) ((sc[0] & 0xF000) >>> 12 | (sc[1] & 0xF000) >>> 8 | (sc[2] & 0xF000) >>> 4 | sc[3] & 0xF000);
        float d = Float.float16ToFloat(bits);
        for (int i = 0; i < 32; i++) {   // 32 groups of 8 values, two per scale
            int nibble = u8(m, qh + i / 2) >>> (4 * (i % 2)) & 0xF;
            int index = u8(m, qs + i) | (nibble & 7) << 8;
            int delta = (nibble & 8) == 0 ? 1 : -1;
            int k = i / 2;   // sixteen 3-bit scales, four per 16-bit word
            float dl = d * (2 * (sc[k / 4] >>> (3 * (k % 4)) & 7) + 1) / 8;
            int grid = IQ1S + index * 8;
            for (int j = 0; j < 8; j++) {
                y.put(o + 8 * i + j, 8 * GRIDS[grid + j] + delta, dl, 0);
            }
        }
    }

    private static float f16(MemorySegment m, long at) {
        return Float.float16ToFloat(m.get(RawValues.SHORT, at));
    }

    private static int u8(MemorySegment m, long at) {
        return Byte.toUnsignedInt(m.get(ValueLayout.JAVA_BYTE, at));
    }

    private static int i8(MemorySegment m, long at) {
        return m.get(ValueLayout.JAVA_BYTE, at);
    }

    private static void q4(MemorySegment m, long at, Sink y, int o, boolean min) {
        float d = f16(m, at);
        float mn = min ? f16(m, at + 2) : 0;
        y.factors(o, 1, min ? 1 : 0, d, mn);
        long qs = at + (min ? 4 : 2);
        for (int j = 0; j < 16; j++) {
            int q = u8(m, qs + j);
            if (min) {
                y.put(o + j, q & 0xF, d, mn);
                y.put(o + j + 16, q >>> 4, d, mn);
            } else {
                y.put(o + j, (q & 0xF) - 8, d, 0);
                y.put(o + j + 16, (q >>> 4) - 8, d, 0);
            }
        }
    }

    private static void q5(MemorySegment m, long at, Sink y, int o, boolean min) {
        float d = f16(m, at);
        float mn = min ? f16(m, at + 2) : 0;
        y.factors(o, 1, min ? 1 : 0, d, mn);
        long hAt = at + (min ? 4 : 2);
        int qh = m.get(INT, hAt);
        long qs = hAt + 4;
        for (int j = 0; j < 16; j++) {
            int q = u8(m, qs + j);
            int x0 = (q & 0xF) | (((qh >>> j) & 1) << 4);
            int x1 = (q >>> 4) | (((qh >>> (j + 16)) & 1) << 4);
            if (min) {
                y.put(o + j, x0, d, mn);
                y.put(o + j + 16, x1, d, mn);
            } else {
                y.put(o + j, x0 - 16, d, 0);
                y.put(o + j + 16, x1 - 16, d, 0);
            }
        }
    }

    private static void q2k(MemorySegment m, long at, Sink y, int o) {
        long scales = at;
        long qs = at + 16;
        float d = f16(m, at + 80);
        float min = f16(m, at + 82);
        int is = 0;
        int out = o;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                int sc = u8(m, scales + is++);
                float dl = d * (sc & 0xF);
                float ml = min * (sc >>> 4);
                y.factors(out, sc & 0xF, sc >>> 4, d, -min);
                for (int l = 0; l < 16; l++) {
                    y.put(out++, (u8(m, qs + l) >>> shift) & 3, dl, -ml);
                }
                sc = u8(m, scales + is++);
                dl = d * (sc & 0xF);
                ml = min * (sc >>> 4);
                y.factors(out, sc & 0xF, sc >>> 4, d, -min);
                for (int l = 0; l < 16; l++) {
                    y.put(out++, (u8(m, qs + l + 16) >>> shift) & 3, dl, -ml);
                }
                shift += 2;
            }
            qs += 32;
        }
    }

    private static void q3k(MemorySegment m, long at, Sink y, int o) {
        long hm = at;
        long qs = at + 32;
        long sAt = at + 96;
        float d = f16(m, at + 108);
        int[] aux = {m.get(INT, sAt), m.get(INT, sAt + 4), m.get(INT, sAt + 8), 0};
        int kmask1 = 0x03030303;
        int kmask2 = 0x0f0f0f0f;
        int tmp = aux[2];
        aux[2] = ((aux[0] >>> 4) & kmask2) | (((tmp >>> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >>> 4) & kmask2) | (((tmp >>> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | ((tmp & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >>> 2) & kmask1) << 4);
        byte[] scales = new byte[16];
        for (int i = 0; i < 16; i++) {
            scales[i] = (byte) (aux[i / 4] >>> (8 * (i % 4)));
        }
        int bit = 1;
        int is = 0;
        int out = o;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                y.factors(out, scales[is] - 32, 0, d, 0);
                float dl = d * (scales[is++] - 32);
                for (int l = 0; l < 16; l++) {
                    int q = (u8(m, qs + l) >>> shift) & 3;
                    y.put(out++, q - ((u8(m, hm + l) & bit) != 0 ? 0 : 4), dl, 0);
                }
                y.factors(out, scales[is] - 32, 0, d, 0);
                dl = d * (scales[is++] - 32);
                for (int l = 0; l < 16; l++) {
                    int q = (u8(m, qs + l + 16) >>> shift) & 3;
                    y.put(out++, q - ((u8(m, hm + l + 16) & bit) != 0 ? 0 : 4), dl, 0);
                }
                shift += 2;
                bit <<= 1;
            }
            qs += 32;
        }
    }

    /** The 6-bit scale and min number {@code j} of a K-quant super-block. */
    private static int[] scaleMin(MemorySegment m, long q, int j) {
        if (j < 4) {
            return new int[] {u8(m, q + j) & 63, u8(m, q + j + 4) & 63};
        }
        return new int[] {(u8(m, q + j + 4) & 0xF) | ((u8(m, q + j - 4) >>> 6) << 4),
                (u8(m, q + j + 4) >>> 4) | ((u8(m, q + j) >>> 6) << 4)};
    }

    private static float f16(byte[] b, int at) {
        return Float.float16ToFloat((short) ((b[at] & 0xFF) | (b[at + 1] << 8)));
    }

    private static void q80(byte[] b, int at, Row y, int o) {
        float d = f16(b, at);
        y.factors(o, 1, 0, d, 0);
        y.group(o, d, 0);
        System.arraycopy(b, at + 2, y.levels, o, 32);
    }

    private static int i32(byte[] b, int at) {
        return (b[at] & 0xFF) | ((b[at + 1] & 0xFF) << 8) | ((b[at + 2] & 0xFF) << 16) | (b[at + 3] << 24);
    }

    /** As mxfp4, from an array into a row. */
    private static void mxfp4(byte[] b, int at, Row y, int o) {
        float d = E8M0[b[at] & 0xFF];
        y.group(o, d, 0);
        byte[] levels = y.levels;
        for (int j = 0; j < 16; j++) {
            int q = b[at + 1 + j] & 0xFF;
            levels[o + j] = (byte) MXFP4_VALUES[q & 0xF];
            levels[o + j + 16] = (byte) MXFP4_VALUES[q >>> 4];
        }
    }

    /** As iq4xs, from an array into a row. */
    private static void iq4xs(byte[] b, int at, Row y, int o) {
        float d = f16(b, at);
        int high = (b[at + 2] & 0xFF) | ((b[at + 3] & 0xFF) << 8);
        byte[] levels = y.levels;
        for (int ib = 0; ib < 8; ib++) {
            int ls = (((b[at + 4 + ib / 2] & 0xFF) >>> (4 * (ib % 2))) & 0xF) | (((high >>> (2 * ib)) & 3) << 4);
            int out = o + 32 * ib;
            int code = ls - 32;
            y.factors(out, code, 0, d, 0);
            y.group(out, d * code, 0);
            int qs = at + 8 + 16 * ib;
            for (int j = 0; j < 16; j++) {
                int q = b[qs + j] & 0xFF;
                levels[out + j] = (byte) IQ4[q & 0xF];
                levels[out + j + 16] = (byte) IQ4[q >>> 4];
            }
        }
    }

    /** As iq3xxs, from an array into floats. */
    private static void iq3xxs(byte[] b, int at, float[] y, int o) {
        float d = f16(b, at) * 0.5f;
        int qs = at + 2;
        for (int ib = 0; ib < 8; ib++) {
            int a = i32(b, at + 66 + 4 * ib);
            float db = d * (0.5f + (a >>> 28));
            int out = o + 32 * ib;
            int q0 = qs + 8 * ib;
            for (int l = 0; l < 4; l++) {
                int bits = signs((a >>> (7 * l)) & 0x7F);
                int g0 = IQ3XXS + (b[q0 + 2 * l] & 0xFF) * 4;
                int g1 = IQ3XXS + (b[q0 + 2 * l + 1] & 0xFF) * 4;
                int base = out + 8 * l;
                y[base] = ((bits & 1) != 0 ? -GRIDS[g0] : GRIDS[g0]) * db;
                y[base + 1] = ((bits & 2) != 0 ? -GRIDS[g0 + 1] : GRIDS[g0 + 1]) * db;
                y[base + 2] = ((bits & 4) != 0 ? -GRIDS[g0 + 2] : GRIDS[g0 + 2]) * db;
                y[base + 3] = ((bits & 8) != 0 ? -GRIDS[g0 + 3] : GRIDS[g0 + 3]) * db;
                y[base + 4] = ((bits & 16) != 0 ? -GRIDS[g1] : GRIDS[g1]) * db;
                y[base + 5] = ((bits & 32) != 0 ? -GRIDS[g1 + 1] : GRIDS[g1 + 1]) * db;
                y[base + 6] = ((bits & 64) != 0 ? -GRIDS[g1 + 2] : GRIDS[g1 + 2]) * db;
                y[base + 7] = ((bits & 128) != 0 ? -GRIDS[g1 + 3] : GRIDS[g1 + 3]) * db;
            }
        }
    }

    /** As iq3xxs, from an array into a row. */
    private static void iq3xxs(byte[] b, int at, Row y, int o) {
        float d4 = f16(b, at) * 0.25f;
        int qs = at + 2;
        byte[] levels = y.levels;
        for (int ib = 0; ib < 8; ib++) {
            int a = i32(b, at + 66 + 4 * ib);
            int code = 1 + 2 * (a >>> 28);
            float db = d4 * code;
            int out = o + 32 * ib;
            y.factors(out, code, 0, d4, 0);
            y.group(out, db, 0);
            int q0 = qs + 8 * ib;
            for (int l = 0; l < 4; l++) {
                int bits = signs((a >>> (7 * l)) & 0x7F);
                int g0 = IQ3XXS + (b[q0 + 2 * l] & 0xFF) * 4;
                int g1 = IQ3XXS + (b[q0 + 2 * l + 1] & 0xFF) * 4;
                int base = out + 8 * l;
                levels[base] = (byte) ((bits & 1) != 0 ? -GRIDS[g0] : GRIDS[g0]);
                levels[base + 1] = (byte) ((bits & 2) != 0 ? -GRIDS[g0 + 1] : GRIDS[g0 + 1]);
                levels[base + 2] = (byte) ((bits & 4) != 0 ? -GRIDS[g0 + 2] : GRIDS[g0 + 2]);
                levels[base + 3] = (byte) ((bits & 8) != 0 ? -GRIDS[g0 + 3] : GRIDS[g0 + 3]);
                levels[base + 4] = (byte) ((bits & 16) != 0 ? -GRIDS[g1] : GRIDS[g1]);
                levels[base + 5] = (byte) ((bits & 32) != 0 ? -GRIDS[g1 + 1] : GRIDS[g1 + 1]);
                levels[base + 6] = (byte) ((bits & 64) != 0 ? -GRIDS[g1 + 2] : GRIDS[g1 + 2]);
                levels[base + 7] = (byte) ((bits & 128) != 0 ? -GRIDS[g1 + 3] : GRIDS[g1 + 3]);
            }
        }
    }

    /** As q3k, from an array into floats. */
    private static void q3k(byte[] b, int at, float[] y, int o) {
        int hm = at;
        int qs = at + 32;
        int sAt = at + 96;
        float d = f16(b, at + 108);
        int raw0 = i32(b, sAt);
        int raw1 = i32(b, sAt + 4);
        int tmp = i32(b, sAt + 8);
        int kmask1 = 0x03030303;
        int kmask2 = 0x0f0f0f0f;
        int a0 = (raw0 & kmask2) | ((tmp & kmask1) << 4);
        int a1 = (raw1 & kmask2) | (((tmp >>> 2) & kmask1) << 4);
        int a2 = ((raw0 >>> 4) & kmask2) | (((tmp >>> 4) & kmask1) << 4);
        int a3 = ((raw1 >>> 4) & kmask2) | (((tmp >>> 6) & kmask1) << 4);
        int bit = 1;
        int out = o;
        for (int half = 0; half < 2; half++) {
            int w0 = half == 0 ? a0 : a2;
            int w1 = half == 0 ? a1 : a3;
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                int sWord = j < 2 ? w0 : w1;
                int sShift = (j & 1) * 16;
                float dl0 = d * (((sWord >>> sShift) & 0xFF) - 32);
                float dl1 = d * (((sWord >>> (sShift + 8)) & 0xFF) - 32);
                for (int l = 0; l < 16; l++) {
                    int q = ((b[qs + l] & 0xFF) >>> shift) & 3;
                    y[out + l] = (q - ((b[hm + l] & bit) != 0 ? 0 : 4)) * dl0;
                }
                for (int l = 0; l < 16; l++) {
                    int q = ((b[qs + l + 16] & 0xFF) >>> shift) & 3;
                    y[out + 16 + l] = (q - ((b[hm + l + 16] & bit) != 0 ? 0 : 4)) * dl1;
                }
                out += 32;
                shift += 2;
                bit <<= 1;
            }
            qs += 32;
        }
    }

    /** As q3k, from an array into a row. */
    private static void q3k(byte[] b, int at, Row y, int o) {
        int hm = at;
        int qs = at + 32;
        int sAt = at + 96;
        float d = f16(b, at + 108);
        int raw0 = i32(b, sAt);
        int raw1 = i32(b, sAt + 4);
        int tmp = i32(b, sAt + 8);
        int kmask1 = 0x03030303;
        int kmask2 = 0x0f0f0f0f;
        int a0 = (raw0 & kmask2) | ((tmp & kmask1) << 4);
        int a1 = (raw1 & kmask2) | (((tmp >>> 2) & kmask1) << 4);
        int a2 = ((raw0 >>> 4) & kmask2) | (((tmp >>> 4) & kmask1) << 4);
        int a3 = ((raw1 >>> 4) & kmask2) | (((tmp >>> 6) & kmask1) << 4);
        byte[] levels = y.levels;
        int bit = 1;
        int out = o;
        for (int half = 0; half < 2; half++) {
            int w0 = half == 0 ? a0 : a2;
            int w1 = half == 0 ? a1 : a3;
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                int sWord = j < 2 ? w0 : w1;
                int sShift = (j & 1) * 16;
                int c0 = ((sWord >>> sShift) & 0xFF) - 32;
                int c1 = ((sWord >>> (sShift + 8)) & 0xFF) - 32;
                y.factors(out, c0, 0, d, 0);
                y.group(out, d * c0, 0);
                y.factors(out + 16, c1, 0, d, 0);
                y.group(out + 16, d * c1, 0);
                for (int l = 0; l < 16; l++) {
                    int q = ((b[qs + l] & 0xFF) >>> shift) & 3;
                    levels[out + l] = (byte) (q - ((b[hm + l] & bit) != 0 ? 0 : 4));
                }
                for (int l = 0; l < 16; l++) {
                    int q = ((b[qs + l + 16] & 0xFF) >>> shift) & 3;
                    levels[out + 16 + l] = (byte) (q - ((b[hm + l + 16] & bit) != 0 ? 0 : 4));
                }
                out += 32;
                shift += 2;
                bit <<= 1;
            }
            qs += 32;
        }
    }

    /** As q4k, from an array into a row. */
    private static void q4k(byte[] b, int at, Row y, int o) {
        float d = f16(b, at);
        float min = f16(b, at + 2);
        int scales = at + 4;
        int q = at + 16;
        byte[] levels = y.levels;
        int out = o;
        for (int is = 0; is < 8; is += 2) {
            int s0;
            int m0;
            int s1;
            int m1;
            if (is < 4) {
                s0 = b[scales + is] & 63;
                m0 = b[scales + is + 4] & 63;
                s1 = b[scales + is + 1] & 63;
                m1 = b[scales + is + 5] & 63;
            } else {
                s0 = (b[scales + is + 4] & 0xF) | (((b[scales + is - 4] & 0xFF) >>> 6) << 4);
                m0 = ((b[scales + is + 4] & 0xFF) >>> 4) | (((b[scales + is] & 0xFF) >>> 6) << 4);
                s1 = (b[scales + is + 5] & 0xF) | (((b[scales + is - 3] & 0xFF) >>> 6) << 4);
                m1 = ((b[scales + is + 5] & 0xFF) >>> 4) | (((b[scales + is + 1] & 0xFF) >>> 6) << 4);
            }
            y.factors(out, s0, m0, d, -min);
            y.group(out, d * s0, -(min * m0));
            y.factors(out + 32, s1, m1, d, -min);
            y.group(out + 32, d * s1, -(min * m1));
            for (int l = 0; l < 32; l++) {
                int v = b[q + l];
                levels[out + l] = (byte) (v & 0xF);
                levels[out + 32 + l] = (byte) ((v >>> 4) & 0xF);
            }
            out += 64;
            q += 32;
        }
    }

    /** As q6k, from an array into a row. */
    private static void q6k(byte[] b, int at, Row y, int o) {
        int ql = at;
        int qh = at + 128;
        int sc = at + 192;
        float d = f16(b, at + 208);
        byte[] levels = y.levels;
        int out = o;
        for (int n = 0; n < 256; n += 128) {
            for (int g = 0; g < 8; g++) {
                int code = b[sc + (g % 2) + (g / 2) * 2];
                y.factors(out + g * 16, code, 0, d, 0);
                y.group(out + g * 16, d * code, 0);
            }
            for (int l = 0; l < 32; l++) {
                int h = b[qh + l] & 0xFF;
                int lo = b[ql + l] & 0xFF;
                int hi = b[ql + l + 32] & 0xFF;
                levels[out + l] = (byte) (((lo & 0xF) | ((h & 3) << 4)) - 32);
                levels[out + l + 32] = (byte) (((hi & 0xF) | (((h >>> 2) & 3) << 4)) - 32);
                levels[out + l + 64] = (byte) (((lo >>> 4) | (((h >>> 4) & 3) << 4)) - 32);
                levels[out + l + 96] = (byte) (((hi >>> 4) | (((h >>> 6) & 3) << 4)) - 32);
            }
            out += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }

    private static void q4k(MemorySegment m, long at, Sink y, int o) {
        float d = f16(m, at);
        float min = f16(m, at + 2);
        long scales = at + 4;
        long q = at + 16;
        int is = 0;
        int out = o;
        for (int j = 0; j < 256; j += 64) {
            int[] a = scaleMin(m, scales, is);
            int[] b = scaleMin(m, scales, is + 1);
            float d1 = d * a[0];
            float m1 = min * a[1];
            float d2 = d * b[0];
            float m2 = min * b[1];
            y.factors(out, a[0], a[1], d, -min);
            for (int l = 0; l < 32; l++) {
                y.put(out++, u8(m, q + l) & 0xF, d1, -m1);
            }
            y.factors(out, b[0], b[1], d, -min);
            for (int l = 0; l < 32; l++) {
                y.put(out++, u8(m, q + l) >>> 4, d2, -m2);
            }
            q += 32;
            is += 2;
        }
    }

    private static void q5k(MemorySegment m, long at, Sink y, int o) {
        float d = f16(m, at);
        float min = f16(m, at + 2);
        long scales = at + 4;
        long qh = at + 16;
        long ql = at + 48;
        int is = 0;
        int u1 = 1;
        int u2 = 2;
        int out = o;
        for (int j = 0; j < 256; j += 64) {
            int[] a = scaleMin(m, scales, is);
            int[] b = scaleMin(m, scales, is + 1);
            float d1 = d * a[0];
            float m1 = min * a[1];
            float d2 = d * b[0];
            float m2 = min * b[1];
            y.factors(out, a[0], a[1], d, -min);
            for (int l = 0; l < 32; l++) {
                y.put(out++, (u8(m, ql + l) & 0xF) + ((u8(m, qh + l) & u1) != 0 ? 16 : 0), d1, -m1);
            }
            y.factors(out, b[0], b[1], d, -min);
            for (int l = 0; l < 32; l++) {
                y.put(out++, (u8(m, ql + l) >>> 4) + ((u8(m, qh + l) & u2) != 0 ? 16 : 0), d2, -m2);
            }
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }

    private static void q6k(MemorySegment m, long at, Sink y, int o) {
        long ql = at;
        long qh = at + 128;
        long sc = at + 192;
        float d = f16(m, at + 208);
        int out = o;
        for (int n = 0; n < 256; n += 128) {
            for (int g = 0; g < 8; g++) {
                y.factors(out + g * 16, i8(m, sc + (g % 2) + (g / 2) * 2), 0, d, 0);
            }
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int h = u8(m, qh + l);
                int q1 = ((u8(m, ql + l) & 0xF) | ((h & 3) << 4)) - 32;
                int q2 = ((u8(m, ql + l + 32) & 0xF) | (((h >>> 2) & 3) << 4)) - 32;
                int q3 = ((u8(m, ql + l) >>> 4) | (((h >>> 4) & 3) << 4)) - 32;
                int q4 = ((u8(m, ql + l + 32) >>> 4) | (((h >>> 6) & 3) << 4)) - 32;
                y.put(out + l, q1, d * i8(m, sc + is), 0);
                y.put(out + l + 32, q2, d * i8(m, sc + is + 2), 0);
                y.put(out + l + 64, q3, d * i8(m, sc + is + 4), 0);
                y.put(out + l + 96, q4, d * i8(m, sc + is + 6), 0);
            }
            out += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}
