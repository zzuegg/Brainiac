package io.github.zzuegg.brainiac.backend.cpu;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.VarHandle;
import java.nio.ByteOrder;

import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * SIMD kernels for {@link BlockKernels}. Only loaded when the {@code jdk.incubator.vector}
 * module is present.
 *
 * <p>The formats of most large models (MXFP4, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS,
 * IQ3_XXS) are multiplied straight
 * from their blocks, without decoding a row into floats first: codes are loaded 8 bytes at
 * a time and widened to 8 floats (the non-linear formats: 16 bytes, looked up in a
 * 16-entry table with one byte shuffle), multiplied by the inputs, and each block's (or
 * sub-block's) sum is scaled once. Q4_K's minimums are folded in through each sub-block's
 * sum of inputs. Needs 8 float lanes (256-bit vectors).
 */
final class VectorBlockKernels {

    private static final VectorSpecies<Float> FLOATS = FloatVector.SPECIES_PREFERRED;
    private static final int LANES = FLOATS.length();
    private static final VectorSpecies<Float> F8 = FloatVector.SPECIES_256;
    private static final VectorSpecies<Float> F16 = FloatVector.SPECIES_512;
    private static final VectorSpecies<Byte> B8 = ByteVector.SPECIES_64;
    private static final VectorSpecies<Byte> B16 = ByteVector.SPECIES_128;
    private static final VectorSpecies<Byte> B32 = ByteVector.SPECIES_256;

    /** MXFP4's E2M1 values, doubled to whole numbers (the scale is halved to match). */
    private static final byte[] MXFP4 = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    /** IQ4_NL's and IQ4_XS's levels (llama.cpp's kvalues_iq4nl). */
    private static final byte[] IQ4 = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

    /**
     * IQ3_XXS's 256 grid points, four levels each, one per byte (llama.cpp's iq3xxs_grid). No
     * level is zero, so negating a byte never borrows from the next one (see {@link #iq3xxs}).
     */
    private static final int[] IQ3XXS_GRID = {
            0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
            0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
            0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
            0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
            0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
            0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
            0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
            0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
            0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
            0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
            0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
            0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
            0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
            0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
            0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
            0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
            0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
            0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
            0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
            0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
            0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
            0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
            0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
            0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
            0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
            0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
            0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
            0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
            0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
            0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
            0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
            0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
    };

    /** Precomputed E8M0 scales: {@code 2^(e - 128)} for unsigned byte {@code e}, bit-exact with {@link Math#scalb}. */
    private static final float[] E8M0 = new float[256];

    /**
     * For each of IQ3_XXS's 7-bit sign indices, a mask with byte {@code j} set to 0xFF where
     * value {@code j} of 8 is negative; the eighth sign makes the count even (ksigns_iq2xs).
     */
    private static final long[] SIGN_MASKS = new long[128];
    private static final long[] SIGN_ADD = new long[128];

    /** Longs and ints accessed in a byte array, little-endian. */
    private static final VarHandle LONGS = MethodHandles.byteArrayViewVarHandle(long[].class, ByteOrder.LITTLE_ENDIAN);
    private static final VarHandle INTS = MethodHandles.byteArrayViewVarHandle(int[].class, ByteOrder.LITTLE_ENDIAN);

    static {
        for (int i = 0; i < 256; i++) {
            E8M0[i] = Math.scalb(1f, i - 128);
        }
        for (int i = 0; i < 128; i++) {
            int bits = i | (Integer.bitCount(i) & 1) << 7;
            long mask = 0;
            for (int j = 0; j < 8; j++) {
                if ((bits >>> j & 1) != 0) {
                    mask |= 0xFFL << (8 * j);
                }
            }
            SIGN_MASKS[i] = mask;
            SIGN_ADD[i] = mask & 0x0101010101010101L;
        }
    }

    /** Each thread's copy of the row being multiplied (see {@link #row}). */
    private static final ThreadLocal<byte[]> ROW = ThreadLocal.withInitial(() -> new byte[0]);
    /** Reusable 256-byte scratch buffer for table-lookup kernels. */
    private static final ThreadLocal<byte[]> SCRATCH = ThreadLocal.withInitial(() -> new byte[256]);
    /** Reusable 8-float scale buffer for block-buffered IQ3_XXS. */
    private static final ThreadLocal<float[]> SCALES8 = ThreadLocal.withInitial(() -> new float[8]);

    private VectorBlockKernels() {
    }

    /** @return whether the fused kernels can run: 8 float lanes or more */
    static boolean fused() {
        return LANES >= 8;
    }

    /** @return whether {@link #dot(String, MemorySegment, long, float[], int, int)} reads this format directly */
    static boolean reads(String format) {
        return fused() && switch (format) {
            case "F32", "MXFP4", "Q8_0", "Q4_K", "Q6_K", "IQ4_XS", "IQ3_XXS", "Q5_K", "Q3_K", "TQ1_0", "TQ2_0", "Q1_0",
                 "Q2_0", "PQ2_0", "PTQ1_0" -> true;
            default -> false;
        };
    }

    /**
     * The dot product of the stored row at {@code row} in {@code m}, of {@code k} values in
     * {@code format}, with {@code x[at, at + k)}.
     */
    static float dot(String format, MemorySegment m, long row, float[] x, int at, int k) {
        return switch (format) {
            case "F32" -> f32(m, row, x, at, k);
            case "MXFP4" -> LANES >= 16 ? mxfp4wide(m, row, x, at, k) : mxfp4(m, row, x, at, k);
            case "Q8_0" -> q80(m, row, x, at, k);
            case "Q4_K" -> q4k(m, row, x, at, k);
            case "Q6_K" -> q6k(m, row, x, at, k);
            case "IQ4_XS" -> LANES >= 16 ? iq4xswide(m, row, x, at, k) : iq4xs(m, row, x, at, k);
            case "IQ3_XXS" -> LANES >= 16 ? iq3xxswide(m, row, x, at, k) : iq3xxs(m, row, x, at, k);
            case "Q5_K" -> q5k(m, row, x, at, k);
            case "Q3_K" -> LANES >= 16 ? q3kwide(m, row, x, at, k) : q3k(m, row, x, at, k);
            case "TQ2_0" -> tq20(m, row, x, at, k);
            case "TQ1_0" -> LANES >= 16 ? tritsWide(m, row, x, at, k, 256, 48, 4) : trits(m, row, x, at, k, 256, 48, 4);
            case "PTQ1_0" -> LANES >= 16 ? ptq10(m, row, x, at, k) : trits(m, row, x, at, k, 128, 24, 2);
            case "Q2_0" -> twoBit(m, row, x, at, k, 64);
            case "PQ2_0" -> twoBit(m, row, x, at, k, 128);
            case "Q1_0" -> q10(m, row, x, at, k);
            default -> throw new IllegalArgumentException(format);
        };
    }

    /**
     * Whether the format's kernel reads the inputs reordered by {@link #reorder}: Q2_0 and PQ2_0
     * keep four neighbouring values in a byte, Q1_0 eight, so the codes for 8 adjacent bytes
     * shifted alike are values 4 (or 8) apart.
     */
    static boolean reordered(String format) {
        return switch (format) {
            case "Q2_0", "PQ2_0", "Q1_0" -> true;
            case "PTQ1_0" -> LANES >= 16;
            default -> false;
        };
    }

    /** Inputs per PTQ1_0 block of 128 as {@link #ptq10} reads them: 5 trits for each of 32 bytes. */
    private static final int PTQ_SPAN = 160;

    /**
     * Rows of {@code x} reordered for {@link #ptq10}: per block of 128 inputs, 160 positions,
     * {@code 32 n + lane} holding the input that trit {@code n} of the block's byte {@code lane}
     * multiplies (24 bytes of five trits, 2 of four, then zeros for the scale and padding).
     */
    private static float[] reorderTrits(float[] x, int m, int k) {
        int blocks = k / 128;
        float[] y = new float[m * blocks * PTQ_SPAN];
        for (int r = 0; r < m; r++) {
            for (int b = 0; b < blocks; b++) {
                int o = r * k + 128 * b;
                int yo = (r * blocks + b) * PTQ_SPAN;
                for (int n = 0; n < 5; n++) {
                    for (int lane = 0; lane < 16; lane++) {
                        y[yo + 32 * n + lane] = x[o + 16 * n + lane];
                    }
                    for (int lane = 0; lane < 8; lane++) {
                        y[yo + 32 * n + 16 + lane] = x[o + 80 + 8 * n + lane];
                    }
                    if (n < 4) {
                        y[yo + 32 * n + 24] = x[o + 120 + 2 * n];
                        y[yo + 32 * n + 25] = x[o + 121 + 2 * n];
                    }
                }
            }
        }
        return y;
    }

    /**
     * Rows {@code [0, m)} of {@code x} {@code [m, k]}, reordered for a {@linkplain #reordered
     * reordered} format: in every 32 inputs (Q2_0, PQ2_0) position {@code 8 l + i} takes input
     * {@code 4 i + l}; in every 64 (Q1_0) position {@code 8 b + i} takes input {@code 8 i + b}.
     */
    static float[] reorder(String format, float[] x, int m, int k) {
        if (format.equals("PTQ1_0")) {
            return reorderTrits(x, m, k);
        }
        int per = format.equals("Q1_0") ? 8 : 4;   // values in a byte
        int span = 8 * per;
        float[] y = new float[m * k];
        for (int r = 0; r < m; r++) {
            for (int c = 0; c < k; c += span) {
                int o = r * k + c;
                for (int i = 0; i < 8; i++) {
                    for (int l = 0; l < per; l++) {
                        y[o + 8 * l + i] = x[o + per * i + l];
                    }
                }
            }
        }
        return y;
    }

    /**
     * TQ2_0: per 32 bytes, byte {@code m} holds values {@code m}, {@code 32 + m}, {@code 64 +
     * m} and {@code 96 + m} in its four 2-bit codes (value = code - 1), so 8 bytes shifted alike
     * give 8 adjacent values.
     */
    private static float tq20(MemorySegment m, long row, float[] x, int at, int k) {
        byte[] q = row(m, row, 66 * (k / 256));
        float sum = 0;
        for (int b = 0; b < k / 256; b++) {
            int o = 66 * b;
            sum += f16(q, o + 64) * tq20Block(q, o, x, at + 256 * b);
        }
        return sum;
    }

    /** One TQ2_0 block's 256 levels times x, unscaled; written out, as {@link #q6kGroup}. */
    private static float tq20Block(byte[] q, int o, float[] x, int xo) {
        FloatVector s = FloatVector.zero(F8);
        for (int j = 0; j < 64; j += 32) {
            for (int c = 0; c < 32; c += 8) {
                ByteVector v = ByteVector.fromArray(B8, q, o + j + c);
                int xb = xo + 4 * j + c;
                s = ((FloatVector) v.and((byte) 3).sub((byte) 1).convertShape(VectorOperators.B2F, F8, 0))
                        .fma(FloatVector.fromArray(F8, x, xb), s);
                s = ((FloatVector) v.lanewise(VectorOperators.LSHR, 2).and((byte) 3).sub((byte) 1)
                        .convertShape(VectorOperators.B2F, F8, 0)).fma(FloatVector.fromArray(F8, x, xb + 32), s);
                s = ((FloatVector) v.lanewise(VectorOperators.LSHR, 4).and((byte) 3).sub((byte) 1)
                        .convertShape(VectorOperators.B2F, F8, 0)).fma(FloatVector.fromArray(F8, x, xb + 64), s);
                s = ((FloatVector) v.lanewise(VectorOperators.LSHR, 6).and((byte) 3).sub((byte) 1)
                        .convertShape(VectorOperators.B2F, F8, 0)).fma(FloatVector.fromArray(F8, x, xb + 96), s);
            }
        }
        return s.reduceLanes(VectorOperators.ADD);
    }

    /**
     * Q2_0 (blocks of 64) and PQ2_0 (128): the scale, then value {@code j}'s code (value = code -
     * 1) in bits {@code 2 (j % 4)} of byte {@code j / 4}. Reads {@linkplain #reorder reordered} x.
     */
    private static float twoBit(MemorySegment m, long row, float[] x, int at, int k, int block) {
        int bytes = 2 + block / 4;
        byte[] q = row(m, row, bytes * (k / block));
        float sum = 0;
        for (int b = 0; b < k / block; b++) {
            int o = bytes * b;
            sum += f16(q, o) * twoBitBlock(q, o + 2, block / 4, x, at + block * b);
        }
        return sum;
    }

    /** {@code n} bytes of 2-bit codes at {@code o} times the reordered x, unscaled. */
    private static float twoBitBlock(byte[] q, int o, int n, float[] x, int xo) {
        FloatVector s = FloatVector.zero(F8);
        for (int c = 0; c < n; c += 8) {
            ByteVector v = ByteVector.fromArray(B8, q, o + c);
            int xb = xo + 4 * c;
            s = ((FloatVector) v.and((byte) 3).sub((byte) 1).convertShape(VectorOperators.B2F, F8, 0))
                    .fma(FloatVector.fromArray(F8, x, xb), s);
            s = ((FloatVector) v.lanewise(VectorOperators.LSHR, 2).and((byte) 3).sub((byte) 1)
                    .convertShape(VectorOperators.B2F, F8, 0)).fma(FloatVector.fromArray(F8, x, xb + 8), s);
            s = ((FloatVector) v.lanewise(VectorOperators.LSHR, 4).and((byte) 3).sub((byte) 1)
                    .convertShape(VectorOperators.B2F, F8, 0)).fma(FloatVector.fromArray(F8, x, xb + 16), s);
            s = ((FloatVector) v.lanewise(VectorOperators.LSHR, 6).and((byte) 3).sub((byte) 1)
                    .convertShape(VectorOperators.B2F, F8, 0)).fma(FloatVector.fromArray(F8, x, xb + 24), s);
        }
        return s.reduceLanes(VectorOperators.ADD);
    }

    /** Q1_0: the scale, then 16 bytes of signs, value {@code j} in bit {@code j % 8} of byte {@code j / 8}. */
    private static float q10(MemorySegment m, long row, float[] x, int at, int k) {
        byte[] q = row(m, row, 18 * (k / 128));
        float sum = 0;
        for (int b = 0; b < k / 128; b++) {
            int o = 18 * b;
            sum += f16(q, o) * q10Block(q, o + 2, x, at + 128 * b);
        }
        return sum;
    }

    /** One Q1_0 block's 128 signs (bit 1: +1, 0: -1) times the reordered x, unscaled. */
    private static float q10Block(byte[] q, int o, float[] x, int xo) {
        FloatVector s = FloatVector.zero(F8);
        for (int c = 0; c < 16; c += 8) {
            ByteVector v = ByteVector.fromArray(B8, q, o + c);
            int xb = xo + 8 * c;
            for (int bit = 0; bit < 8; bit++) {
                ByteVector sign = v.lanewise(VectorOperators.LSHR, bit).and((byte) 1).lanewise(VectorOperators.LSHL, 1)
                        .sub((byte) 1);
                s = ((FloatVector) sign.convertShape(VectorOperators.B2F, F8, 0))
                        .fma(FloatVector.fromArray(F8, x, xb + 8 * bit), s);
            }
        }
        return s.reduceLanes(VectorOperators.ADD);
    }

    /** 3^n, for the trits of {@link #trits}. */
    private static final byte[] POW3 = {1, 3, 9, 27, (byte) 81};

    /**
     * TQ1_0 (blocks of 256: 48 bytes of five trits, 4 of four, the scale) and PrismML's PTQ1_0
     * (128: 24, 2, the scale). In runs of 32, 16 and 8 bytes, trit {@code n} of the run's bytes
     * are adjacent values; llama.cpp reads trit {@code n} of byte {@code b} as {@code q = b 3^n}
     * (mod 256) and then {@code (3 q) >> 8} less 1, which is -1, 0 or 1 for {@code q} up to 85,
     * up to 170 and above: two byte compares. The last bytes' 4 trits each go one at a time.
     */
    private static float trits(MemorySegment m, long row, float[] x, int at, int k, int block, int qs, int qh) {
        int bytes = qs + qh + 2;
        byte[] q = row(m, row, bytes * (k / block));
        float sum = 0;
        for (int b = 0; b < k / block; b++) {
            int o = bytes * b;
            int xo = at + block * b;
            float dot = 0;
            int j = 0;
            for (int c = 32; c >= 8; c /= 2) {
                for (; j + c <= qs; j += c) {
                    dot += tritRun(q, o + j, c, x, xo + 5 * j);
                }
            }
            for (int n = 0; n < 4; n++) {
                for (int h = 0; h < qh; h++) {
                    int t = ((q[o + qs + h] * POW3[n]) & 0xFF) * 3 >>> 8;
                    dot += (t - 1) * x[xo + 5 * qs + n * qh + h];
                }
            }
            sum += f16(q, o + qs + qh) * dot;
        }
        return sum;
    }

    /**
     * PTQ1_0 with 512-bit vectors, from inputs {@linkplain #reorderTrits reordered}: a block's 26
     * code bytes (24 of five trits, 2 of four) and the 6 after them are loaded as one 32-byte
     * vector, each of the five trits of all 32 found with one set of byte operations and widened
     * 16 at a time; the bytes past the codes meet zero inputs. Bytes are read up to 32 past the
     * row, so the row's copy is padded.
     */
    private static float ptq10(MemorySegment m, long row, float[] x, int at, int k) {
        int blocks = k / 128;
        byte[] q = row(m, row, 28 * blocks, 32);
        int xb = at / k * blocks * PTQ_SPAN;
        ByteVector minus = ByteVector.broadcast(B32, (byte) -1);
        FloatVector acc = FloatVector.zero(F16);
        for (int b = 0; b < blocks; b++) {
            int o = 28 * b;
            int xo = xb + PTQ_SPAN * b;
            ByteVector v = ByteVector.fromArray(B32, q, o);
            FloatVector s = FloatVector.zero(F16);
            for (int n = 0; n < 5; n++) {
                ByteVector t = v.mul(POW3[n]).lanewise(VectorOperators.XOR, (byte) 0x80);
                ByteVector level = minus.blend((byte) 0, t.compare(VectorOperators.GT, (byte) (85 - 128)))
                        .blend((byte) 1, t.compare(VectorOperators.GT, (byte) (170 - 128)));
                s = ((FloatVector) level.convertShape(VectorOperators.B2F, F16, 0))
                        .fma(FloatVector.fromArray(F16, x, xo + 32 * n), s);
                s = ((FloatVector) level.convertShape(VectorOperators.B2F, F16, 1))
                        .fma(FloatVector.fromArray(F16, x, xo + 32 * n + 16), s);
            }
            acc = s.fma(FloatVector.broadcast(F16, f16(q, o + 26)), acc);
        }
        return acc.reduceLanes(VectorOperators.ADD);
    }

    /**
     * {@link #trits} with 512-bit vectors and no reduction per run: the {@code qs} bytes of a
     * block in runs of 16 (then 8), each run's five trits per byte widened 16 (8) at a time and
     * multiplied by x, the block's partial sums scaled into the running sums. Written out in one
     * method, as {@link #q6kGroup} explains.
     */
    private static float tritsWide(MemorySegment m, long row, float[] x, int at, int k, int block, int qs, int qh) {
        int bytes = qs + qh + 2;
        byte[] q = row(m, row, bytes * (k / block));
        FloatVector acc = FloatVector.zero(F16);
        FloatVector acc8 = FloatVector.zero(F8);
        ByteVector minus16 = ByteVector.broadcast(B16, (byte) -1);
        ByteVector minus8 = ByteVector.broadcast(B8, (byte) -1);
        float tail = 0;
        for (int b = 0; b < k / block; b++) {
            int o = bytes * b;
            int xo = at + block * b;
            float d = f16(q, o + qs + qh);
            FloatVector s = FloatVector.zero(F16);
            int j = 0;
            // runs of 32, then 16, then 8, as in trits: byte i of a run of c gives values n c + i,
            // so a run of 32 is read as its two halves for each n
            int c = 32;
            for (; j + c <= qs; j += c) {
                for (int h = 0; h < c; h += 16) {
                    ByteVector v = ByteVector.fromArray(B16, q, o + j + h);
                    for (int n = 0; n < 5; n++) {
                        ByteVector t = v.mul(POW3[n]).lanewise(VectorOperators.XOR, (byte) 0x80);
                        ByteVector level = minus16.blend((byte) 0, t.compare(VectorOperators.GT, (byte) (85 - 128)))
                                .blend((byte) 1, t.compare(VectorOperators.GT, (byte) (170 - 128)));
                        s = ((FloatVector) level.convertShape(VectorOperators.B2F, F16, 0))
                                .fma(FloatVector.fromArray(F16, x, xo + 5 * j + n * c + h), s);
                    }
                }
            }
            FloatVector s8 = FloatVector.zero(F8);
            for (; j + 16 <= qs; j += 16) {
                ByteVector v = ByteVector.fromArray(B16, q, o + j);
                for (int n = 0; n < 5; n++) {
                    ByteVector t = v.mul(POW3[n]).lanewise(VectorOperators.XOR, (byte) 0x80);
                    ByteVector level = minus16.blend((byte) 0, t.compare(VectorOperators.GT, (byte) (85 - 128)))
                            .blend((byte) 1, t.compare(VectorOperators.GT, (byte) (170 - 128)));
                    s = ((FloatVector) level.convertShape(VectorOperators.B2F, F16, 0))
                            .fma(FloatVector.fromArray(F16, x, xo + 5 * j + n * 16), s);
                }
            }
            for (; j + 8 <= qs; j += 8) {
                ByteVector v = ByteVector.fromArray(B8, q, o + j);
                for (int n = 0; n < 5; n++) {
                    ByteVector t = v.mul(POW3[n]).lanewise(VectorOperators.XOR, (byte) 0x80);
                    ByteVector level = minus8.blend((byte) 0, t.compare(VectorOperators.GT, (byte) (85 - 128)))
                            .blend((byte) 1, t.compare(VectorOperators.GT, (byte) (170 - 128)));
                    s8 = ((FloatVector) level.convertShape(VectorOperators.B2F, F8, 0))
                            .fma(FloatVector.fromArray(F8, x, xo + 5 * j + n * 8), s8);
                }
            }
            float dot = 0;
            for (int n = 0; n < 4; n++) {
                for (int h = 0; h < qh; h++) {
                    int t = ((q[o + qs + h] * POW3[n]) & 0xFF) * 3 >>> 8;
                    dot += (t - 1) * x[xo + 5 * qs + n * qh + h];
                }
            }
            acc = s.fma(FloatVector.broadcast(F16, d), acc);
            acc8 = s8.fma(FloatVector.broadcast(F8, d), acc8);
            tail += d * dot;
        }
        return acc.reduceLanes(VectorOperators.ADD) + acc8.reduceLanes(VectorOperators.ADD) + tail;
    }

    /** The five trits of the {@code c} bytes at {@code o}, values {@code n c + i} of x from {@code xo}. */
    private static float tritRun(byte[] q, int o, int c, float[] x, int xo) {
        FloatVector s = FloatVector.zero(F8);
        ByteVector minus = ByteVector.broadcast(B8, (byte) -1);
        for (int i = 0; i < c; i += 8) {
            ByteVector v = ByteVector.fromArray(B8, q, o + i);
            for (int n = 0; n < 5; n++) {
                // unsigned compares as signed ones of the values with the top bit flipped
                ByteVector t = v.mul(POW3[n]).lanewise(VectorOperators.XOR, (byte) 0x80);
                ByteVector level = minus.blend((byte) 0, t.compare(VectorOperators.GT, (byte) (85 - 128)))
                        .blend((byte) 1, t.compare(VectorOperators.GT, (byte) (170 - 128)));
                s = ((FloatVector) level.convertShape(VectorOperators.B2F, F8, 0))
                        .fma(FloatVector.fromArray(F8, x, xo + n * c + i), s);
            }
        }
        return s.reduceLanes(VectorOperators.ADD);
    }

    /**
     * Eight bytes as eight floats. Converted between shapes of the same lane count: measured on
     * JDK 27 (x86, AVX2), taking a part of a wider vector ({@code convertShape(.., part)}) and
     * reinterpreting 8 bytes as ints both compile to slow fallback code (boxed vectors), and
     * whole kernels ran 4 to 7 times slower. Bytes are shifted as bytes
     * ({@code lanewise(LSHR, n)} on 8 or 16 lanes), which does compile to vector code.
     */
    private static FloatVector f8(ByteVector v) {
        return (FloatVector) v.convertShape(VectorOperators.B2F, F8, 0);
    }

    private static FloatVector xs(float[] x, int at) {
        return FloatVector.fromArray(F8, x, at);
    }

    /**
     * Sum over 32 inputs of table[low code] (first 16) and table[high code] (last 16) times x.
     * The two 16-byte lookups go through {@code scratch} (32 bytes) and come back 8 bytes at a
     * time: measured faster than widening halves of the 16-byte vectors, which falls back.
     */
    private static FloatVector lookup32(ByteVector table, ByteVector q, float[] x, int at, byte[] scratch) {
        q.and((byte) 0xF).selectFrom(table).intoArray(scratch, 0);
        q.lanewise(VectorOperators.LSHR, 4).and((byte) 0xF).selectFrom(table).intoArray(scratch, 16);
        FloatVector s = f8(ByteVector.fromArray(B8, scratch, 0)).mul(xs(x, at));
        s = f8(ByteVector.fromArray(B8, scratch, 8)).fma(xs(x, at + 8), s);
        s = f8(ByteVector.fromArray(B8, scratch, 16)).fma(xs(x, at + 16), s);
        return f8(ByteVector.fromArray(B8, scratch, 24)).fma(xs(x, at + 24), s);
    }

    /** Byte {@code i} (0 to 11) of the 12 bytes held as {@code lo} (0 to 7) and {@code hi}, unsigned. */
    private static int sb(long lo, int hi, int i) {
        return i < 8 ? (int) (lo >>> (8 * i)) & 0xFF : (hi >>> (8 * (i - 8))) & 0xFF;
    }

    /**
     * The row's {@code bytes} bytes from {@code row} in {@code m}, copied to this thread's
     * array. The kernels read from the copy: read from the segment, their loads compiled to
     * slow out-of-line accesses on JDK 27 whenever another module's segment accesses shared
     * the profile (measured: a gpt-oss prompt 100 times slower once the HIP backend was on the
     * module path, with MXFP4 in bounds checks and scoped loads), and Q8_0 ran at 0.1 GMAC/s.
     */
    private static byte[] row(MemorySegment m, long row, int bytes) {
        return row(m, row, bytes, 0);
    }

    /** As {@link #row(MemorySegment, long, int)}, in an array at least {@code padding} bytes longer. */
    private static byte[] row(MemorySegment m, long row, int bytes, int padding) {
        byte[] q = ROW.get();
        if (q.length < bytes + padding) {
            q = new byte[bytes + padding];
            ROW.set(q);
        }
        MemorySegment.copy(m, ValueLayout.JAVA_BYTE, row, q, 0, bytes);
        return q;
    }

    /** The float16 at {@code o} in {@code q}, little-endian. */
    private static float f16(byte[] q, int o) {
        return Float.float16ToFloat((short) ((q[o] & 0xFF) | q[o + 1] << 8));
    }

    private static float mxfp4(MemorySegment m, long row, float[] x, int at, int k) {
        byte[] q = row(m, row, 17 * (k / 32));
        ByteVector table = ByteVector.fromArray(B16, MXFP4, 0);
        byte[] scratch = SCRATCH.get();
        FloatVector acc = FloatVector.zero(F8);
        for (int b = 0; b < k / 32; b++) {
            int o = 17 * b;
            float d = E8M0[q[o] & 0xFF];
            FloatVector s = lookup32(table, ByteVector.fromArray(B16, q, o + 1), x, at + 32 * b, scratch);
            acc = s.fma(FloatVector.broadcast(F8, d), acc);
        }
        return acc.reduceLanes(VectorOperators.ADD);
    }

    /** 512-bit AVX-512 MXFP4 dot product: direct B16 -> F16 widening with zero scratch round-trip. */
    private static float mxfp4wide(MemorySegment m, long row, float[] x, int at, int k) {
        byte[] q = row(m, row, 17 * (k / 32));
        ByteVector table = ByteVector.fromArray(B16, MXFP4, 0);
        return mxfp4WideRow1(q, 0, x, at, k, table);
    }

    /** Whether {@link #mxfp4Chunk} handles MXFP4 chunks directly on this CPU (512-bit AVX-512). */
    static boolean hasMxfp4Chunk() {
        return LANES >= 16;
    }

    /**
     * Multiplies {@code x[m, k]} by MXFP4 rows {@code [j0, j1)} using one bulk segment copy per
     * chunk, paired-row / multi-row fused AVX-512 kernels for {@code m <= 4}, and AVX-512 SIMD
     * row decoding + tiled GEMM for {@code m >= 5}, writing to {@code z[i * zStride + zCol + r]}.
     */
    static void mxfp4Chunk(MemorySegment data, long rowBytes, float[] x, float[] z, int zStride, int zCol,
            int m, int k, int j0, int j1, float[] decodeBuf) {
        int count = j1 - j0;
        int rb = Math.toIntExact(rowBytes);
        byte[] q = row(data, j0 * rowBytes, count * rb);
        ByteVector table = ByteVector.fromArray(B16, MXFP4, 0);
        if (m == 1) {
            int r = 0;
            for (; r + 2 <= count; r += 2) {
                mxfp4WidePair1(q, r * rb, (r + 1) * rb, x, k, table, z, zCol + r);
            }
            for (; r < count; r++) {
                z[zCol + r] = mxfp4WideRow1(q, r * rb, x, 0, k, table);
            }
            return;
        }
        if (m == 2) {
            for (int r = 0; r < count; r++) {
                mxfp4WideRow2(q, r * rb, x, k, table, z, zStride, zCol + r);
            }
            return;
        }
        if (m == 3) {
            for (int r = 0; r < count; r++) {
                mxfp4WideRow3(q, r * rb, x, k, table, z, zStride, zCol + r);
            }
            return;
        }
        if (m == 4) {
            for (int r = 0; r < count; r++) {
                mxfp4WideRow4(q, r * rb, x, k, table, z, zStride, zCol + r);
            }
            return;
        }
        // m >= 5: SIMD-decode the whole chunk into decodeBuf and run register-tiled GEMM
        int blocks = k / 32;
        for (int r = 0; r < count; r++) {
            int srcBase = r * rb;
            int dstBase = r * k;
            for (int b = 0; b < blocks; b++) {
                int o = srcBase + 17 * b;
                FloatVector dv = FloatVector.broadcast(F16, E8M0[q[o] & 0xFF]);
                ByteVector qv = ByteVector.fromArray(B16, q, o + 1);
                FloatVector w0 = (FloatVector) qv.and((byte) 0xF).selectFrom(table)
                        .convertShape(VectorOperators.B2F, F16, 0);
                FloatVector w1 = (FloatVector) qv.lanewise(VectorOperators.LSHR, 4).and((byte) 0xF).selectFrom(table)
                        .convertShape(VectorOperators.B2F, F16, 0);
                w0.mul(dv).intoArray(decodeBuf, dstBase + 32 * b);
                w1.mul(dv).intoArray(decodeBuf, dstBase + 32 * b + 16);
            }
        }
        tiles(x, m, k, decodeBuf, count, z, zStride, zCol);
    }

    /** Single-row AVX-512 MXFP4 dot product, 2x block-unrolled. */
    private static float mxfp4WideRow1(byte[] q, int base, float[] x, int at, int k, ByteVector table) {
        FloatVector acc0 = FloatVector.zero(F16);
        FloatVector acc1 = FloatVector.zero(F16);
        int blocks = k / 32;
        int b = 0;
        for (; b + 2 <= blocks; b += 2) {
            int o0 = base + 17 * b;
            int o1 = o0 + 17;
            int xo = at + 32 * b;
            ByteVector qv0 = ByteVector.fromArray(B16, q, o0 + 1);
            FloatVector w00 = (FloatVector) qv0.and((byte) 0xF).selectFrom(table)
                    .convertShape(VectorOperators.B2F, F16, 0);
            FloatVector w01 = (FloatVector) qv0.lanewise(VectorOperators.LSHR, 4).and((byte) 0xF).selectFrom(table)
                    .convertShape(VectorOperators.B2F, F16, 0);
            FloatVector s0 = w00.mul(FloatVector.fromArray(F16, x, xo));
            s0 = w01.fma(FloatVector.fromArray(F16, x, xo + 16), s0);
            acc0 = s0.fma(FloatVector.broadcast(F16, E8M0[q[o0] & 0xFF]), acc0);

            ByteVector qv1 = ByteVector.fromArray(B16, q, o1 + 1);
            FloatVector w10 = (FloatVector) qv1.and((byte) 0xF).selectFrom(table)
                    .convertShape(VectorOperators.B2F, F16, 0);
            FloatVector w11 = (FloatVector) qv1.lanewise(VectorOperators.LSHR, 4).and((byte) 0xF).selectFrom(table)
                    .convertShape(VectorOperators.B2F, F16, 0);
            FloatVector s1 = w10.mul(FloatVector.fromArray(F16, x, xo + 32));
            s1 = w11.fma(FloatVector.fromArray(F16, x, xo + 48), s1);
            acc1 = s1.fma(FloatVector.broadcast(F16, E8M0[q[o1] & 0xFF]), acc1);
        }
        for (; b < blocks; b++) {
            int o = base + 17 * b;
            int xo = at + 32 * b;
            ByteVector qv = ByteVector.fromArray(B16, q, o + 1);
            FloatVector w0 = (FloatVector) qv.and((byte) 0xF).selectFrom(table)
                    .convertShape(VectorOperators.B2F, F16, 0);
            FloatVector w1 = (FloatVector) qv.lanewise(VectorOperators.LSHR, 4).and((byte) 0xF).selectFrom(table)
                    .convertShape(VectorOperators.B2F, F16, 0);
            FloatVector s = w0.mul(FloatVector.fromArray(F16, x, xo));
            s = w1.fma(FloatVector.fromArray(F16, x, xo + 16), s);
            acc0 = s.fma(FloatVector.broadcast(F16, E8M0[q[o] & 0xFF]), acc0);
        }
        return acc0.add(acc1).reduceLanes(VectorOperators.ADD);
    }

    /** Two output rows at once for m=1: shares x loads and interleaves two independent FMA chains. */
    private static void mxfp4WidePair1(byte[] q, int base0, int base1, float[] x, int k, ByteVector table, float[] z,
            int j) {
        FloatVector acc0 = FloatVector.zero(F16);
        FloatVector acc1 = FloatVector.zero(F16);
        int blocks = k / 32;
        for (int b = 0; b < blocks; b++) {
            int xo = 32 * b;
            FloatVector x0 = FloatVector.fromArray(F16, x, xo);
            FloatVector x1 = FloatVector.fromArray(F16, x, xo + 16);

            int o0 = base0 + 17 * b;
            ByteVector qv0 = ByteVector.fromArray(B16, q, o0 + 1);
            FloatVector w00 = (FloatVector) qv0.and((byte) 0xF).selectFrom(table)
                    .convertShape(VectorOperators.B2F, F16, 0);
            FloatVector w01 = (FloatVector) qv0.lanewise(VectorOperators.LSHR, 4).and((byte) 0xF).selectFrom(table)
                    .convertShape(VectorOperators.B2F, F16, 0);
            FloatVector s0 = w01.fma(x1, w00.mul(x0));
            acc0 = s0.fma(FloatVector.broadcast(F16, E8M0[q[o0] & 0xFF]), acc0);

            int o1 = base1 + 17 * b;
            ByteVector qv1 = ByteVector.fromArray(B16, q, o1 + 1);
            FloatVector w10 = (FloatVector) qv1.and((byte) 0xF).selectFrom(table)
                    .convertShape(VectorOperators.B2F, F16, 0);
            FloatVector w11 = (FloatVector) qv1.lanewise(VectorOperators.LSHR, 4).and((byte) 0xF).selectFrom(table)
                    .convertShape(VectorOperators.B2F, F16, 0);
            FloatVector s1 = w11.fma(x1, w10.mul(x0));
            acc1 = s1.fma(FloatVector.broadcast(F16, E8M0[q[o1] & 0xFF]), acc1);
        }
        z[j] = acc0.reduceLanes(VectorOperators.ADD);
        z[j + 1] = acc1.reduceLanes(VectorOperators.ADD);
    }

    /** Multi-row AVX-512 MXFP4 dot product for m=2: decodes each weight block once. */
    private static void mxfp4WideRow2(byte[] q, int base, float[] x, int k, ByteVector table, float[] z, int n, int j) {
        FloatVector a0 = FloatVector.zero(F16);
        FloatVector a1 = FloatVector.zero(F16);
        int blocks = k / 32;
        for (int b = 0; b < blocks; b++) {
            int o = base + 17 * b;
            int xo = 32 * b;
            FloatVector dv = FloatVector.broadcast(F16, E8M0[q[o] & 0xFF]);
            ByteVector qv = ByteVector.fromArray(B16, q, o + 1);
            FloatVector w0 = (FloatVector) qv.and((byte) 0xF).selectFrom(table)
                    .convertShape(VectorOperators.B2F, F16, 0);
            FloatVector w1 = (FloatVector) qv.lanewise(VectorOperators.LSHR, 4).and((byte) 0xF).selectFrom(table)
                    .convertShape(VectorOperators.B2F, F16, 0);
            a0 = w1.fma(FloatVector.fromArray(F16, x, xo + 16), w0.mul(FloatVector.fromArray(F16, x, xo))).fma(dv, a0);
            a1 = w1.fma(FloatVector.fromArray(F16, x, k + xo + 16), w0.mul(FloatVector.fromArray(F16, x, k + xo)))
                    .fma(dv, a1);
        }
        z[j] = a0.reduceLanes(VectorOperators.ADD);
        z[n + j] = a1.reduceLanes(VectorOperators.ADD);
    }

    /** Multi-row AVX-512 MXFP4 dot product for m=3: decodes each weight block once. */
    private static void mxfp4WideRow3(byte[] q, int base, float[] x, int k, ByteVector table, float[] z, int n, int j) {
        FloatVector a0 = FloatVector.zero(F16);
        FloatVector a1 = FloatVector.zero(F16);
        FloatVector a2 = FloatVector.zero(F16);
        int k2 = 2 * k;
        int blocks = k / 32;
        for (int b = 0; b < blocks; b++) {
            int o = base + 17 * b;
            int xo = 32 * b;
            FloatVector dv = FloatVector.broadcast(F16, E8M0[q[o] & 0xFF]);
            ByteVector qv = ByteVector.fromArray(B16, q, o + 1);
            FloatVector w0 = (FloatVector) qv.and((byte) 0xF).selectFrom(table)
                    .convertShape(VectorOperators.B2F, F16, 0);
            FloatVector w1 = (FloatVector) qv.lanewise(VectorOperators.LSHR, 4).and((byte) 0xF).selectFrom(table)
                    .convertShape(VectorOperators.B2F, F16, 0);
            a0 = w1.fma(FloatVector.fromArray(F16, x, xo + 16), w0.mul(FloatVector.fromArray(F16, x, xo))).fma(dv, a0);
            a1 = w1.fma(FloatVector.fromArray(F16, x, k + xo + 16), w0.mul(FloatVector.fromArray(F16, x, k + xo)))
                    .fma(dv, a1);
            a2 = w1.fma(FloatVector.fromArray(F16, x, k2 + xo + 16), w0.mul(FloatVector.fromArray(F16, x, k2 + xo)))
                    .fma(dv, a2);
        }
        z[j] = a0.reduceLanes(VectorOperators.ADD);
        z[n + j] = a1.reduceLanes(VectorOperators.ADD);
        z[2 * n + j] = a2.reduceLanes(VectorOperators.ADD);
    }

    /** Multi-row AVX-512 MXFP4 dot product for m=4: decodes each weight block once. */
    private static void mxfp4WideRow4(byte[] q, int base, float[] x, int k, ByteVector table, float[] z, int n, int j) {
        FloatVector a0 = FloatVector.zero(F16);
        FloatVector a1 = FloatVector.zero(F16);
        FloatVector a2 = FloatVector.zero(F16);
        FloatVector a3 = FloatVector.zero(F16);
        int k2 = 2 * k;
        int k3 = 3 * k;
        int blocks = k / 32;
        for (int b = 0; b < blocks; b++) {
            int o = base + 17 * b;
            int xo = 32 * b;
            FloatVector dv = FloatVector.broadcast(F16, E8M0[q[o] & 0xFF]);
            ByteVector qv = ByteVector.fromArray(B16, q, o + 1);
            FloatVector w0 = (FloatVector) qv.and((byte) 0xF).selectFrom(table)
                    .convertShape(VectorOperators.B2F, F16, 0);
            FloatVector w1 = (FloatVector) qv.lanewise(VectorOperators.LSHR, 4).and((byte) 0xF).selectFrom(table)
                    .convertShape(VectorOperators.B2F, F16, 0);
            a0 = w1.fma(FloatVector.fromArray(F16, x, xo + 16), w0.mul(FloatVector.fromArray(F16, x, xo))).fma(dv, a0);
            a1 = w1.fma(FloatVector.fromArray(F16, x, k + xo + 16), w0.mul(FloatVector.fromArray(F16, x, k + xo)))
                    .fma(dv, a1);
            a2 = w1.fma(FloatVector.fromArray(F16, x, k2 + xo + 16), w0.mul(FloatVector.fromArray(F16, x, k2 + xo)))
                    .fma(dv, a2);
            a3 = w1.fma(FloatVector.fromArray(F16, x, k3 + xo + 16), w0.mul(FloatVector.fromArray(F16, x, k3 + xo)))
                    .fma(dv, a3);
        }
        z[j] = a0.reduceLanes(VectorOperators.ADD);
        z[n + j] = a1.reduceLanes(VectorOperators.ADD);
        z[2 * n + j] = a2.reduceLanes(VectorOperators.ADD);
        z[3 * n + j] = a3.reduceLanes(VectorOperators.ADD);
    }

    /**
     * Q8_0: 32 codes and a float16 scale per block. Each block's codes are widened and
     * multiplied by x in one vector of partial sums, scaled into the running sums without a
     * reduction per block; with 512-bit vectors 16 at a time (measured 1.9 times the speed of 8
     * at a time with a reduction per block).
     */
    private static float q80(MemorySegment m, long row, float[] x, int at, int k) {
        // the row copied to an array first, then read from there: read from the segment, the
        // 2-byte scale and the 8-byte loads of a 34-byte block stayed slow out-of-line accesses
        // on JDK 27 (0.1 GMAC/s; 1.2 with the block in its own method)
        return LANES >= 16 ? q80wide(m, row, x, at, k) : q80narrow(m, row, x, at, k);
    }

    private static float q80wide(MemorySegment m, long row, float[] x, int at, int k) {
        byte[] q = row(m, row, 34 * (k / 32));
        FloatVector acc = FloatVector.zero(F16);
        for (int b = 0; b < k / 32; b++) {
            int o = 34 * b;
            int xo = at + 32 * b;
            FloatVector s = ((FloatVector) ByteVector.fromArray(B16, q, o + 2).convertShape(VectorOperators.B2F, F16, 0))
                    .mul(FloatVector.fromArray(F16, x, xo));
            s = ((FloatVector) ByteVector.fromArray(B16, q, o + 18).convertShape(VectorOperators.B2F, F16, 0))
                    .fma(FloatVector.fromArray(F16, x, xo + 16), s);
            acc = s.fma(FloatVector.broadcast(F16, f16(q, o)), acc);
        }
        return acc.reduceLanes(VectorOperators.ADD);
    }

    private static float q80narrow(MemorySegment m, long row, float[] x, int at, int k) {
        byte[] q = row(m, row, 34 * (k / 32));
        FloatVector acc = FloatVector.zero(F8);
        for (int b = 0; b < k / 32; b++) {
            int o = 34 * b;
            int xo = at + 32 * b;
            FloatVector s = ((FloatVector) ByteVector.fromArray(B8, q, o + 2).convertShape(VectorOperators.B2F, F8, 0))
                    .mul(FloatVector.fromArray(F8, x, xo));
            s = ((FloatVector) ByteVector.fromArray(B8, q, o + 10).convertShape(VectorOperators.B2F, F8, 0))
                    .fma(FloatVector.fromArray(F8, x, xo + 8), s);
            s = ((FloatVector) ByteVector.fromArray(B8, q, o + 18).convertShape(VectorOperators.B2F, F8, 0))
                    .fma(FloatVector.fromArray(F8, x, xo + 16), s);
            s = ((FloatVector) ByteVector.fromArray(B8, q, o + 26).convertShape(VectorOperators.B2F, F8, 0))
                    .fma(FloatVector.fromArray(F8, x, xo + 24), s);
            acc = s.fma(FloatVector.broadcast(F8, f16(q, o)), acc);
        }
        return acc.reduceLanes(VectorOperators.ADD);
    }

    private static float iq4xs(MemorySegment m, long row, float[] x, int at, int k) {
        byte[] q = row(m, row, 136 * (k / 256));
        ByteVector table = ByteVector.fromArray(B16, IQ4, 0);
        byte[] scratch = SCRATCH.get();
        FloatVector acc = FloatVector.zero(F8);
        for (int b = 0; b < k / 256; b++) {
            int o = 136 * b;
            float d = f16(q, o);
            int high = (q[o + 2] & 0xFF) | (q[o + 3] & 0xFF) << 8;
            for (int ib = 0; ib < 8; ib++) {
                int ls = (((q[o + 4 + ib / 2] & 0xFF) >>> (4 * (ib % 2))) & 0xF) | (((high >>> (2 * ib)) & 3) << 4);
                FloatVector s = lookup32(table, ByteVector.fromArray(B16, q, o + 8 + 16 * ib), x,
                        at + 256 * b + 32 * ib, scratch);
                acc = s.fma(FloatVector.broadcast(F8, d * (ls - 32)), acc);
            }
        }
        return acc.reduceLanes(VectorOperators.ADD);
    }

    /** 512-bit AVX-512 IQ4_XS dot product: direct B16 -> F16 widening without scratch round-trip. */
    private static float iq4xswide(MemorySegment m, long row, float[] x, int at, int k) {
        byte[] q = row(m, row, 136 * (k / 256));
        ByteVector table = ByteVector.fromArray(B16, IQ4, 0);
        FloatVector acc = FloatVector.zero(F16);
        for (int b = 0; b < k / 256; b++) {
            int o = 136 * b;
            float d = f16(q, o);
            int high = (q[o + 2] & 0xFF) | (q[o + 3] & 0xFF) << 8;
            for (int ib = 0; ib < 8; ib++) {
                int ls = (((q[o + 4 + ib / 2] & 0xFF) >>> (4 * (ib % 2))) & 0xF) | (((high >>> (2 * ib)) & 3) << 4);
                int xo = at + 256 * b + 32 * ib;
                ByteVector qv = ByteVector.fromArray(B16, q, o + 8 + 16 * ib);
                FloatVector s = ((FloatVector) qv.and((byte) 0xF).selectFrom(table)
                        .convertShape(VectorOperators.B2F, F16, 0)).mul(FloatVector.fromArray(F16, x, xo));
                s = ((FloatVector) qv.lanewise(VectorOperators.LSHR, 4).and((byte) 0xF).selectFrom(table)
                        .convertShape(VectorOperators.B2F, F16, 0)).fma(FloatVector.fromArray(F16, x, xo + 16), s);
                acc = s.fma(FloatVector.broadcast(F16, d * (ls - 32)), acc);
            }
        }
        return acc.reduceLanes(VectorOperators.ADD);
    }

    /**
     * IQ3_XXS: per block, a float16 scale, 64 grid indices (each four levels) and 8 words, one
     * per 32 values, holding four 7-bit sign indices and a 4-bit scale. Each 8 values are two
     * grid points packed in a long, their signs applied with a byte mask as {@code (g ^ s) + (s
     * & 1)} per byte (two's complement negation; no level is zero, so no byte carries into the
     * next); the 32 levels go through a scratch array and come back 8 at a time, widened to
     * floats (measured: building them in a 64-bit vector instead was 20 times slower). Written out in one method, as {@link #q6kGroup} explains.
     */
    private static float iq3xxs(MemorySegment m, long row, float[] x, int at, int k) {
        byte[] q = row(m, row, 98 * (k / 256));
        byte[] levels = SCRATCH.get();
        FloatVector acc = FloatVector.zero(F8);
        for (int b = 0; b < k / 256; b++) {
            int o = 98 * b;
            float d = f16(q, o) * 0.5f;
            for (int ib = 0; ib < 8; ib++) {
                int w = o + 66 + 4 * ib;
                int a = (q[w] & 0xFF) | (q[w + 1] & 0xFF) << 8 | (q[w + 2] & 0xFF) << 16 | (q[w + 3] & 0xFF) << 24;
                int qs = o + 2 + 8 * ib;
                for (int l = 0; l < 4; l++) {
                    long g = (IQ3XXS_GRID[q[qs + 2 * l] & 0xFF] & 0xFFFFFFFFL)
                            | (long) IQ3XXS_GRID[q[qs + 2 * l + 1] & 0xFF] << 32;
                    long sign = SIGN_MASKS[a >>> (7 * l) & 0x7F];
                    LONGS.set(levels, 8 * l, (g ^ sign) + (sign & 0x0101010101010101L));
                }
                int xo = at + 256 * b + 32 * ib;
                FloatVector s = ((FloatVector) ByteVector.fromArray(B8, levels, 0)
                        .convertShape(VectorOperators.B2F, F8, 0)).mul(FloatVector.fromArray(F8, x, xo));
                s = ((FloatVector) ByteVector.fromArray(B8, levels, 8).convertShape(VectorOperators.B2F, F8, 0))
                        .fma(FloatVector.fromArray(F8, x, xo + 8), s);
                s = ((FloatVector) ByteVector.fromArray(B8, levels, 16).convertShape(VectorOperators.B2F, F8, 0))
                        .fma(FloatVector.fromArray(F8, x, xo + 16), s);
                s = ((FloatVector) ByteVector.fromArray(B8, levels, 24).convertShape(VectorOperators.B2F, F8, 0))
                        .fma(FloatVector.fromArray(F8, x, xo + 24), s);
                acc = s.fma(FloatVector.broadcast(F8, d * (0.5f + (a >>> 28))), acc);
            }
        }
        return acc.reduceLanes(VectorOperators.ADD);
    }

    /** Direct zero-copy SIMD dot product of a stored F32 row from a MemorySegment. */
    private static float f32(MemorySegment m, long row, float[] x, int at, int k) {
        FloatVector a = FloatVector.zero(FLOATS);
        FloatVector b = FloatVector.zero(FLOATS);
        int p = 0;
        for (; p + 2 * LANES <= k; p += 2 * LANES) {
            a = FloatVector.fromArray(FLOATS, x, at + p)
                    .fma(FloatVector.fromMemorySegment(FLOATS, m, row + 4L * p, ByteOrder.LITTLE_ENDIAN), a);
            b = FloatVector.fromArray(FLOATS, x, at + p + LANES)
                    .fma(FloatVector.fromMemorySegment(FLOATS, m, row + 4L * (p + LANES), ByteOrder.LITTLE_ENDIAN), b);
        }
        float sum = a.add(b).reduceLanes(VectorOperators.ADD);
        for (; p < k; p++) {
            sum = Math.fma(x[at + p], m.get(java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED, row + 4L * p), sum);
        }
        return sum;
    }

    /**
     * 512-bit AVX-512 IQ3_XXS: decodes all 256 levels of a block into scratch first so 16-byte
     * B16 loads never stall behind 8-byte stores, then runs 16 F16 FMAs per block.
     */
    private static float iq3xxswide(MemorySegment m, long row, float[] x, int at, int k) {
        byte[] q = row(m, row, 98 * (k / 256));
        byte[] levels = SCRATCH.get();
        float[] sc = SCALES8.get();
        FloatVector acc0 = FloatVector.zero(F16);
        FloatVector acc1 = FloatVector.zero(F16);
        for (int b = 0; b < k / 256; b++) {
            int o = 98 * b;
            float d = f16(q, o) * 0.5f;
            int qs = o + 2;
            int wa = o + 66;
            for (int ib = 0; ib < 8; ib++) {
                int a = (int) INTS.get(q, wa + 4 * ib);
                sc[ib] = d * (0.5f + (a >>> 28));
                int q0 = qs + 8 * ib;
                int dst = 32 * ib;
                long g0 = (IQ3XXS_GRID[q[q0] & 0xFF] & 0xFFFFFFFFL) | (long) IQ3XXS_GRID[q[q0 + 1] & 0xFF] << 32;
                int s0 = a & 0x7F;
                LONGS.set(levels, dst, (g0 ^ SIGN_MASKS[s0]) + SIGN_ADD[s0]);
                long g1 = (IQ3XXS_GRID[q[q0 + 2] & 0xFF] & 0xFFFFFFFFL) | (long) IQ3XXS_GRID[q[q0 + 3] & 0xFF] << 32;
                int s1 = (a >>> 7) & 0x7F;
                LONGS.set(levels, dst + 8, (g1 ^ SIGN_MASKS[s1]) + SIGN_ADD[s1]);
                long g2 = (IQ3XXS_GRID[q[q0 + 4] & 0xFF] & 0xFFFFFFFFL) | (long) IQ3XXS_GRID[q[q0 + 5] & 0xFF] << 32;
                int s2 = (a >>> 14) & 0x7F;
                LONGS.set(levels, dst + 16, (g2 ^ SIGN_MASKS[s2]) + SIGN_ADD[s2]);
                long g3 = (IQ3XXS_GRID[q[q0 + 6] & 0xFF] & 0xFFFFFFFFL) | (long) IQ3XXS_GRID[q[q0 + 7] & 0xFF] << 32;
                int s3 = (a >>> 21) & 0x7F;
                LONGS.set(levels, dst + 24, (g3 ^ SIGN_MASKS[s3]) + SIGN_ADD[s3]);
            }
            int xb = at + 256 * b;
            for (int ib = 0; ib < 8; ib++) {
                int lo = 32 * ib;
                int xo = xb + lo;
                FloatVector s = ((FloatVector) ByteVector.fromArray(B16, levels, lo)
                        .convertShape(VectorOperators.B2F, F16, 0)).mul(FloatVector.fromArray(F16, x, xo));
                s = ((FloatVector) ByteVector.fromArray(B16, levels, lo + 16)
                        .convertShape(VectorOperators.B2F, F16, 0)).fma(FloatVector.fromArray(F16, x, xo + 16), s);
                if ((ib & 1) == 0) {
                    acc0 = s.fma(FloatVector.broadcast(F16, sc[ib]), acc0);
                } else {
                    acc1 = s.fma(FloatVector.broadcast(F16, sc[ib]), acc1);
                }
            }
        }
        return acc0.add(acc1).reduceLanes(VectorOperators.ADD);
    }

    private static float q4k(MemorySegment m, long row, float[] x, int at, int k) {
        byte[] q8 = row(m, row, 144 * (k / 256));
        FloatVector acc = FloatVector.zero(F8);
        FloatVector macc = FloatVector.zero(F8);
        for (int b = 0; b < k / 256; b++) {
            int o = 144 * b;
            float d = f16(q8, o);
            float min = f16(q8, o + 2);
            long lo = 0;
            for (int i = 7; i >= 0; i--) {
                lo = lo << 8 | (q8[o + 4 + i] & 0xFF);
            }
            int hi = (q8[o + 12] & 0xFF) | (q8[o + 13] & 0xFF) << 8 | (q8[o + 14] & 0xFF) << 16 | (q8[o + 15] & 0xFF) << 24;
            // pairs of sub-blocks share 32 bytes: low codes for the first, high codes for the next
            for (int j = 0; j < 4; j++) {
                int s0 = q4kScale(lo, hi, 2 * j);
                int s1 = q4kScale(lo, hi, 2 * j + 1);
                int qo = o + 16 + 32 * j;
                int xo = at + 256 * b + 64 * j;
                FloatVector v0 = FloatVector.zero(F8);
                FloatVector v1 = FloatVector.zero(F8);
                FloatVector in0 = FloatVector.zero(F8);
                FloatVector in1 = FloatVector.zero(F8);
                for (int i = 0; i < 4; i++) {
                    ByteVector q = ByteVector.fromArray(B8, q8, qo + 8 * i);
                    FloatVector xl = xs(x, xo + 8 * i);
                    FloatVector xh = xs(x, xo + 32 + 8 * i);
                    v0 = f8(q.and((byte) 0xF)).fma(xl, v0);
                    v1 = f8(q.lanewise(VectorOperators.LSHR, 4).and((byte) 0xF)).fma(xh, v1);
                    in0 = in0.add(xl);
                    in1 = in1.add(xh);
                }
                acc = v0.fma(FloatVector.broadcast(F8, d * (s0 & 63)), acc);
                acc = v1.fma(FloatVector.broadcast(F8, d * (s1 & 63)), acc);
                macc = in0.fma(FloatVector.broadcast(F8, min * (s0 >>> 8)), macc);
                macc = in1.fma(FloatVector.broadcast(F8, min * (s1 >>> 8)), macc);
            }
        }
        return acc.sub(macc).reduceLanes(VectorOperators.ADD);
    }

    /**
     * Q5_K: Q4_K's layout with a fifth bit per value, bit {@code 2 j} (first sub-block of the
     * pair) or {@code 2 j + 1} (second) of {@code qh[l]}, the 32 bytes after the scales.
     */
    private static float q5k(MemorySegment m, long row, float[] x, int at, int k) {
        byte[] q8 = row(m, row, 176 * (k / 256));
        FloatVector acc = FloatVector.zero(F8);
        FloatVector macc = FloatVector.zero(F8);
        for (int b = 0; b < k / 256; b++) {
            int o = 176 * b;
            float d = f16(q8, o);
            float min = f16(q8, o + 2);
            long lo = 0;
            for (int i = 7; i >= 0; i--) {
                lo = lo << 8 | (q8[o + 4 + i] & 0xFF);
            }
            int hi = (q8[o + 12] & 0xFF) | (q8[o + 13] & 0xFF) << 8 | (q8[o + 14] & 0xFF) << 16 | (q8[o + 15] & 0xFF) << 24;
            for (int j = 0; j < 4; j++) {
                int s0 = q4kScale(lo, hi, 2 * j);
                int s1 = q4kScale(lo, hi, 2 * j + 1);
                int qo = o + 48 + 32 * j;
                int xo = at + 256 * b + 64 * j;
                FloatVector v0 = FloatVector.zero(F8);
                FloatVector v1 = FloatVector.zero(F8);
                FloatVector in0 = FloatVector.zero(F8);
                FloatVector in1 = FloatVector.zero(F8);
                for (int i = 0; i < 4; i++) {
                    ByteVector q = ByteVector.fromArray(B8, q8, qo + 8 * i);
                    ByteVector h = ByteVector.fromArray(B8, q8, o + 16 + 8 * i);
                    FloatVector xl = FloatVector.fromArray(F8, x, xo + 8 * i);
                    FloatVector xh = FloatVector.fromArray(F8, x, xo + 32 + 8 * i);
                    ByteVector c0 = q.and((byte) 0xF)
                            .or(h.lanewise(VectorOperators.LSHR, 2 * j).and((byte) 1).lanewise(VectorOperators.LSHL, 4));
                    ByteVector c1 = q.lanewise(VectorOperators.LSHR, 4)
                            .or(h.lanewise(VectorOperators.LSHR, 2 * j + 1).and((byte) 1).lanewise(VectorOperators.LSHL, 4));
                    v0 = ((FloatVector) c0.convertShape(VectorOperators.B2F, F8, 0)).fma(xl, v0);
                    v1 = ((FloatVector) c1.convertShape(VectorOperators.B2F, F8, 0)).fma(xh, v1);
                    in0 = in0.add(xl);
                    in1 = in1.add(xh);
                }
                acc = v0.fma(FloatVector.broadcast(F8, d * (s0 & 63)), acc);
                acc = v1.fma(FloatVector.broadcast(F8, d * (s1 & 63)), acc);
                macc = in0.fma(FloatVector.broadcast(F8, min * (s0 >>> 8)), macc);
                macc = in1.fma(FloatVector.broadcast(F8, min * (s1 >>> 8)), macc);
            }
        }
        return acc.sub(macc).reduceLanes(VectorOperators.ADD);
    }

    /**
     * Q3_K: per block, 32 bytes of high bits, 64 of 2-bit codes, 12 of 6-bit scales and a
     * float16 scale. In each half (128 values) and shift {@code 2 j}, codes {@code qs[l]} give
     * values {@code 32 j + l} (l 0 to 31), each 16 with its own scale; the value is {@code code
     * - 4}, plus 4 where bit {@code 4 half + j} of {@code hmask[l]} is set.
     */
    private static float q3k(MemorySegment m, long row, float[] x, int at, int k) {
        byte[] q8 = row(m, row, 110 * (k / 256));
        FloatVector acc = FloatVector.zero(F8);
        for (int b = 0; b < k / 256; b++) {
            int o = 110 * b;
            float d = f16(q8, o + 108);
            int sc = o + 96;
            for (int half = 0; half < 2; half++) {
                int qo = o + 32 + 32 * half;
                for (int j = 0; j < 4; j++) {
                    int xo = at + 256 * b + 128 * half + 32 * j;
                    int bit = 4 * half + j;
                    for (int g = 0; g < 2; g++) {
                        int is = 8 * half + 2 * j + g;
                        int scale = ((q8[sc + is % 8] & 0xFF) >>> (4 * (is / 8)) & 0xF)
                                | ((q8[sc + 8 + is % 4] & 0xFF) >>> (2 * (is / 4)) & 3) << 4;
                        FloatVector v = FloatVector.zero(F8);
                        for (int i = 0; i < 2; i++) {
                            int l = 16 * g + 8 * i;
                            ByteVector c = ByteVector.fromArray(B8, q8, qo + l).lanewise(VectorOperators.LSHR, 2 * j)
                                    .and((byte) 3).sub((byte) 4)
                                    .add(ByteVector.fromArray(B8, q8, o + l).lanewise(VectorOperators.LSHR, bit)
                                            .and((byte) 1).lanewise(VectorOperators.LSHL, 2));
                            v = ((FloatVector) c.convertShape(VectorOperators.B2F, F8, 0))
                                    .fma(FloatVector.fromArray(F8, x, xo + l), v);
                        }
                        acc = v.fma(FloatVector.broadcast(F8, d * (scale - 32)), acc);
                    }
                }
            }
        }
        return acc.reduceLanes(VectorOperators.ADD);
    }

    /** 512-bit AVX-512 Q3_K dot product: loads hmask once per block and qs once per half, 16 lanes per sub-block. */
    private static float q3kwide(MemorySegment m, long row, float[] x, int at, int k) {
        byte[] q8 = row(m, row, 110 * (k / 256));
        FloatVector acc = FloatVector.zero(F16);
        for (int b = 0; b < k / 256; b++) {
            int o = 110 * b;
            float d = f16(q8, o + 108);
            int sc = o + 96;
            ByteVector hm0 = ByteVector.fromArray(B16, q8, o);
            ByteVector hm1 = ByteVector.fromArray(B16, q8, o + 16);
            for (int half = 0; half < 2; half++) {
                int qo = o + 32 + 32 * half;
                ByteVector qv0 = ByteVector.fromArray(B16, q8, qo);
                ByteVector qv1 = ByteVector.fromArray(B16, q8, qo + 16);
                for (int j = 0; j < 4; j++) {
                    int xo = at + 256 * b + 128 * half + 32 * j;
                    int is0 = 8 * half + 2 * j;
                    int sc0 = ((q8[sc + (is0 & 7)] & 0xFF) >>> (4 * (is0 >>> 3)) & 0xF)
                            | ((q8[sc + 8 + (is0 & 3)] & 0xFF) >>> (2 * (is0 >>> 2)) & 3) << 4;
                    int is1 = is0 + 1;
                    int sc1 = ((q8[sc + (is1 & 7)] & 0xFF) >>> (4 * (is1 >>> 3)) & 0xF)
                            | ((q8[sc + 8 + (is1 & 3)] & 0xFF) >>> (2 * (is1 >>> 2)) & 3) << 4;
                    ByteVector c0 = qv0.and((byte) 3).sub((byte) 4)
                            .add(hm0.and((byte) 1).lanewise(VectorOperators.LSHL, 2));
                    ByteVector c1 = qv1.and((byte) 3).sub((byte) 4)
                            .add(hm1.and((byte) 1).lanewise(VectorOperators.LSHL, 2));
                    FloatVector v0 = ((FloatVector) c0.convertShape(VectorOperators.B2F, F16, 0))
                            .mul(FloatVector.fromArray(F16, x, xo));
                    FloatVector v1 = ((FloatVector) c1.convertShape(VectorOperators.B2F, F16, 0))
                            .mul(FloatVector.fromArray(F16, x, xo + 16));
                    acc = v0.fma(FloatVector.broadcast(F16, d * (sc0 - 32)), acc);
                    acc = v1.fma(FloatVector.broadcast(F16, d * (sc1 - 32)), acc);
                    qv0 = qv0.lanewise(VectorOperators.LSHR, 2);
                    qv1 = qv1.lanewise(VectorOperators.LSHR, 2);
                    hm0 = hm0.lanewise(VectorOperators.LSHR, 1);
                    hm1 = hm1.lanewise(VectorOperators.LSHR, 1);
                }
            }
        }
        return acc.reduceLanes(VectorOperators.ADD);
    }

    /** Q4_K sub-block {@code ib}'s 6-bit scale and minimum, from the block's 12 bytes of them: {@code s | m << 8}. */
    private static int q4kScale(long lo, int hi, int ib) {
        if (ib < 4) {
            return (sb(lo, hi, ib) & 63) | (sb(lo, hi, ib + 4) & 63) << 8;
        }
        return ((sb(lo, hi, ib + 4) & 0xF) | ((sb(lo, hi, ib - 4) >>> 6) << 4))
                | ((sb(lo, hi, ib + 4) >>> 4) | ((sb(lo, hi, ib) >>> 6) << 4)) << 8;
    }

    /**
     * Q6_K: per half (128 values) and 16 positions {@code l}, the values at {@code l + 32 g}
     * (g 0 to 3) come from the same bytes: low 4 bits from {@code ql[l]} (g 0, 2) and
     * {@code ql[l + 32]} (g 1, 3), the top 2 from bits {@code 2 g} of {@code qh[l]}. Each 8 of
     * those bytes is loaded once and gives 32 values, with constant byte shifts and masks. The
     * row is copied to a per-thread array first, as for {@link #q80}: measured 15% faster than
     * reading the block's scales and codes from the segment.
     */
    private static float q6k(MemorySegment m, long row, float[] x, int at, int k) {
        byte[] q = row(m, row, 210 * (k / 256));
        float sum = 0;
        for (int b = 0; b < k / 256; b++) {
            int o = 210 * b;
            float d = f16(q, o + 208);
            for (int i = 0; i < 4; i++) {
                int half = i >>> 1;
                int c = i & 1;
                int sc = o + 192 + 8 * half + c;
                sum += q6kGroup(q, o + 64 * half + 16 * c, o + 128 + 32 * half + 16 * c, x,
                        at + 256 * b + 128 * half + 16 * c, d * q[sc], d * q[sc + 2], d * q[sc + 4], d * q[sc + 6]);
            }
        }
        return sum;
    }

    /**
     * 64 of a Q6_K block's values (16 positions, 4 groups 32 apart) times x, the groups scaled
     * by {@code s0} to {@code s3}. Kept apart from {@link #q6k} and returning a float, with no
     * helper calls taking or returning vectors: measured on JDK 27, either made the JIT box the
     * vectors, and the kernel ran 2 times slower.
     */
    private static float q6kGroup(byte[] m, int ql, int qh, float[] x, int xo, float s0, float s1, float s2,
            float s3) {
        FloatVector v = FloatVector.zero(F8);
        for (int j = 0; j < 16; j += 8) {
            ByteVector a = ByteVector.fromArray(B8, m, ql + j);
            ByteVector bb = ByteVector.fromArray(B8, m, ql + 32 + j);
            ByteVector h = ByteVector.fromArray(B8, m, qh + j);
            // written out, not through helpers taking vectors: a small helper the JIT compiled on
            // its own was not inlined again here, and its vectors were boxed (measured, 2x slower)
            ByteVector q0 = a.and((byte) 0x0F).or(h.lanewise(VectorOperators.LSHL, 4).and((byte) 0x30)).sub((byte) 32);
            ByteVector q1 = bb.and((byte) 0x0F).or(h.lanewise(VectorOperators.LSHL, 2).and((byte) 0x30)).sub((byte) 32);
            ByteVector q2 = a.lanewise(VectorOperators.LSHR, 4).or(h.and((byte) 0x30)).sub((byte) 32);
            ByteVector q3 = bb.lanewise(VectorOperators.LSHR, 4)
                    .or(h.lanewise(VectorOperators.LSHR, 2).and((byte) 0x30)).sub((byte) 32);
            int xj = xo + j;
            v = ((FloatVector) q0.convertShape(VectorOperators.B2F, F8, 0)).mul(FloatVector.fromArray(F8, x, xj))
                    .fma(FloatVector.broadcast(F8, s0), v);
            v = ((FloatVector) q1.convertShape(VectorOperators.B2F, F8, 0)).mul(FloatVector.fromArray(F8, x, xj + 32))
                    .fma(FloatVector.broadcast(F8, s1), v);
            v = ((FloatVector) q2.convertShape(VectorOperators.B2F, F8, 0)).mul(FloatVector.fromArray(F8, x, xj + 64))
                    .fma(FloatVector.broadcast(F8, s2), v);
            v = ((FloatVector) q3.convertShape(VectorOperators.B2F, F8, 0)).mul(FloatVector.fromArray(F8, x, xj + 96))
                    .fma(FloatVector.broadcast(F8, s3), v);
        }
        return v.reduceLanes(VectorOperators.ADD);
    }

    /**
     * {@code z[i, j0 + r] = x[i] . w[r]} for every left row {@code i < m} and decoded row {@code r
     * < count}, both {@code k} long and row-major: in tiles of 4 by 4, each loaded vector of
     * {@code x} or {@code w} used four times, a quarter of the loads of one dot product at a
     * time.
     */
    static void tiles(float[] x, int m, int k, float[] w, int count, float[] z, int n, int j0) {
        int kv = k - k % LANES;
        int i = 0;
        for (; i + 4 <= m; i += 4) {
            int r = 0;
            for (; r + 4 <= count; r += 4) {
                tile(x, i, k, kv, w, r, z, n, j0);
            }
            for (; r < count; r++) {
                for (int ii = i; ii < i + 4; ii++) {
                    z[ii * n + j0 + r] = dot(x, ii * k, w, r * k, k);
                }
            }
        }
        for (; i + 2 <= m; i += 2) {
            int r = 0;
            for (; r + 4 <= count; r += 4) {
                tile2(x, i, k, kv, w, r, z, n, j0);
            }
            for (; r < count; r++) {
                z[i * n + j0 + r] = dot(x, i * k, w, r * k, k);
                z[(i + 1) * n + j0 + r] = dot(x, (i + 1) * k, w, r * k, k);
            }
        }
        for (; i < m; i++) {
            for (int r = 0; r < count; r++) {
                z[i * n + j0 + r] = dot(x, i * k, w, r * k, k);
            }
        }
    }

    /** One 2 by 4 tile of {@link #tiles}: left rows {@code [i, i + 2)}, decoded rows {@code [r, r + 4)}. */
    private static void tile2(float[] x, int i, int k, int kv, float[] w, int r, float[] z, int n, int j0) {
        int x0 = i * k;
        int x1 = x0 + k;
        int w0 = r * k;
        int w1 = w0 + k;
        int w2 = w1 + k;
        int w3 = w2 + k;
        FloatVector c00 = FloatVector.zero(FLOATS);
        FloatVector c01 = FloatVector.zero(FLOATS);
        FloatVector c02 = FloatVector.zero(FLOATS);
        FloatVector c03 = FloatVector.zero(FLOATS);
        FloatVector c10 = FloatVector.zero(FLOATS);
        FloatVector c11 = FloatVector.zero(FLOATS);
        FloatVector c12 = FloatVector.zero(FLOATS);
        FloatVector c13 = FloatVector.zero(FLOATS);
        for (int p = 0; p < kv; p += LANES) {
            FloatVector b0 = FloatVector.fromArray(FLOATS, w, w0 + p);
            FloatVector b1 = FloatVector.fromArray(FLOATS, w, w1 + p);
            FloatVector b2 = FloatVector.fromArray(FLOATS, w, w2 + p);
            FloatVector b3 = FloatVector.fromArray(FLOATS, w, w3 + p);
            FloatVector a = FloatVector.fromArray(FLOATS, x, x0 + p);
            c00 = a.fma(b0, c00);
            c01 = a.fma(b1, c01);
            c02 = a.fma(b2, c02);
            c03 = a.fma(b3, c03);
            a = FloatVector.fromArray(FLOATS, x, x1 + p);
            c10 = a.fma(b0, c10);
            c11 = a.fma(b1, c11);
            c12 = a.fma(b2, c12);
            c13 = a.fma(b3, c13);
        }
        int z0 = i * n + j0 + r;
        z[z0] = c00.reduceLanes(VectorOperators.ADD) + rest(x, x0, w, w0, kv, k);
        z[z0 + 1] = c01.reduceLanes(VectorOperators.ADD) + rest(x, x0, w, w1, kv, k);
        z[z0 + 2] = c02.reduceLanes(VectorOperators.ADD) + rest(x, x0, w, w2, kv, k);
        z[z0 + 3] = c03.reduceLanes(VectorOperators.ADD) + rest(x, x0, w, w3, kv, k);
        z0 += n;
        z[z0] = c10.reduceLanes(VectorOperators.ADD) + rest(x, x1, w, w0, kv, k);
        z[z0 + 1] = c11.reduceLanes(VectorOperators.ADD) + rest(x, x1, w, w1, kv, k);
        z[z0 + 2] = c12.reduceLanes(VectorOperators.ADD) + rest(x, x1, w, w2, kv, k);
        z[z0 + 3] = c13.reduceLanes(VectorOperators.ADD) + rest(x, x1, w, w3, kv, k);
    }

    /** One 4 by 4 tile of {@link #tiles}: left rows {@code [i, i + 4)}, decoded rows {@code [r, r + 4)}. */
    private static void tile(float[] x, int i, int k, int kv, float[] w, int r, float[] z, int n, int j0) {
        int x0 = i * k;
        int x1 = x0 + k;
        int x2 = x1 + k;
        int x3 = x2 + k;
        int w0 = r * k;
        int w1 = w0 + k;
        int w2 = w1 + k;
        int w3 = w2 + k;
        FloatVector c00 = FloatVector.zero(FLOATS);
        FloatVector c01 = FloatVector.zero(FLOATS);
        FloatVector c02 = FloatVector.zero(FLOATS);
        FloatVector c03 = FloatVector.zero(FLOATS);
        FloatVector c10 = FloatVector.zero(FLOATS);
        FloatVector c11 = FloatVector.zero(FLOATS);
        FloatVector c12 = FloatVector.zero(FLOATS);
        FloatVector c13 = FloatVector.zero(FLOATS);
        FloatVector c20 = FloatVector.zero(FLOATS);
        FloatVector c21 = FloatVector.zero(FLOATS);
        FloatVector c22 = FloatVector.zero(FLOATS);
        FloatVector c23 = FloatVector.zero(FLOATS);
        FloatVector c30 = FloatVector.zero(FLOATS);
        FloatVector c31 = FloatVector.zero(FLOATS);
        FloatVector c32 = FloatVector.zero(FLOATS);
        FloatVector c33 = FloatVector.zero(FLOATS);
        for (int p = 0; p < kv; p += LANES) {
            FloatVector b0 = FloatVector.fromArray(FLOATS, w, w0 + p);
            FloatVector b1 = FloatVector.fromArray(FLOATS, w, w1 + p);
            FloatVector b2 = FloatVector.fromArray(FLOATS, w, w2 + p);
            FloatVector b3 = FloatVector.fromArray(FLOATS, w, w3 + p);
            FloatVector a = FloatVector.fromArray(FLOATS, x, x0 + p);
            c00 = a.fma(b0, c00);
            c01 = a.fma(b1, c01);
            c02 = a.fma(b2, c02);
            c03 = a.fma(b3, c03);
            a = FloatVector.fromArray(FLOATS, x, x1 + p);
            c10 = a.fma(b0, c10);
            c11 = a.fma(b1, c11);
            c12 = a.fma(b2, c12);
            c13 = a.fma(b3, c13);
            a = FloatVector.fromArray(FLOATS, x, x2 + p);
            c20 = a.fma(b0, c20);
            c21 = a.fma(b1, c21);
            c22 = a.fma(b2, c22);
            c23 = a.fma(b3, c23);
            a = FloatVector.fromArray(FLOATS, x, x3 + p);
            c30 = a.fma(b0, c30);
            c31 = a.fma(b1, c31);
            c32 = a.fma(b2, c32);
            c33 = a.fma(b3, c33);
        }
        int z0 = i * n + j0 + r;
        z[z0] = c00.reduceLanes(VectorOperators.ADD) + rest(x, x0, w, w0, kv, k);
        z[z0 + 1] = c01.reduceLanes(VectorOperators.ADD) + rest(x, x0, w, w1, kv, k);
        z[z0 + 2] = c02.reduceLanes(VectorOperators.ADD) + rest(x, x0, w, w2, kv, k);
        z[z0 + 3] = c03.reduceLanes(VectorOperators.ADD) + rest(x, x0, w, w3, kv, k);
        z0 += n;
        z[z0] = c10.reduceLanes(VectorOperators.ADD) + rest(x, x1, w, w0, kv, k);
        z[z0 + 1] = c11.reduceLanes(VectorOperators.ADD) + rest(x, x1, w, w1, kv, k);
        z[z0 + 2] = c12.reduceLanes(VectorOperators.ADD) + rest(x, x1, w, w2, kv, k);
        z[z0 + 3] = c13.reduceLanes(VectorOperators.ADD) + rest(x, x1, w, w3, kv, k);
        z0 += n;
        z[z0] = c20.reduceLanes(VectorOperators.ADD) + rest(x, x2, w, w0, kv, k);
        z[z0 + 1] = c21.reduceLanes(VectorOperators.ADD) + rest(x, x2, w, w1, kv, k);
        z[z0 + 2] = c22.reduceLanes(VectorOperators.ADD) + rest(x, x2, w, w2, kv, k);
        z[z0 + 3] = c23.reduceLanes(VectorOperators.ADD) + rest(x, x2, w, w3, kv, k);
        z0 += n;
        z[z0] = c30.reduceLanes(VectorOperators.ADD) + rest(x, x3, w, w0, kv, k);
        z[z0 + 1] = c31.reduceLanes(VectorOperators.ADD) + rest(x, x3, w, w1, kv, k);
        z[z0 + 2] = c32.reduceLanes(VectorOperators.ADD) + rest(x, x3, w, w2, kv, k);
        z[z0 + 3] = c33.reduceLanes(VectorOperators.ADD) + rest(x, x3, w, w3, kv, k);
    }

    /** The products of {@code x} and {@code w} past the last whole vector, {@code [kv, k)}. */
    private static float rest(float[] x, int xo, float[] w, int wo, int kv, int k) {
        float s = 0;
        for (int p = kv; p < k; p++) {
            s = Math.fma(x[xo + p], w[wo + p], s);
        }
        return s;
    }

    /** The dot product of {@code x[xo, xo + k)} and {@code y[yo, yo + k)}, two vectors of running sums at a time. */
    private static float dot(float[] x, int xo, float[] y, int yo, int k) {
        FloatVector a = FloatVector.zero(FLOATS);
        FloatVector b = FloatVector.zero(FLOATS);
        int p = 0;
        for (; p + 2 * LANES <= k; p += 2 * LANES) {
            a = FloatVector.fromArray(FLOATS, x, xo + p).fma(FloatVector.fromArray(FLOATS, y, yo + p), a);
            b = FloatVector.fromArray(FLOATS, x, xo + p + LANES).fma(FloatVector.fromArray(FLOATS, y, yo + p + LANES), b);
        }
        float s = a.add(b).reduceLanes(VectorOperators.ADD);
        for (; p < k; p++) {
            s = Math.fma(x[xo + p], y[yo + p], s);
        }
        return s;
    }

    /** As {@link BlockKernels#dot}, two vectors of running sums at a time. */
    static float dot(float[] x, int at, float[] y, int k) {
        FloatVector a = FloatVector.zero(FLOATS);
        FloatVector b = FloatVector.zero(FLOATS);
        int p = 0;
        for (; p + 2 * LANES <= k; p += 2 * LANES) {
            a = FloatVector.fromArray(FLOATS, x, at + p).fma(FloatVector.fromArray(FLOATS, y, p), a);
            b = FloatVector.fromArray(FLOATS, x, at + p + LANES).fma(FloatVector.fromArray(FLOATS, y, p + LANES), b);
        }
        float s = a.add(b).reduceLanes(VectorOperators.ADD);
        for (; p < k; p++) {
            s = Math.fma(x[at + p], y[p], s);
        }
        return s;
    }
}
