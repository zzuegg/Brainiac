package io.github.zzuegg.brainiac.backend.cpu;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * SIMD kernels for {@link BlockKernels}. Only loaded when the {@code jdk.incubator.vector}
 * module is present.
 *
 * <p>The formats of most large models (MXFP4, Q8_0, Q4_K, Q6_K, IQ4_XS) are multiplied straight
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
    private static final VectorSpecies<Byte> B8 = ByteVector.SPECIES_64;
    private static final VectorSpecies<Byte> B16 = ByteVector.SPECIES_128;

    /** MXFP4's E2M1 values, doubled to whole numbers (the scale is halved to match). */
    private static final byte[] MXFP4 = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    /** IQ4_NL's and IQ4_XS's levels (llama.cpp's kvalues_iq4nl). */
    private static final byte[] IQ4 = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

    /** Each thread's copy of the row being multiplied (see {@link #row}). */
    private static final ThreadLocal<byte[]> ROW = ThreadLocal.withInitial(() -> new byte[0]);

    private VectorBlockKernels() {
    }

    /** @return whether the fused kernels can run: 8 float lanes or more */
    static boolean fused() {
        return LANES >= 8;
    }

    /** @return whether {@link #dot(String, MemorySegment, long, float[], int, int)} reads this format directly */
    static boolean reads(String format) {
        return fused() && switch (format) {
            case "MXFP4", "Q8_0", "Q4_K", "Q6_K", "IQ4_XS", "TQ1_0", "TQ2_0", "Q1_0", "Q2_0", "PQ2_0", "PTQ1_0" -> true;
            default -> false;
        };
    }

    /**
     * The dot product of the stored row at {@code row} in {@code m}, of {@code k} values in
     * {@code format}, with {@code x[at, at + k)}.
     */
    static float dot(String format, MemorySegment m, long row, float[] x, int at, int k) {
        return switch (format) {
            case "MXFP4" -> mxfp4(m, row, x, at, k);
            case "Q8_0" -> q80(m, row, x, at, k);
            case "Q4_K" -> q4k(m, row, x, at, k);
            case "Q6_K" -> q6k(m, row, x, at, k);
            case "IQ4_XS" -> iq4xs(m, row, x, at, k);
            case "TQ2_0" -> tq20(m, row, x, at, k);
            case "TQ1_0" -> trits(m, row, x, at, k, 256, 48, 4);
            case "PTQ1_0" -> trits(m, row, x, at, k, 128, 24, 2);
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
            default -> false;
        };
    }

    /**
     * Rows {@code [0, m)} of {@code x} {@code [m, k]}, reordered for a {@linkplain #reordered
     * reordered} format: in every 32 inputs (Q2_0, PQ2_0) position {@code 8 l + i} takes input
     * {@code 4 i + l}; in every 64 (Q1_0) position {@code 8 b + i} takes input {@code 8 i + b}.
     */
    static float[] reorder(String format, float[] x, int m, int k) {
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
        byte[] q = ROW.get();
        if (q.length < bytes) {
            q = new byte[bytes];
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
        byte[] scratch = new byte[32];
        FloatVector acc = FloatVector.zero(F8);
        for (int b = 0; b < k / 32; b++) {
            int o = 17 * b;
            float d = Math.scalb(1f, (q[o] & 0xFF) - 128);
            FloatVector s = lookup32(table, ByteVector.fromArray(B16, q, o + 1), x, at + 32 * b, scratch);
            acc = s.fma(FloatVector.broadcast(F8, d), acc);
        }
        return acc.reduceLanes(VectorOperators.ADD);
    }

    private static float q80(MemorySegment m, long row, float[] x, int at, int k) {
        // the row copied to an array first, then read from there: read from the segment, the
        // 2-byte scale and the 8-byte loads of a 34-byte block stayed slow out-of-line accesses
        // on JDK 27 (0.1 GMAC/s; 1.2 with the block in its own method)
        byte[] q = row(m, row, 34 * (k / 32));
        float sum = 0;
        for (int b = 0; b < k / 32; b++) {
            int o = 34 * b;
            sum += f16(q, o) * q80Block(q, o + 2, x, at + 32 * b);
        }
        return sum;
    }

    /** One Q8_0 block's 32 codes, at {@code o} in {@code q}, times x, unscaled. */
    private static float q80Block(byte[] q, int o, float[] x, int xo) {
        FloatVector s = ((FloatVector) ByteVector.fromArray(B8, q, o).convertShape(VectorOperators.B2F, F8, 0))
                .mul(FloatVector.fromArray(F8, x, xo));
        s = ((FloatVector) ByteVector.fromArray(B8, q, o + 8).convertShape(VectorOperators.B2F, F8, 0))
                .fma(FloatVector.fromArray(F8, x, xo + 8), s);
        s = ((FloatVector) ByteVector.fromArray(B8, q, o + 16).convertShape(VectorOperators.B2F, F8, 0))
                .fma(FloatVector.fromArray(F8, x, xo + 16), s);
        s = ((FloatVector) ByteVector.fromArray(B8, q, o + 24).convertShape(VectorOperators.B2F, F8, 0))
                .fma(FloatVector.fromArray(F8, x, xo + 24), s);
        return s.reduceLanes(VectorOperators.ADD);
    }

    private static float iq4xs(MemorySegment m, long row, float[] x, int at, int k) {
        byte[] q = row(m, row, 136 * (k / 256));
        ByteVector table = ByteVector.fromArray(B16, IQ4, 0);
        byte[] scratch = new byte[32];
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
