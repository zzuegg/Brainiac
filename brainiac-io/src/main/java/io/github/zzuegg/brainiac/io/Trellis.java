package io.github.zzuegg.brainiac.io;

/**
 * Brainiac's trellis-coded weight formats {@code TRELLIS2} and {@code TRELLIS3} (GGML type ids
 * 250 and 251, not llama.cpp's): about 2.1 and 3.1 bits per weight, from a bitshift trellis
 * (as in QTIP, Tseng et al. 2024) searched with the Viterbi algorithm.
 *
 * <p>A block holds 256 values: a float16 scale {@code d}, the 12-bit start state {@code s0}
 * as a little-endian short, then {@code k} bits for each of the other 255 values ({@code k}
 * = 2 or 3), least significant bit first, one bit stream. Each value shifts its {@code k}
 * bits into the low end of the state, {@code s = ((s << k) | bits) & 0xFFF}, and is
 * {@code d * CODEBOOK[s]}. The codebook is computed, not stored: QTIP's "1MAD" code, the
 * sum of the four bytes of {@code 34038481 s + 76625530 (mod 2^32)}, centred and scaled to unit
 * variance, which is close to Gaussian. A state depends on the last {@code 12 / k} values
 * only, so any value can be decoded on its own (a GPU kernel does not need the previous one).
 *
 * <p>The values are the weights in a rotated basis: a matrix's input must first be multiplied by
 * its {@code <name>.trellis_in} vector (random signs over per-input importance scales) and then
 * by a normalized Sylvester Hadamard matrix in blocks of {@code trellis.hadamard_block} inputs.
 * The models that read these files do that; the values here are the rotated weights.
 */
public final class Trellis {

    /** Bits of the state. */
    public static final int STATE_BITS = 12;

    /** Values per block. */
    public static final int BLOCK = 256;

    /** The codebook: {@code CODEBOOK[s]} for each 12-bit state. */
    static final float[] CODEBOOK = new float[1 << STATE_BITS];

    static {
        double norm = Math.sqrt(4 * (256.0 * 256.0 - 1) / 12);
        for (int s = 0; s < CODEBOOK.length; s++) {
            long x = (s * 34038481L + 76625530L) & 0xFFFFFFFFL;
            long sum = (x & 0xFF) + ((x >>> 8) & 0xFF) + ((x >>> 16) & 0xFF) + ((x >>> 24) & 0xFF);
            CODEBOOK[s] = (float) ((sum - 510) / norm);
        }
    }

    private Trellis() {
    }

    /** @return the codebook value of a state */
    public static float codebook(int state) {
        return CODEBOOK[state];
    }

    /**
     * Decodes the block at {@code at} of {@code b} into {@code y[o, o + 256)}.
     *
     * @param k bits per value, 2 or 3
     */
    static void decode(byte[] b, int at, int k, float[] y, int o) {
        float d = Float.float16ToFloat((short) ((b[at] & 0xFF) | (b[at + 1] & 0xFF) << 8));
        int s = ((b[at + 2] & 0xFF) | (b[at + 3] & 0xFF) << 8) & 0xFFF;
        y[o] = d * CODEBOOK[s];
        int mask = (1 << k) - 1;
        int p = at + 4;
        long acc = 0;
        int have = 0;
        for (int t = 1; t < BLOCK; t++) {
            if (have < k) {
                acc |= (long) (b[p++] & 0xFF) << have;
                have += 8;
            }
            s = ((s << k) | (int) (acc & mask)) & 0xFFF;
            acc >>>= k;
            have -= k;
            y[o + t] = d * CODEBOOK[s];
        }
    }

    /** As {@link #decode(byte[], int, int, float[], int)} from a file's mapping. */
    static void decode(java.lang.foreign.MemorySegment m, long at, int k, int bytes, float[] y, int o) {
        byte[] b = new byte[bytes];
        java.lang.foreign.MemorySegment.copy(m, java.lang.foreign.ValueLayout.JAVA_BYTE, at, b, 0, bytes);
        decode(b, 0, k, y, o);
    }

    /**
     * {@code x <- H (t * x)} in place for {@code rows} rows of {@code width}: the input
     * transform of a trellis matrix, {@code t} its {@code trellis_in} vector, {@code H} the
     * normalized Sylvester Hadamard matrix in blocks of {@code block}.
     */
    public static void transformInputs(float[] x, int rows, int width, float[] t, int block) {
        float norm = (float) (1 / Math.sqrt(block));
        for (int r = 0; r < rows; r++) {
            int o = r * width;
            for (int i = 0; i < width; i++) {
                x[o + i] *= t[i];
            }
            for (int b0 = 0; b0 < width; b0 += block) {
                for (int h = 1; h < block; h <<= 1) {
                    for (int i = 0; i < block; i += h << 1) {
                        for (int j = i; j < i + h; j++) {
                            float a = x[o + b0 + j];
                            float c = x[o + b0 + j + h];
                            x[o + b0 + j] = a + c;
                            x[o + b0 + j + h] = a - c;
                        }
                    }
                }
                for (int i = 0; i < block; i++) {
                    x[o + b0 + i] *= norm;
                }
            }
        }
    }
}
