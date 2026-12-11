package io.github.zzuegg.brainiac.llm;

import io.github.zzuegg.brainiac.tensor.DType;
import io.github.zzuegg.brainiac.tensor.Kernel;
import io.github.zzuegg.brainiac.tensor.Shape;
import io.github.zzuegg.brainiac.tensor.Tensor;
import java.util.ArrayList;
import java.util.List;

/**
 * The steps of {@link Qwen35}'s blocks between its products, as kernels on the model's device,
 * so that a whole forward pass stays there and only the logits come back. Each is a GLSL
 * shader for the Vulkan backend with the same computation in Java for the others, and each
 * reads its inputs where they lie (a column range of a joined projection, the state at the
 * front of the last step's output), so that no slices are copied out first.
 */
final class Qwen35Kernels {

    /** Invocations per work group of the shaders; a delta net's key width must divide it. */
    static final int GROUP = 256;

    private Qwen35Kernels() {
    }

    // ---------------------------------------------------------------- the Hadamard rotation

    /**
     * {@code H (D P x)} for every row: the permutation from the tiled to the grouped order of
     * a delta net's value heads ({@code nk} key heads, {@code rep} value heads each; none when
     * {@code nk} is 0), the signs, then the normalized Walsh-Hadamard transform of each block.
     * Blocks of up to 256 run as butterflies in shared memory, larger ones as sums.
     */
    static final Kernel ROTATE = Kernel.of("qwen35_rotate", 2, """
            shared float sh[GROUP];
            float permuted(uint g, uint width, uint nk, uint rep) {
                uint r = g / width;
                uint c = g % width;
                uint src = c;
                if (nk > 0u) {
                    uint hd = width / (nk * rep);
                    uint e = c % hd;
                    uint q = c / hd;
                    src = hd * (q / rep + nk * (q % rep)) + e;
                }
                return float(LOAD(p.x0, r * width + src)) * float(LOAD(p.x1, c));
            }
            void main() {
                uint g = gid();
                uint l = gl_LocalInvocationID.x;
                uint width = uint(p.ints[0]);
                uint b = uint(p.ints[1]);
                uint nk = uint(p.ints[2]);
                uint rep = uint(p.ints[3]);
                float scale = inversesqrt(float(b));
                if (b <= GROUP) {
                    // a group's 256 values are whole blocks: rows are whole blocks wide
                    sh[l] = g < p.n ? permuted(g, width, nk, rep) : 0.0;
                    barrier();
                    for (uint h = 1u; h < b; h <<= 1) {
                        float v = (l & h) == 0u ? sh[l] + sh[l + h] : sh[l - h] - sh[l];
                        barrier();
                        sh[l] = v;
                        barrier();
                    }
                    if (g < p.n) {
                        STORE(p.y, g, ACC(sh[l] * scale));
                    }
                } else {
                    if (g >= p.n) {
                        return;
                    }
                    uint pos = (g % width) % b;
                    uint base = g - pos;
                    float acc = 0.0;
                    for (uint j = 0u; j < b; j++) {
                        float v = permuted(base + j, width, nk, rep);
                        acc += (bitCount(pos & j) & 1) == 0 ? v : -v;
                    }
                    STORE(p.y, g, ACC(acc * scale));
                }
            }""", (in, out, ints, floats) -> {
                int width = ints[0];
                int b = ints[1];
                int nk = ints[2];
                int rep = ints[3];
                float scale = (float) (1 / Math.sqrt(b));
                float[] row = new float[width];
                for (int r = 0; r < out.length / width; r++) {
                    for (int c = 0; c < width; c++) {
                        int src = c;
                        if (nk > 0) {
                            int hd = width / (nk * rep);
                            int q = c / hd;
                            src = hd * (q / rep + nk * (q % rep)) + c % hd;
                        }
                        row[c] = (float) in[0][r * width + src] * (float) in[1][c];
                    }
                    for (int o = 0; o < width; o += b) {
                        for (int h = 1; h < b; h <<= 1) {
                            for (int i = o; i < o + b; i += h << 1) {
                                for (int j = i; j < i + h; j++) {
                                    float x = row[j];
                                    float y = row[j + h];
                                    row[j] = x + y;
                                    row[j + h] = x - y;
                                }
                            }
                        }
                    }
                    for (int c = 0; c < width; c++) {
                        out[r * width + c] = row[c] * scale;
                    }
                }
            });

    /** The most values of a block {@link #ROTATE_BLOCKS} transforms in shared memory. */
    static final int LARGEST_BLOCK = 4096;

    /**
     * {@link #ROTATE} for blocks of 512 to {@value #LARGEST_BLOCK}: a work group per block, in
     * shared memory, as butterflies; the groups past the last block do nothing.
     */
    static final Kernel ROTATE_BLOCKS = Kernel.of("qwen35_rotate_blocks", 2, """
            shared float sh[4096];
            float permuted(uint g, uint width, uint nk, uint rep) {
                uint r = g / width;
                uint c = g % width;
                uint src = c;
                if (nk > 0u) {
                    uint hd = width / (nk * rep);
                    uint e = c % hd;
                    uint q = c / hd;
                    src = hd * (q / rep + nk * (q % rep)) + e;
                }
                return float(LOAD(p.x0, r * width + src)) * float(LOAD(p.x1, c));
            }
            void main() {
                uint l = gl_LocalInvocationID.x;
                uint group = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
                uint width = uint(p.ints[0]);
                uint b = uint(p.ints[1]);
                uint nk = uint(p.ints[2]);
                uint rep = uint(p.ints[3]);
                if (group >= p.n / b) {
                    return;
                }
                uint base = group * b;
                for (uint e = l; e < b; e += GROUP) {
                    sh[e] = permuted(base + e, width, nk, rep);
                }
                barrier();
                for (uint h = 1u; h < b; h <<= 1) {
                    for (uint q = l; q < b / 2u; q += GROUP) {
                        uint i = (q / h) * 2u * h + q % h;
                        float x = sh[i];
                        float y = sh[i + h];
                        sh[i] = x + y;
                        sh[i + h] = x - y;
                    }
                    barrier();
                }
                float scale = inversesqrt(float(b));
                for (uint e = l; e < b; e += GROUP) {
                    STORE(p.y, base + e, ACC(sh[e] * scale));
                }
            }""", ROTATE.reference());

    /**
     * The rotation of what comes before a product, in the same kernel: {@code ints[2]} = 1 for
     * RMSNorm of the rows by {@code x3}'s weights, 2 for SwiGLU of {@code x0} (gate) and {@code
     * x1} (up); no permutation. With {@code ints[3]} = F != 0 SwiGLU reads gate and up from one
     * product {@code [n, 2F]} in {@code x0}, gate in each row's first F columns. A work group per
     * block (any power of two up to {@value #LARGEST_BLOCK}), in turn over the blocks when there
     * are more blocks than groups.
     */
    static final Kernel ROTATE_FUSED = Kernel.of("qwen35_rotate_fused", 4, """
            shared float sh[4096];
            shared float red[GROUP];
            void main() {
                uint l = gl_LocalInvocationID.x;
                uint group = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
                uint groups = gl_NumWorkGroups.x * gl_NumWorkGroups.y;
                uint width = uint(p.ints[0]);
                uint b = uint(p.ints[1]);
                uint mode = uint(p.ints[2]);
                uint blocks = p.n / b;
                for (uint blk = group; blk < blocks; blk += groups) {
                    uint base = blk * b;
                    uint row = base / width;
                    uint c0 = base % width;
                    float scale = inversesqrt(float(b));
                    if (mode == 1u) {
                        float ss = 0.0;
                        for (uint e = l; e < width; e += GROUP) {
                            float v = float(LOAD(p.x0, row * width + e));
                            ss += v * v;
                        }
                        red[l] = ss;
                        barrier();
                        for (uint s = GROUP / 2; s > 0u; s >>= 1) {
                            if (l < s) {
                                red[l] += red[l + s];
                            }
                            barrier();
                        }
                        scale *= inversesqrt(red[0] / float(width) + p.floats[0]);
                    }
                    for (uint e = l; e < b; e += GROUP) {
                        float v = mode == 3u ? 0.0 : float(LOAD(p.x0, base + e));
                        if (mode == 1u) {
                            v *= float(LOAD(p.x3, c0 + e));
                        } else if (mode == 2u) {
                            v = v / (1.0 + exp(-v)) * float(LOAD(p.x1, base + e));
                        } else if (mode == 3u) {
                            // gate and up side by side in each row of one product
                            uint f = uint(p.ints[3]);
                            uint i = base + e;
                            uint at = (i / f) * 2u * f + i % f;
                            v = float(LOAD(p.x0, at));
                            v = v / (1.0 + exp(-v)) * float(LOAD(p.x0, at + f));
                        }
                        sh[e] = v * float(LOAD(p.x2, c0 + e));
                    }
                    barrier();
                    for (uint h = 1u; h < b; h <<= 1) {
                        for (uint q = l; q < b / 2u; q += GROUP) {
                            uint i = (q / h) * 2u * h + q % h;
                            float x = sh[i];
                            float y = sh[i + h];
                            sh[i] = x + y;
                            sh[i + h] = x - y;
                        }
                        barrier();
                    }
                    for (uint e = l; e < b; e += GROUP) {
                        STORE(p.y, base + e, ACC(sh[e] * scale));
                    }
                    barrier();
                }
            }""", (in, out, ints, floats) -> {
                int width = ints[0];
                int b = ints[1];
                int mode = ints[2];
                double[] x = new double[out.length];
                for (int g = 0; g < out.length; g++) {
                    float v;
                    if (mode == 3) {
                        int f = ints[3];
                        int at = (g / f) * 2 * f + g % f;
                        v = (float) in[0][at];
                        v = v / (1 + (float) Math.exp(-v)) * (float) in[0][at + f];
                    } else {
                        v = (float) in[0][g];
                    }
                    if (mode == 2) {
                        v = v / (1 + (float) Math.exp(-v)) * (float) in[1][g];
                    }
                    x[g] = v;
                }
                if (mode == 1) {
                    for (int r = 0; r < out.length / width; r++) {
                        double ss = 0;
                        for (int c = 0; c < width; c++) {
                            ss += x[r * width + c] * x[r * width + c];
                        }
                        float rs = (float) (1 / Math.sqrt(ss / width + floats[0]));
                        for (int c = 0; c < width; c++) {
                            x[r * width + c] = (float) x[r * width + c] * rs * (float) in[3][c];
                        }
                    }
                }
                ROTATE.reference().run(new double[][] {x, in[2]}, out, new int[] {width, b, 0, 1}, new float[0]);
            });

    /** {@link #ROTATE_FUSED}'s RMSNorm (mode 1) or SwiGLU (mode 2) and rotation; {@code up} and {@code norm} as the mode needs. */
    static Tensor rotateFused(int mode, Tensor x, Tensor up, Tensor norm, Tensor signs, int width, int block,
            float eps) {
        return Tensor.custom(ROTATE_FUSED, x.shape(), DType.FLOAT32, new int[] {width, block, mode, 0},
                new float[] {eps}, x, up == null ? x : up, signs, norm == null ? signs : norm);
    }

    /** {@link #ROTATE_FUSED}'s SwiGLU (mode 3) of gate and up side by side in {@code gateUp} {@code [n, 2 width]}. */
    static Tensor rotateSwiGlu(Tensor gateUp, Tensor signs, int width, int block) {
        int n = gateUp.shape().dim(0);
        return Tensor.custom(ROTATE_FUSED, Shape.of(n, width), DType.FLOAT32, new int[] {width, block, 3, width},
                new float[] {0}, gateUp, gateUp, signs, signs);
    }

    static Tensor rotate(Tensor x, Tensor signs, int width, int block, int nk, int rep) {
        Kernel k = block > GROUP && block <= LARGEST_BLOCK ? ROTATE_BLOCKS : ROTATE;
        return Tensor.custom(k, x.shape(), DType.FLOAT32, new int[] {width, block, nk, rep}, new float[0], x, signs);
    }

    /** Fused SwiGLU of gate and up side by side in {@code [n, 2 * ff]} -> {@code [n, ff]}. */
    static final Kernel SWIGLU = Kernel.of("qwen35_swiglu", 1, """
            void main() {
                uint g = gid();
                if (g >= p.n) {
                    return;
                }
                uint f = uint(p.ints[0]);
                uint row = g / f;
                uint col = g % f;
                uint at = row * 2u * f + col;
                float gate = float(LOAD(p.x0, at));
                float up = float(LOAD(p.x0, at + f));
                STORE(p.y, g, ACC((gate / (1.0 + exp(-gate))) * up));
            }""", (in, out, ints, floats) -> {
                int f = ints[0];
                for (int g = 0; g < out.length; g++) {
                    int at = (g / f) * 2 * f + g % f;
                    float gate = (float) in[0][at];
                    float up = (float) in[0][at + f];
                    out[g] = (gate / (1f + (float) Math.exp(-gate))) * up;
                }
            });

    static Tensor swiglu(Tensor gateUp, int ff) {
        return Tensor.custom(SWIGLU, Shape.of(gateUp.shape().dim(0), ff), DType.FLOAT32, new int[] {ff}, new float[0],
                gateUp);
    }

    // ---------------------------------------------------------------- the delta net

    /**
     * The causal depthwise convolution and SiLU. Output: the new state (the last {@code k - 1}
     * inputs, {@code [k - 1, cd]}), then the {@code [n, cd]} results. Inputs: the last state
     * (at the front of its buffer), the projection holding the inputs (row stride {@code
     * ints[3]}, from column 0), the weights {@code [cd, k]}.
     */
    static final Kernel CONV = Kernel.of("qwen35_conv", 3, """
            float at(int r, uint ch, uint cd, int k, uint stride) {
                return r < 0 ? float(LOAD(p.x0, uint(r + k - 1) * cd + ch)) : float(LOAD(p.x1, uint(r) * stride + ch));
            }
            void main() {
                uint g = gid();
                if (g >= p.n) {
                    return;
                }
                int n = p.ints[0];
                uint cd = uint(p.ints[1]);
                int k = p.ints[2];
                uint stride = uint(p.ints[3]);
                uint kept = uint(k - 1) * cd;
                if (g < kept) {
                    STORE(p.y, g, ACC(at(n - (k - 1) + int(g / cd), g % cd, cd, k, stride)));
                    return;
                }
                uint e = g - kept;
                int t = int(e / cd);
                uint ch = e % cd;
                float sum = 0.0;
                for (int i = 0; i < k; i++) {
                    sum += float(LOAD(p.x2, ch * uint(k) + uint(i))) * at(t + i - (k - 1), ch, cd, k, stride);
                }
                STORE(p.y, g, ACC(sum / (1.0 + exp(-sum))));
            }""", (in, out, ints, floats) -> {
                int n = ints[0];
                int cd = ints[1];
                int k = ints[2];
                int stride = ints[3];
                int kept = (k - 1) * cd;
                for (int g = 0; g < out.length; g++) {
                    if (g < kept) {
                        out[g] = convAt(in, n - (k - 1) + g / cd, g % cd, cd, k, stride);
                        continue;
                    }
                    int t = (g - kept) / cd;
                    int ch = (g - kept) % cd;
                    float sum = 0;
                    for (int i = 0; i < k; i++) {
                        sum += (float) in[2][ch * k + i] * convAt(in, t + i - (k - 1), ch, cd, k, stride);
                    }
                    out[g] = sum / (1 + (float) Math.exp(-sum));
                }
            });

    private static float convAt(double[][] in, int r, int ch, int cd, int k, int stride) {
        return (float) (r < 0 ? in[0][(r + k - 1) * cd + ch] : in[1][r * stride + ch]);
    }

    static Tensor conv(Tensor state, Tensor mixed, int stride, Tensor weights, int n, int cd, int k) {
        return Tensor.custom(CONV, Shape.of((k - 1 + n) * cd), DType.FLOAT32, new int[] {n, cd, k, stride},
                new float[0], state, mixed, weights);
    }

    /**
     * The gated delta rule over {@code n} tokens, one invocation per value of the state {@code
     * [nv, dv, dk]}: each row of a head's state is decayed, corrected toward the value and read
     * by the query on its own, so a row's {@code dk} invocations sum their products in shared
     * memory. Output: the new state (with {@code floats[7]} = 1, the state after each token, {@code
     * [n, nv, dv, dk]}), then the {@code [n, nv, dv]} reads. Inputs: the convolved
     * {@code q | k | v} rows (from {@code floats[5]}), the last state (from {@code floats[6]}),
     * beta and alpha (row stride {@code floats[3]}, alpha from {@code floats[4]}),
     * {@code dt_bias} and {@code a}. Queries and keys are L2-normalized here.
     */
    static final Kernel DELTA = Kernel.of("qwen35_delta", 6, """
            shared float ra[GROUP];
            shared float rb[GROUP];
            // sums ra (and rb) over each run of dk invocations; every invocation calls it
            void sum(uint l, uint dk) {
                for (uint s = dk >> 1; s > 0u; s >>= 1) {
                    barrier();
                    if ((l % dk) < s) {
                        ra[l] += ra[l + s];
                        rb[l] += rb[l + s];
                    }
                }
                barrier();
            }
            void main() {
                uint g = gid();
                uint l = gl_LocalInvocationID.x;
                int n = p.ints[0];
                uint nk = uint(p.ints[1]);
                uint nv = uint(p.ints[2]);
                uint dk = uint(p.ints[3]);
                float eps = p.floats[0];
                float qScale = p.floats[1];
                uint dv = uint(p.floats[2]);
                uint baStride = uint(p.floats[3]);
                uint alphaAt = uint(p.floats[4]);
                uint xsAt = uint(p.floats[5]);
                bool each = p.floats[7] != 0.0;
                uint states = nv * dv * dk;
                uint reads = each ? uint(n) * states : states;
                if (g - l >= states) {
                    return;   // the reads: written by the state's invocations
                }
                bool live = g < states;
                uint s0 = live ? g : states - 1u;
                uint head = s0 / (dv * dk);
                uint j = (s0 / dk) % dv;
                uint i = s0 % dk;
                uint base = l - l % dk;
                uint kh = head % nk;   // llama.cpp's tiled order of the value heads
                uint cd = 2u * nk * dk + nv * dv;
                float st = float(LOAD(p.x1, uint(p.floats[6]) + s0));
                float dtBias = float(LOAD(p.x4, head));
                float a = float(LOAD(p.x5, head));
                for (int t = 0; t < n; t++) {
                    uint row = xsAt + uint(t) * cd;
                    float q = float(LOAD(p.x0, row + kh * dk + i));
                    float k = float(LOAD(p.x0, row + nk * dk + kh * dk + i));
                    float v = float(LOAD(p.x0, row + 2u * nk * dk + head * dv + j));
                    float beta = 1.0 / (1.0 + exp(-float(LOAD(p.x2, uint(t) * baStride + head))));
                    float x = float(LOAD(p.x3, uint(t) * baStride + alphaAt + head)) + dtBias;
                    float decay = exp((x > 20.0 ? x : log(1.0 + exp(x))) * a);
                    barrier();
                    ra[l] = k * k;
                    rb[l] = q * q;
                    sum(l, dk);
                    k *= inversesqrt(ra[base] + eps);
                    q *= inversesqrt(rb[base] + eps);
                    st *= decay;
                    barrier();
                    ra[l] = st * k;
                    rb[l] = 0.0;
                    sum(l, dk);
                    float delta = (v - ra[base]) * beta;
                    st += k * delta;
                    barrier();
                    ra[l] = st * q;
                    sum(l, dk);
                    if (live && i == 0u) {
                        STORE(p.y, reads + (uint(t) * nv + head) * dv + j, ACC(ra[base] * qScale));
                    }
                    if (live && each) {
                        STORE(p.y, uint(t) * states + g, ACC(st));
                    }
                }
                if (live && !each) {
                    STORE(p.y, g, ACC(st));
                }
            }""", (in, out, ints, floats) -> {
                int n = ints[0];
                int nk = ints[1];
                int nv = ints[2];
                int dk = ints[3];
                float eps = floats[0];
                float qScale = floats[1];
                int dv = (int) floats[2];
                int baStride = (int) floats[3];
                int alphaAt = (int) floats[4];
                int xsAt = (int) floats[5];
                int stateAt = (int) floats[6];
                boolean each = floats[7] != 0;
                int states = nv * dv * dk;
                int reads = each ? n * states : states;
                int cd = 2 * nk * dk + nv * dv;
                float[] q = new float[dk];
                float[] k = new float[dk];
                for (int head = 0; head < nv; head++) {
                    int kh = head % nk;
                    for (int j = 0; j < dv; j++) {
                        float[] st = new float[dk];
                        int so = (head * dv + j) * dk;
                        for (int i = 0; i < dk; i++) {
                            st[i] = (float) in[1][stateAt + so + i];
                        }
                        for (int t = 0; t < n; t++) {
                            int row = xsAt + t * cd;
                            float kk = 0;
                            float qq = 0;
                            for (int i = 0; i < dk; i++) {
                                q[i] = (float) in[0][row + kh * dk + i];
                                k[i] = (float) in[0][row + nk * dk + kh * dk + i];
                                kk += k[i] * k[i];
                                qq += q[i] * q[i];
                            }
                            float kr = (float) (1 / Math.sqrt(kk + eps));
                            float qr = (float) (1 / Math.sqrt(qq + eps));
                            float v = (float) in[0][row + 2 * nk * dk + head * dv + j];
                            float beta = 1 / (1 + (float) Math.exp(-in[2][t * baStride + head]));
                            float x = (float) in[3][t * baStride + alphaAt + head] + (float) in[4][head];
                            float decay = (float) Math.exp((x > 20 ? x : (float) Math.log1p(Math.exp(x))) * (float) in[5][head]);
                            float dot = 0;
                            for (int i = 0; i < dk; i++) {
                                st[i] *= decay;
                                dot += st[i] * k[i] * kr;
                            }
                            float delta = (v - dot) * beta;
                            float read = 0;
                            for (int i = 0; i < dk; i++) {
                                st[i] += k[i] * kr * delta;
                                read += st[i] * q[i] * qr;
                            }
                            out[reads + (t * nv + head) * dv + j] = read * qScale;
                            if (each) {
                                for (int i = 0; i < dk; i++) {
                                    out[t * states + so + i] = st[i];
                                }
                            }
                        }
                        if (!each) {
                            for (int i = 0; i < dk; i++) {
                                out[so + i] = st[i];
                            }
                        }
                    }
                }
            });

    /**
     * {@link #DELTA} with four values of the state per invocation and one barrier per token:
     * a row's {@code dk / 4} invocations share their partial sums of {@code k.k}, {@code q.q},
     * {@code k.q}, {@code s.k} and {@code s.q} (the decayed state) and each adds them up, since
     * the read after the update is {@code s.q + (k.q) delta}; the sums alternate between two
     * buffers, so a token's writes never meet the last token's reads. For {@code dk} a multiple
     * of 4 with {@code dk / 4} dividing the work group.
     */
    static final Kernel DELTA4 = Kernel.of("qwen35_delta4", 6, """
            #define CLUSTERED 1
            #if CLUSTERED
            #extension GL_KHR_shader_subgroup_clustered : require
            #endif
            shared float part[2][5][GROUP];
            void main() {
                uint g = gid();
                uint l = gl_LocalInvocationID.x;
                int n = p.ints[0];
                uint nk = uint(p.ints[1]);
                uint nv = uint(p.ints[2]);
                uint dk = uint(p.ints[3]);
                float eps = p.floats[0];
                float qScale = p.floats[1];
                uint dv = uint(p.floats[2]);
                uint baStride = uint(p.floats[3]);
                uint alphaAt = uint(p.floats[4]);
                uint xsAt = uint(p.floats[5]);
                bool each = p.floats[7] != 0.0;
                uint lanes = dk >> 2;
                uint states = nv * dv * dk;
                uint quads = states >> 2;
                uint reads = each ? uint(n) * states : states;
                if (g - l >= quads) {
                    return;   // the whole group is past the state
                }
                bool live = g < quads;
                uint s0 = (live ? g : quads - 1u) * 4u;
                uint head = s0 / (dv * dk);
                uint j = (s0 / dk) % dv;
                uint i0 = s0 % dk;
                uint base = l - l % lanes;
                // rows of 32 (dk = 128) within subgroups of at least 32: their sums by subgroup
                // operations (in DELTA4_SHARED: the sums through shared memory)
                #if CLUSTERED
                bool clustered = lanes == 32u && gl_SubgroupSize >= 32u;
                #endif
                uint kh = head % nk;   // llama.cpp's tiled order of the value heads
                uint cd = 2u * nk * dk + nv * dv;
                uint at = uint(p.floats[6]) + s0;
                vec4 st = vec4(LOAD(p.x1, at), LOAD(p.x1, at + 1u), LOAD(p.x1, at + 2u), LOAD(p.x1, at + 3u));
                float dtBias = float(LOAD(p.x4, head));
                float a = float(LOAD(p.x5, head));
                for (int t = 0; t < n; t++) {
                    uint row = xsAt + uint(t) * cd;
                    uint qa = row + kh * dk + i0;
                    uint ka = qa + nk * dk;
                    vec4 q = vec4(LOAD(p.x0, qa), LOAD(p.x0, qa + 1u), LOAD(p.x0, qa + 2u), LOAD(p.x0, qa + 3u));
                    vec4 k = vec4(LOAD(p.x0, ka), LOAD(p.x0, ka + 1u), LOAD(p.x0, ka + 2u), LOAD(p.x0, ka + 3u));
                    float v = float(LOAD(p.x0, row + 2u * nk * dk + head * dv + j));
                    float beta = 1.0 / (1.0 + exp(-float(LOAD(p.x2, uint(t) * baStride + head))));
                    float x = float(LOAD(p.x3, uint(t) * baStride + alphaAt + head)) + dtBias;
                    float decay = exp((x > 20.0 ? x : log(1.0 + exp(x))) * a);
                    st *= decay;
                    float kk = 0.0, qq = 0.0, kq = 0.0, sk = 0.0, sq = 0.0;
                    #if CLUSTERED
                    if (clustered) {
                        // a row's 32 invocations in one subgroup: added up there, with no
                        // barrier and no shared memory
                        vec4 sums = subgroupClusteredAdd(vec4(dot(k, k), dot(q, q), dot(k, q), dot(st, k)), 32);
                        kk = sums.x;
                        qq = sums.y;
                        kq = sums.z;
                        sk = sums.w;
                        sq = subgroupClusteredAdd(dot(st, q), 32);
                    } else
                    #endif
                    {
                        uint b = uint(t) & 1u;
                        part[b][0][l] = dot(k, k);
                        part[b][1][l] = dot(q, q);
                        part[b][2][l] = dot(k, q);
                        part[b][3][l] = dot(st, k);
                        part[b][4][l] = dot(st, q);
                        barrier();
                        for (uint e = base; e < base + lanes; e++) {
                            kk += part[b][0][e];
                            qq += part[b][1][e];
                            kq += part[b][2][e];
                            sk += part[b][3][e];
                            sq += part[b][4][e];
                        }
                    }
                    float rk = inversesqrt(kk + eps);
                    float rq = inversesqrt(qq + eps);
                    float delta = (v - sk * rk) * beta;
                    st += k * (rk * delta);
                    if (live && i0 == 0u) {
                        STORE(p.y, reads + (uint(t) * nv + head) * dv + j, ACC((sq + rk * kq * delta) * rq * qScale));
                    }
                    if (live && each) {
                        uint o = uint(t) * states + s0;
                        STORE(p.y, o, ACC(st.x));
                        STORE(p.y, o + 1u, ACC(st.y));
                        STORE(p.y, o + 2u, ACC(st.z));
                        STORE(p.y, o + 3u, ACC(st.w));
                    }
                }
                if (live && !each) {
                    STORE(p.y, s0, ACC(st.x));
                    STORE(p.y, s0 + 1u, ACC(st.y));
                    STORE(p.y, s0 + 2u, ACC(st.z));
                    STORE(p.y, s0 + 3u, ACC(st.w));
                }
            }""", DELTA.reference());

    /** {@link #DELTA4} with its sums always through shared memory, as before subgroup operations. */
    static final Kernel DELTA4_SHARED = Kernel.of("qwen35_delta4s", 6,
            DELTA4.glsl().replace("#define CLUSTERED 1", "#define CLUSTERED 0"), DELTA.reference());

    /** Whether {@link #DELTA4} adds up rows of 32 by subgroup operations ({@code -Dbrainiac.llm.deltaClustered=false}: not). */
    private static final boolean DELTA_CLUSTERED =
            !"false".equalsIgnoreCase(System.getProperty("brainiac.llm.deltaClustered"));

    /** Whether {@link #DELTA4} runs ({@code -Dbrainiac.llm.delta4=false}: the one-value kernel). */
    private static final boolean USE_DELTA4 = !"false".equalsIgnoreCase(System.getProperty("brainiac.llm.delta4"));

    /** Whether prompt prefill uses the chunkwise WY Tensor-Core formulation ({@code -Dbrainiac.llm.deltaChunked=false}: sequential). */
    private static final boolean USE_DELTA_CHUNKED =
            !"false".equalsIgnoreCase(System.getProperty("brainiac.llm.deltaChunked"));

    /** Chunk size for the WY representation of Gated DeltaNet prefill. */
    static final int WY_CHUNK = 32;
    /** Maximum chunks prepared in one macro-batch (512 tokens) to bound temporary VRAM. */
    private static final int WY_MACRO_CHUNKS = 16;

    /**
     * Prepares chunked normalized queries/keys, cumulative log-decays {@code G}, and
     * decay-weighted factors ({@code Q_hat, Q_dec, K_hat, K_end, B_K, B_V, G, beta, chunkDecay})
     * across all {@code numChunks * nv} (chunk, head) pairs in parallel for the chunkwise WY
     * representation of the gated delta rule.
     */
    static final Kernel DELTA_WY_PREP = Kernel.of("qwen35_delta_wy_prep", 5, """
            #define CHUNK 32u
            shared float shG[CHUNK];
            shared float shBeta[CHUNK];
            shared float redQ[GROUP];
            shared float redK[GROUP];
            void main() {
                uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
                uint tid = gl_LocalInvocationID.x;
                uint n = uint(p.ints[0]);
                uint nk = uint(p.ints[1]);
                uint nv = uint(p.ints[2]);
                uint dk = uint(p.ints[3]);
                float eps = p.floats[0];
                float qScale = p.floats[1];
                uint dv = uint(p.floats[2]);
                uint baStride = uint(p.floats[3]);
                uint alphaAt = uint(p.floats[4]);
                uint xsAt = uint(p.floats[5]);
                uint tokStart = uint(p.floats[6]);
                uint numChunks = (n + CHUNK - 1u) / CHUNK;
                uint B = numChunks * nv;
                if (wg >= B) {
                    return;
                }
                uint c = wg / nv;
                uint head = wg % nv;
                uint kh = head % nk;
                uint cd = 2u * nk * dk + nv * dv;
                uint t0 = c * CHUNK;
                float dtBias = float(LOAD(p.x3, head));
                float a = float(LOAD(p.x4, head));
                if (tid < CHUNK) {
                    uint t = t0 + tid;
                    if (t < n) {
                        uint gt = tokStart + t;
                        shBeta[tid] = 1.0 / (1.0 + exp(-float(LOAD(p.x1, gt * baStride + head))));
                        float x = float(LOAD(p.x2, gt * baStride + alphaAt + head)) + dtBias;
                        shG[tid] = (x > 20.0 ? x : log(1.0 + exp(x))) * a;
                    } else {
                        shBeta[tid] = 0.0;
                        shG[tid] = 0.0;
                    }
                }
                barrier();
                if (tid == 0u) {
                    float acc = 0.0;
                    for (uint r = 0u; r < CHUNK; r++) {
                        acc += shG[r];
                        shG[r] = acc;
                    }
                }
                barrier();
                uint offQhat = 0u;
                uint offQdec = B * CHUNK * dk;
                uint offKhat = offQdec + B * CHUNK * dk;
                uint offKend = offKhat + B * CHUNK * dk;
                uint offBK   = offKend + B * CHUNK * dk;
                uint offBV   = offBK   + B * CHUNK * dk;
                uint offG    = offBV   + B * CHUNK * dv;
                uint offBeta = offG    + B * CHUNK;
                uint offDec  = offBeta + B * CHUNK;
                float gLast = shG[CHUNK - 1u];
                if (tid < CHUNK) {
                    STORE(p.y, offG + wg * CHUNK + tid, ACC(shG[tid]));
                    STORE(p.y, offBeta + wg * CHUNK + tid, ACC(shBeta[tid]));
                }
                if (tid == 0u) {
                    STORE(p.y, offDec + wg, ACC(exp(gLast)));
                }
                uint tok = tid >> 3;
                uint lane = tid & 7u;
                uint t = t0 + tok;
                bool valid = t < n;
                uint row = valid ? xsAt + (tokStart + t) * cd : 0u;
                float sq = 0.0;
                float sk = 0.0;
                if (valid) {
                    for (uint i = lane; i < dk; i += 8u) {
                        float qv = float(LOAD(p.x0, row + kh * dk + i));
                        float kv = float(LOAD(p.x0, row + nk * dk + kh * dk + i));
                        sq += qv * qv;
                        sk += kv * kv;
                    }
                }
                redQ[tid] = sq;
                redK[tid] = sk;
                barrier();
                uint rBase = tok << 3;
                float qq = redQ[rBase] + redQ[rBase + 1u] + redQ[rBase + 2u] + redQ[rBase + 3u]
                         + redQ[rBase + 4u] + redQ[rBase + 5u] + redQ[rBase + 6u] + redQ[rBase + 7u];
                float kk = redK[rBase] + redK[rBase + 1u] + redK[rBase + 2u] + redK[rBase + 3u]
                         + redK[rBase + 4u] + redK[rBase + 5u] + redK[rBase + 6u] + redK[rBase + 7u];
                float rq = valid ? inversesqrt(qq + eps) : 0.0;
                float rk = valid ? inversesqrt(kk + eps) : 0.0;
                float gt = shG[tok];
                float bt = shBeta[tok];
                float decStart = valid ? exp(gt) : 0.0;
                float decEnd = valid ? exp(gLast - gt) : 0.0;
                uint baseK = (wg * CHUNK + tok) * dk;
                for (uint i = lane; i < dk; i += 8u) {
                    float qh = valid ? float(LOAD(p.x0, row + kh * dk + i)) * rq : 0.0;
                    float khv = valid ? float(LOAD(p.x0, row + nk * dk + kh * dk + i)) * rk : 0.0;
                    STORE(p.y, offQhat + baseK + i, ACC(qh));
                    STORE(p.y, offQdec + baseK + i, ACC(qh * (decStart * qScale)));
                    STORE(p.y, offKhat + baseK + i, ACC(khv));
                    STORE(p.y, offKend + baseK + i, ACC(khv * decEnd));
                    STORE(p.y, offBK   + baseK + i, ACC(khv * (bt * decStart)));
                }
                uint baseV = (wg * CHUNK + tok) * dv;
                for (uint j = lane; j < dv; j += 8u) {
                    float vv = valid ? float(LOAD(p.x0, row + 2u * nk * dk + head * dv + j)) * bt : 0.0;
                    STORE(p.y, offBV + baseV + j, ACC(vv));
                }
            }""", (in, out, ints, floats) -> {
                int n = ints[0];
                int nk = ints[1];
                int nv = ints[2];
                int dk = ints[3];
                float eps = floats[0];
                float qScale = floats[1];
                int dv = (int) floats[2];
                int baStride = (int) floats[3];
                int alphaAt = (int) floats[4];
                int xsAt = (int) floats[5];
                int tokStart = (int) floats[6];
                int numChunks = (n + WY_CHUNK - 1) / WY_CHUNK;
                int B = numChunks * nv;
                int cd = 2 * nk * dk + nv * dv;
                int offQhat = 0;
                int offQdec = B * WY_CHUNK * dk;
                int offKhat = offQdec + B * WY_CHUNK * dk;
                int offKend = offKhat + B * WY_CHUNK * dk;
                int offBK = offKend + B * WY_CHUNK * dk;
                int offBV = offBK + B * WY_CHUNK * dk;
                int offG = offBV + B * WY_CHUNK * dv;
                int offBeta = offG + B * WY_CHUNK;
                int offDec = offBeta + B * WY_CHUNK;
                float[] gArr = new float[WY_CHUNK];
                float[] bArr = new float[WY_CHUNK];
                for (int wg = 0; wg < B; wg++) {
                    int c = wg / nv;
                    int head = wg % nv;
                    int kh = head % nk;
                    int t0 = c * WY_CHUNK;
                    float dtBias = (float) in[3][head];
                    float a = (float) in[4][head];
                    float acc = 0;
                    for (int r = 0; r < WY_CHUNK; r++) {
                        int t = t0 + r;
                        if (t < n) {
                            int gt = tokStart + t;
                            bArr[r] = 1 / (1 + (float) Math.exp(-in[1][gt * baStride + head]));
                            float x = (float) in[2][gt * baStride + alphaAt + head] + dtBias;
                            acc += (x > 20 ? x : (float) Math.log1p(Math.exp(x))) * a;
                        } else {
                            bArr[r] = 0;
                        }
                        gArr[r] = acc;
                        out[offG + wg * WY_CHUNK + r] = gArr[r];
                        out[offBeta + wg * WY_CHUNK + r] = bArr[r];
                    }
                    float gLast = gArr[WY_CHUNK - 1];
                    out[offDec + wg] = (float) Math.exp(gLast);
                    for (int r = 0; r < WY_CHUNK; r++) {
                        int t = t0 + r;
                        boolean valid = t < n;
                        int baseK = (wg * WY_CHUNK + r) * dk;
                        int baseV = (wg * WY_CHUNK + r) * dv;
                        if (!valid) {
                            for (int i = 0; i < dk; i++) {
                                out[offQhat + baseK + i] = 0;
                                out[offQdec + baseK + i] = 0;
                                out[offKhat + baseK + i] = 0;
                                out[offKend + baseK + i] = 0;
                                out[offBK + baseK + i] = 0;
                            }
                            for (int j = 0; j < dv; j++) {
                                out[offBV + baseV + j] = 0;
                            }
                            continue;
                        }
                        int row = xsAt + (tokStart + t) * cd;
                        float qq = 0;
                        float kk = 0;
                        for (int i = 0; i < dk; i++) {
                            float qv = (float) in[0][row + kh * dk + i];
                            float kv = (float) in[0][row + nk * dk + kh * dk + i];
                            qq += qv * qv;
                            kk += kv * kv;
                        }
                        float rq = (float) (1 / Math.sqrt(qq + eps));
                        float rk = (float) (1 / Math.sqrt(kk + eps));
                        float decStart = (float) Math.exp(gArr[r]);
                        float decEnd = (float) Math.exp(gLast - gArr[r]);
                        float bt = bArr[r];
                        for (int i = 0; i < dk; i++) {
                            float qh = (float) in[0][row + kh * dk + i] * rq;
                            float khv = (float) in[0][row + nk * dk + kh * dk + i] * rk;
                            out[offQhat + baseK + i] = qh;
                            out[offQdec + baseK + i] = qh * (decStart * qScale);
                            out[offKhat + baseK + i] = khv;
                            out[offKend + baseK + i] = khv * decEnd;
                            out[offBK + baseK + i] = khv * (bt * decStart);
                        }
                        for (int j = 0; j < dv; j++) {
                            out[offBV + baseV + j] = (float) in[0][row + 2 * nk * dk + head * dv + j] * bt;
                        }
                    }
                }
            });

    /**
     * Inverts the unit lower-triangular {@code 32x32} intra-chunk system {@code M = I + tril(beta
     * * exp(G_t - G_i) * KK, -1)} to produce {@code T = M^-1} and the causal intra-chunk attention
     * matrix {@code L = qScale * tril(exp(G_t - G_i) * QK)} across all {@code B = numChunks * nv}
     * (chunk, head) pairs in parallel.
     */
    static final Kernel DELTA_WY_SOLVE = Kernel.of("qwen35_delta_wy_solve", 3, """
            #define CHUNK 32u
            shared float shM[CHUNK * CHUNK];
            shared float shT[CHUNK * CHUNK];
            shared float shG[CHUNK];
            shared float shB[CHUNK];
            void main() {
                uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
                uint tid = gl_LocalInvocationID.x;
                uint B = uint(p.ints[0]);
                uint offG = uint(p.ints[1]);
                uint offBeta = uint(p.ints[2]);
                if (wg >= B) {
                    return;
                }
                float qScale = p.floats[0];
                if (tid < CHUNK) {
                    shG[tid] = float(LOAD(p.x2, offG + wg * CHUNK + tid));
                    shB[tid] = float(LOAD(p.x2, offBeta + wg * CHUNK + tid));
                }
                barrier();
                uint base = wg * 1024u;
                uint lOff = B * 1024u + base;
                for (uint e = tid; e < 1024u; e += GROUP) {
                    uint row = e >> 5;
                    uint col = e & 31u;
                    float decay = col <= row ? exp(shG[row] - shG[col]) : 0.0;
                    float mVal = col < row ? shB[row] * decay * float(LOAD(p.x0, base + e))
                                           : (col == row ? 1.0 : 0.0);
                    shM[e] = mVal;
                    float lVal = col <= row ? qScale * decay * float(LOAD(p.x1, base + e)) : 0.0;
                    STORE(p.y, lOff + e, ACC(lVal));
                }
                barrier();
                if (tid < CHUNK) {
                    uint col = tid;
                    for (uint row = 0u; row < col; row++) {
                        shT[row * CHUNK + col] = 0.0;
                    }
                    shT[col * CHUNK + col] = 1.0;
                    for (uint row = col + 1u; row < CHUNK; row++) {
                        float s = 0.0;
                        for (uint r = col; r < row; r++) {
                            s += shM[row * CHUNK + r] * shT[r * CHUNK + col];
                        }
                        shT[row * CHUNK + col] = -s;
                    }
                }
                barrier();
                for (uint e = tid; e < 1024u; e += GROUP) {
                    STORE(p.y, base + e, ACC(shT[e]));
                }
            }""", (in, out, ints, floats) -> {
                int B = ints[0];
                int offG = ints[1];
                int offBeta = ints[2];
                float qScale = floats[0];
                float[] M = new float[WY_CHUNK * WY_CHUNK];
                float[] T = new float[WY_CHUNK * WY_CHUNK];
                for (int wg = 0; wg < B; wg++) {
                    int base = wg * 1024;
                    int lOff = B * 1024 + base;
                    for (int row = 0; row < WY_CHUNK; row++) {
                        float gr = (float) in[2][offG + wg * WY_CHUNK + row];
                        float br = (float) in[2][offBeta + wg * WY_CHUNK + row];
                        for (int col = 0; col < WY_CHUNK; col++) {
                            int e = row * WY_CHUNK + col;
                            float decay = col <= row
                                    ? (float) Math.exp(gr - (float) in[2][offG + wg * WY_CHUNK + col]) : 0;
                            M[e] = col < row ? br * decay * (float) in[0][base + e] : (col == row ? 1.0f : 0.0f);
                            out[lOff + e] = col <= row ? qScale * decay * (float) in[1][base + e] : 0.0f;
                        }
                    }
                    for (int col = 0; col < WY_CHUNK; col++) {
                        for (int row = 0; row < col; row++) {
                            T[row * WY_CHUNK + col] = 0;
                        }
                        T[col * WY_CHUNK + col] = 1;
                        for (int row = col + 1; row < WY_CHUNK; row++) {
                            float s = 0;
                            for (int r = col; r < row; r++) {
                                s += M[row * WY_CHUNK + r] * T[r * WY_CHUNK + col];
                            }
                            T[row * WY_CHUNK + col] = -s;
                        }
                    }
                    for (int e = 0; e < 1024; e++) {
                        out[base + e] = T[e];
                    }
                }
            });

    /**
     * Chunkwise parallel WY formulation of the gated delta rule for prefill: prepares all
     * chunks in parallel, computes intra-chunk Gram matrices and WY factors with batched GEMMs,
     * and advances the recurrent state one 32-token chunk at a time via three batched GEMMs.
     * Produces the exact same {@code [nv*dv*dk + n*nv*dv]} layout as {@link #delta} with
     * {@code each == false}.
     */
    static Tensor deltaChunked(Tensor xs, int xsAt, Tensor state, int stateAt, Tensor beta, Tensor alpha,
            int baStride, int alphaAt, Tensor dtBias, Tensor a, int n, int nk, int nv, int dk, int dv, float eps) {
        int states = nv * dv * dk;
        float qScale = (float) (1.0 / Math.sqrt(dv));
        Tensor curState = state.slice(0, stateAt, stateAt + states).reshape(nv, dv, dk);
        boolean ownsState = false;
        List<Tensor> outPieces = new ArrayList<>();
        int macroTokens = WY_MACRO_CHUNKS * WY_CHUNK;
        for (int tokStart = 0; tokStart < n; tokStart += macroTokens) {
            int batchN = Math.min(macroTokens, n - tokStart);
            int numChunks = (batchN + WY_CHUNK - 1) / WY_CHUNK;
            int B = numChunks * nv;
            int prepSize = Math.toIntExact((long) B * (WY_CHUNK * (5L * dk + dv + 2L) + 1L));
            Tensor prep = Tensor.custom(DELTA_WY_PREP, Shape.of(prepSize), DType.FLOAT32,
                    new int[] {batchN, nk, nv, dk},
                    new float[] {eps, qScale, dv, baStride, alphaAt, xsAt, tokStart},
                    xs, beta, alpha, dtBias, a);
            int offQhat = 0;
            int offQdec = B * WY_CHUNK * dk;
            int offKhat = offQdec + B * WY_CHUNK * dk;
            int offKend = offKhat + B * WY_CHUNK * dk;
            int offBK = offKend + B * WY_CHUNK * dk;
            int offBV = offBK + B * WY_CHUNK * dk;
            int offG = offBV + B * WY_CHUNK * dv;
            int offBeta = offG + B * WY_CHUNK;
            int offDec = offBeta + B * WY_CHUNK;

            Tensor qHat = prep.slice(0, offQhat, offQdec).reshape(numChunks, nv, WY_CHUNK, dk);
            Tensor qDec = prep.slice(0, offQdec, offKhat).reshape(numChunks, nv, WY_CHUNK, dk);
            Tensor kHat = prep.slice(0, offKhat, offKend).reshape(numChunks, nv, WY_CHUNK, dk);
            Tensor kEnd = prep.slice(0, offKend, offBK).reshape(numChunks, nv, WY_CHUNK, dk);
            Tensor bK = prep.slice(0, offBK, offBV).reshape(numChunks, nv, WY_CHUNK, dk);
            Tensor bV = prep.slice(0, offBV, offG).reshape(numChunks, nv, WY_CHUNK, dv);
            Tensor chunkDec = prep.slice(0, offDec, offDec + B).reshape(numChunks, nv, 1, 1);

            Tensor kHatT = kHat.transpose();
            Tensor kk = kHat.matmul(kHatT);
            Tensor qk = qHat.matmul(kHatT);
            Tensor tl = Tensor.custom(DELTA_WY_SOLVE, Shape.of(2 * B * WY_CHUNK * WY_CHUNK), DType.FLOAT32,
                    new int[] {B, offG, offBeta}, new float[] {qScale}, kk, qk, prep);
            Tensor tMat = tl.slice(0, 0, B * WY_CHUNK * WY_CHUNK).reshape(numChunks, nv, WY_CHUNK, WY_CHUNK);
            Tensor lMat = tl.slice(0, B * WY_CHUNK * WY_CHUNK, 2 * B * WY_CHUNK * WY_CHUNK)
                    .reshape(numChunks, nv, WY_CHUNK, WY_CHUNK);
            Tensor wMat = tMat.matmul(bK);
            Tensor uMat = tMat.matmul(bV);
            Tensor.evaluate(List.of(wMat, uMat, lMat));
            kk.release();
            qk.release();

            List<Tensor> chunkOuts = new ArrayList<>(numChunks);
            for (int c = 0; c < numChunks; c++) {
                Tensor wC = wMat.slice(0, c, c + 1).reshape(nv, WY_CHUNK, dk);
                Tensor uC = uMat.slice(0, c, c + 1).reshape(nv, WY_CHUNK, dv);
                Tensor qDecC = qDec.slice(0, c, c + 1).reshape(nv, WY_CHUNK, dk);
                Tensor kEndC = kEnd.slice(0, c, c + 1).reshape(nv, WY_CHUNK, dk);
                Tensor lC = lMat.slice(0, c, c + 1).reshape(nv, WY_CHUNK, WY_CHUNK);
                Tensor decC = chunkDec.slice(0, c, c + 1).reshape(nv, 1, 1);

                Tensor sT = curState.transpose();
                Tensor ws = wC.matmul(sT);
                Tensor deltaC = uC.sub(ws);
                Tensor qs = qDecC.matmul(sT);
                Tensor ld = lC.matmul(deltaC);
                Tensor outC = qs.add(ld);
                Tensor dK = deltaC.transpose().matmul(kEndC);
                Tensor decayed = curState.mul(decC);
                Tensor nextState = decayed.add(dK);
                Tensor.evaluate(List.of(outC, nextState));
                ws.release();
                deltaC.release();
                qs.release();
                ld.release();
                dK.release();
                decayed.release();
                if (ownsState) {
                    curState.release();
                }
                curState = nextState;
                ownsState = true;
                chunkOuts.add(outC);
            }
            wMat.release();
            uMat.release();
            tl.release();
            prep.release();

            Tensor[] reshapedOuts = new Tensor[numChunks];
            for (int c = 0; c < numChunks; c++) {
                reshapedOuts[c] = chunkOuts.get(c).reshape(1, nv, WY_CHUNK, dv);
            }
            Tensor stacked = numChunks == 1 ? reshapedOuts[0] : Tensor.concat(0, reshapedOuts);
            Tensor reordered = stacked.permute(0, 2, 1, 3).reshape(numChunks * WY_CHUNK, nv, dv);
            Tensor trimmed = batchN == numChunks * WY_CHUNK ? reordered : reordered.slice(0, 0, batchN);
            Tensor flatPiece = trimmed.reshape(batchN * nv * dv);
            Tensor.evaluate(List.of(flatPiece));
            if (numChunks > 1) {
                stacked.release();
            }
            for (Tensor co : chunkOuts) {
                co.release();
            }
            outPieces.add(flatPiece);
        }
        Tensor[] parts = new Tensor[1 + outPieces.size()];
        parts[0] = curState.reshape(states);
        for (int i = 0; i < outPieces.size(); i++) {
            parts[1 + i] = outPieces.get(i);
        }
        Tensor result = Tensor.concat(0, parts);
        Tensor.evaluate(List.of(result));
        if (ownsState) {
            curState.release();
        }
        for (Tensor piece : outPieces) {
            piece.release();
        }
        return result;
    }

    static Tensor delta(Tensor xs, int xsAt, Tensor state, int stateAt, boolean each, Tensor beta, Tensor alpha,
            int baStride, int alphaAt, Tensor dtBias, Tensor a, int n, int nk, int nv, int dk, int dv, float eps) {
        if (!each && USE_DELTA_CHUNKED && n >= WY_CHUNK) {
            return deltaChunked(xs, xsAt, state, stateAt, beta, alpha, baStride, alphaAt, dtBias, a,
                    n, nk, nv, dk, dv, eps);
        }
        int states = nv * dv * dk;
        boolean four = USE_DELTA4 && dk % 4 == 0 && 256 % (dk / 4) == 0;
        return Tensor.custom(!four ? DELTA : DELTA_CLUSTERED ? DELTA4 : DELTA4_SHARED, Shape.of((each ? n : 1) * states + n * nv * dv), DType.FLOAT32,
                new int[] {n, nk, nv, dk},
                new float[] {eps, (float) (1 / Math.sqrt(dv)), dv, baStride, alphaAt, xsAt, stateAt, each ? 1 : 0},
                xs, state, beta, alpha, dtBias, a);
    }

    /**
     * Each head's read RMS-normalized and gated by {@code silu(z)}: output {@code [n, nv * dv]}.
     * Inputs: the delta rule's output (reads from {@code ints[0]}), the norm's weights {@code
     * [dv]}, the projection holding {@code z} (row stride {@code ints[3]}, from {@code
     * floats[1]}).
     */
    static final Kernel GATED_NORM = Kernel.of("qwen35_gated_norm", 3, """
            shared float sh[GROUP];
            void main() {
                uint g = gid();
                uint l = gl_LocalInvocationID.x;
                uint at = uint(p.ints[0]);
                uint width = uint(p.ints[1]);
                uint dv = uint(p.ints[2]);
                uint stride = uint(p.ints[3]);
                if (dv <= GROUP && (GROUP % dv) == 0u && (width % dv) == 0u) {
                    bool live = g < p.n;
                    float val = live ? float(LOAD(p.x0, at + g)) : 0.0;
                    sh[l] = val * val;
                    barrier();
                    uint l0 = l - (l % dv);
                    float ss = 0.0;
                    if ((dv & (dv - 1u)) == 0u) {
                        uint lane = l - l0;
                        for (uint s = dv >> 1u; s > 0u; s >>= 1u) {
                            if (lane < s) {
                                sh[l] += sh[l + s];
                            }
                            barrier();
                        }
                        ss = sh[l0];
                    } else {
                        for (uint e = 0u; e < dv; e++) {
                            ss += sh[l0 + e];
                        }
                    }
                    if (live) {
                        uint t = g / width;
                        uint c = g % width;
                        uint j = c % dv;
                        float r = inversesqrt(ss / float(dv) + p.floats[0]);
                        float z = float(LOAD(p.x2, t * stride + uint(p.floats[1]) + c));
                        STORE(p.y, g, ACC(val * r * float(LOAD(p.x1, j)) * (z / (1.0 + exp(-z)))));
                    }
                    return;
                }
                if (g >= p.n) {
                    return;
                }
                uint t = g / width;
                uint c = g % width;
                uint j = c % dv;
                uint base = at + g - j;
                float ss = 0.0;
                for (uint e = 0u; e < dv; e++) {
                    float v = float(LOAD(p.x0, base + e));
                    ss += v * v;
                }
                float r = inversesqrt(ss / float(dv) + p.floats[0]);
                float z = float(LOAD(p.x2, t * stride + uint(p.floats[1]) + c));
                STORE(p.y, g, ACC(float(LOAD(p.x0, at + g)) * r * float(LOAD(p.x1, j)) * (z / (1.0 + exp(-z)))));
            }""", (in, out, ints, floats) -> {
                int at = ints[0];
                int width = ints[1];
                int dv = ints[2];
                int stride = ints[3];
                for (int g = 0; g < out.length; g++) {
                    int t = g / width;
                    int c = g % width;
                    int j = c % dv;
                    int base = at + g - j;
                    double ss = 0;
                    for (int e = 0; e < dv; e++) {
                        ss += in[0][base + e] * in[0][base + e];
                    }
                    float r = (float) (1 / Math.sqrt(ss / dv + floats[0]));
                    float z = (float) in[2][t * stride + (int) floats[1] + c];
                    out[g] = (float) in[0][at + g] * r * (float) in[1][j] * (z / (1 + (float) Math.exp(-z)));
                }
            });

    static Tensor gatedNorm(Tensor delta, int at, Tensor norm, Tensor z, int stride, int zAt, int n, int width,
            int dv, float eps) {
        return Tensor.custom(GATED_NORM, Shape.of(n, width), DType.FLOAT32, new int[] {at, width, dv, stride},
                new float[] {eps, zAt}, delta, norm, z);
    }

    // ---------------------------------------------------------------- attention

    /**
     * One part of the attention's projection as {@code [heads, n, hd]}: each head
     * RMS-normalized and rotated by NEOX rotary positions on its first {@code 2 half} values,
     * or copied as it is ({@code floats[4]} = 1). Inputs: the projection (row stride {@code
     * floats[1]}, from {@code floats[2]}, heads {@code floats[3]} apart), the norm's weights
     * {@code [hd]}, the cosines and sines {@code [n, half]}.
     */
    static final Kernel HEADS = Kernel.of("qwen35_heads", 4, """
            shared float sh[GROUP];
            float normed(uint base, uint i, float r) {
                return float(LOAD(p.x0, base + i)) * r * float(LOAD(p.x1, i));
            }
            void main() {
                uint g = gid();
                uint l = gl_LocalInvocationID.x;
                uint n = uint(p.ints[0]);
                uint hd = uint(p.ints[2]);
                uint half_ = uint(p.ints[3]);
                if (p.floats[4] == 0.0 && hd <= GROUP && (GROUP % hd) == 0u) {
                    bool live = g < p.n;
                    uint h = live ? g / (n * hd) : 0u;
                    uint t = live ? (g / hd) % n : 0u;
                    uint i = live ? g % hd : 0u;
                    uint base = t * uint(p.floats[1]) + uint(p.floats[2]) + h * uint(p.floats[3]);
                    float xval = live ? float(LOAD(p.x0, base + i)) : 0.0;
                    sh[l] = xval * xval;
                    barrier();
                    uint l0 = l - (l % hd);
                    float ss = 0.0;
                    if ((hd & (hd - 1u)) == 0u) {
                        uint lane = l - l0;
                        for (uint s = hd >> 1u; s > 0u; s >>= 1u) {
                            if (lane < s) {
                                sh[l] += sh[l + s];
                            }
                            barrier();
                        }
                        ss = sh[l0];
                    } else {
                        for (uint e = 0u; e < hd; e++) {
                            ss += sh[l0 + e];
                        }
                    }
                    float r = inversesqrt(ss / float(hd) + p.floats[0]);
                    float v = live ? xval * r * float(LOAD(p.x1, i)) : 0.0;
                    barrier();
                    sh[l] = v;
                    barrier();
                    if (live) {
                        if (i < half_) {
                            uint c = t * half_ + i;
                            v = v * float(LOAD(p.x2, c)) - sh[l + half_] * float(LOAD(p.x3, c));
                        } else if (i < 2u * half_) {
                            uint c = t * half_ + i - half_;
                            v = sh[l - half_] * float(LOAD(p.x3, c)) + v * float(LOAD(p.x2, c));
                        }
                        STORE(p.y, g, ACC(v));
                    }
                    return;
                }
                if (g >= p.n) {
                    return;
                }
                uint h = g / (n * hd);
                uint t = (g / hd) % n;
                uint i = g % hd;
                uint base = t * uint(p.floats[1]) + uint(p.floats[2]) + h * uint(p.floats[3]);
                if (p.floats[4] != 0.0) {
                    STORE(p.y, g, LOAD(p.x0, base + i));
                    return;
                }
                float ss = 0.0;
                for (uint e = 0u; e < hd; e++) {
                    float v = float(LOAD(p.x0, base + e));
                    ss += v * v;
                }
                float r = inversesqrt(ss / float(hd) + p.floats[0]);
                float v = normed(base, i, r);
                if (i < half_) {
                    uint c = t * half_ + i;
                    v = v * float(LOAD(p.x2, c)) - normed(base, i + half_, r) * float(LOAD(p.x3, c));
                } else if (i < 2u * half_) {
                    uint c = t * half_ + i - half_;
                    v = normed(base, i - half_, r) * float(LOAD(p.x3, c)) + v * float(LOAD(p.x2, c));
                }
                STORE(p.y, g, ACC(v));
            }""", (in, out, ints, floats) -> {
                int n = ints[0];
                int hd = ints[2];
                int half = ints[3];
                for (int g = 0; g < out.length; g++) {
                    int h = g / (n * hd);
                    int t = (g / hd) % n;
                    int i = g % hd;
                    int base = t * (int) floats[1] + (int) floats[2] + h * (int) floats[3];
                    if (floats[4] != 0) {
                        out[g] = in[0][base + i];
                        continue;
                    }
                    double ss = 0;
                    for (int e = 0; e < hd; e++) {
                        ss += in[0][base + e] * in[0][base + e];
                    }
                    float r = (float) (1 / Math.sqrt(ss / hd + floats[0]));
                    float v = (float) in[0][base + i] * r * (float) in[1][i];
                    if (i < half) {
                        int c = t * half + i;
                        float o = (float) in[0][base + i + half] * r * (float) in[1][i + half];
                        v = v * (float) in[2][c] - o * (float) in[3][c];
                    } else if (i < 2 * half) {
                        int c = t * half + i - half;
                        float o = (float) in[0][base + i - half] * r * (float) in[1][i - half];
                        v = o * (float) in[3][c] + v * (float) in[2][c];
                    }
                    out[g] = v;
                }
            });

    static Tensor heads(Tensor src, int stride, int at, int headStride, Tensor norm, Tensor cos, Tensor sin, int n,
            int heads, int hd, int half, float eps, boolean plain) {
        return Tensor.custom(HEADS, Shape.of(1, heads, n, hd), DType.FLOAT32, new int[] {n, heads, hd, half},
                new float[] {eps, stride, at, headStride, plain ? 1 : 0}, src, norm, cos, sin);
    }

    /**
     * Attention's output {@code [1, heads, n, hd]} as rows {@code [n, heads * hd]}, each value
     * gated by the sigmoid of its gate: the second half of each head's {@code 2 hd} values in
     * the query projection (row stride {@code ints[3]}, from {@code floats[0]}).
     */
    static final Kernel GATE = Kernel.of("qwen35_gate", 2, """
            void main() {
                uint g = gid();
                if (g >= p.n) {
                    return;
                }
                uint n = uint(p.ints[0]);
                uint heads = uint(p.ints[1]);
                uint hd = uint(p.ints[2]);
                uint t = g / (heads * hd);
                uint h = (g / hd) % heads;
                uint i = g % hd;
                float gate = float(LOAD(p.x1, t * uint(p.ints[3]) + uint(p.floats[0]) + h * 2u * hd + hd + i));
                STORE(p.y, g, ACC(float(LOAD(p.x0, (h * n + t) * hd + i)) / (1.0 + exp(-gate))));
            }""", (in, out, ints, floats) -> {
                int n = ints[0];
                int heads = ints[1];
                int hd = ints[2];
                for (int g = 0; g < out.length; g++) {
                    int t = g / (heads * hd);
                    int h = (g / hd) % heads;
                    int i = g % hd;
                    float gate = (float) in[1][t * ints[3] + (int) floats[0] + h * 2 * hd + hd + i];
                    out[g] = (float) in[0][(h * n + t) * hd + i] / (1 + (float) Math.exp(-gate));
                }
            });

    static Tensor gate(Tensor attention, Tensor qg, int stride, int at, int n, int heads, int hd) {
        return Tensor.custom(GATE, Shape.of(n, heads * hd), DType.FLOAT32, new int[] {n, heads, hd, stride},
                new float[] {at}, attention, qg);
    }

    /**
     * Softmax + top-k MoE routing on the device: from router logits {@code [n, e]} produces
     * {@code [2, n * k]} where row 0 holds the chosen expert indices (as exact integers in float)
     * and row 1 holds their renormalized (and optionally scaled) weights. Supports up to 1024 experts.
     */
    static final Kernel MOE_ROUTE = Kernel.of("qwen35_moe_route", 1, """
            shared float probs[1024];
            shared float redVal[GROUP];
            shared uint redIdx[GROUP];
            shared uint topIdx[32];
            shared float topProb[32];
            void main() {
                uint l = gl_LocalInvocationID.x;
                uint group = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
                uint groups = gl_NumWorkGroups.x * gl_NumWorkGroups.y;
                uint n = uint(p.ints[0]);
                uint e = uint(p.ints[1]);
                uint k = uint(p.ints[2]);
                float scale = p.floats[0];
                for (uint t = group; t < n; t += groups) {
                    float mx = -3.402823466e38;
                    for (uint x = l; x < e; x += GROUP) {
                        mx = max(mx, float(LOAD(p.x0, t * e + x)));
                    }
                    redVal[l] = mx;
                    barrier();
                    for (uint s = GROUP / 2u; s > 0u; s >>= 1u) {
                        if (l < s) {
                            redVal[l] = max(redVal[l], redVal[l + s]);
                        }
                        barrier();
                    }
                    mx = redVal[0];
                    float sum = 0.0;
                    for (uint x = l; x < e; x += GROUP) {
                        float v = exp(float(LOAD(p.x0, t * e + x)) - mx);
                        probs[x] = v;
                        sum += v;
                    }
                    redVal[l] = sum;
                    barrier();
                    for (uint s = GROUP / 2u; s > 0u; s >>= 1u) {
                        if (l < s) {
                            redVal[l] += redVal[l + s];
                        }
                        barrier();
                    }
                    sum = redVal[0];
                    for (uint j = 0u; j < k; j++) {
                        float bv = -1.0;
                        uint bi = 0xFFFFFFFFu;
                        for (uint x = l; x < e; x += GROUP) {
                            float v = probs[x];
                            if (v > bv || (v == bv && x < bi)) {
                                bv = v;
                                bi = x;
                            }
                        }
                        redVal[l] = bv;
                        redIdx[l] = bi;
                        barrier();
                        for (uint s = GROUP / 2u; s > 0u; s >>= 1u) {
                            if (l < s) {
                                float rv = redVal[l + s];
                                uint ri = redIdx[l + s];
                                if (rv > redVal[l] || (rv == redVal[l] && ri < redIdx[l])) {
                                    redVal[l] = rv;
                                    redIdx[l] = ri;
                                }
                            }
                            barrier();
                        }
                        if (l == 0u) {
                            uint best = redIdx[0];
                            topIdx[j] = best;
                            topProb[j] = redVal[0];
                            probs[best] = -1.0;
                        }
                        barrier();
                    }
                    if (l == 0u) {
                        float chosen = 0.0;
                        for (uint j = 0u; j < k; j++) {
                            chosen += topProb[j] / sum;
                        }
                        chosen = max(chosen, 6.103515625e-5);
                        float inv = (scale != 0.0 ? scale : 1.0) / (sum * chosen);
                        for (uint j = 0u; j < k; j++) {
                            STORE(p.y, t * k + j, ACC(float(topIdx[j])));
                            STORE(p.y, n * k + t * k + j, ACC(topProb[j] * inv));
                        }
                    }
                    barrier();
                }
            }""", (in, out, ints, floats) -> {
                int n = ints[0];
                int e = ints[1];
                int k = ints[2];
                float scale = floats[0];
                float[] p = new float[e];
                boolean[] taken = new boolean[e];
                int[] top = new int[k];
                for (int t = 0; t < n; t++) {
                    float max = Float.NEGATIVE_INFINITY;
                    for (int x = 0; x < e; x++) {
                        max = Math.max(max, (float) in[0][t * e + x]);
                    }
                    float sum = 0;
                    for (int x = 0; x < e; x++) {
                        float v = (float) Math.exp((float) in[0][t * e + x] - max);
                        p[x] = v;
                        sum += v;
                        taken[x] = false;
                    }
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
                        out[t * k + j] = top[j];
                        out[n * k + t * k + j] = p[top[j]] * inv;
                    }
                }
            });

    static Tensor moeRoute(Tensor logits, int n, int e, int k, float scale) {
        return Tensor.custom(MOE_ROUTE, Shape.of(2, n * k), DType.FLOAT32, new int[] {n, e, k},
                new float[] {scale}, logits);
    }

    /**
     * Weighted sum of {@code k} expert outputs {@code [n * k, d]} using weights from row 1 of
     * {@code routed} ({@code [2, n * k]}), optionally adding {@code sharedOut} ({@code [n, d]}).
     */
    static final Kernel MOE_COMBINE = Kernel.of("qwen35_moe_combine", 3, """
            void main() {
                uint g = gid();
                if (g >= p.n) {
                    return;
                }
                uint n = uint(p.ints[0]);
                uint k = uint(p.ints[1]);
                uint d = uint(p.ints[2]);
                uint hasShared = uint(p.ints[3]);
                uint t = g / d;
                uint c = g % d;
                float acc = hasShared != 0u ? float(LOAD(p.x2, g)) : 0.0;
                uint wBase = n * k + t * k;
                uint yBase = t * k * d + c;
                for (uint j = 0u; j < k; j++) {
                    acc = fma(float(LOAD(p.x1, wBase + j)), float(LOAD(p.x0, yBase + j * d)), acc);
                }
                STORE(p.y, g, ACC(acc));
            }""", (in, out, ints, floats) -> {
                int n = ints[0];
                int k = ints[1];
                int d = ints[2];
                boolean hasShared = ints[3] != 0;
                for (int g = 0; g < out.length; g++) {
                    int t = g / d;
                    int c = g % d;
                    float acc = hasShared ? (float) in[2][g] : 0f;
                    int wBase = n * k + t * k;
                    int yBase = t * k * d + c;
                    for (int j = 0; j < k; j++) {
                        acc += (float) in[1][wBase + j] * (float) in[0][yBase + j * d];
                    }
                    out[g] = acc;
                }
            });

    static Tensor moeCombine(Tensor ye, Tensor routed, Tensor sharedOut, int n, int k, int d) {
        return Tensor.custom(MOE_COMBINE, Shape.of(n, d), DType.FLOAT32,
                new int[] {n, k, d, sharedOut != null ? 1 : 0}, new float[0],
                ye, routed, sharedOut != null ? sharedOut : ye);
    }
}
