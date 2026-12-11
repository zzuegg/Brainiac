package io.github.zzuegg.brainiac.backend.vulkan;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import io.github.zzuegg.brainiac.autograd.Decompositions;
import io.github.zzuegg.brainiac.autograd.OptimalTransport;
import io.github.zzuegg.brainiac.autograd.Transforms;
import io.github.zzuegg.brainiac.autograd.Var;
import io.github.zzuegg.brainiac.tensor.DType;
import io.github.zzuegg.brainiac.tensor.Device;
import io.github.zzuegg.brainiac.tensor.Linalg;
import io.github.zzuegg.brainiac.tensor.Shape;
import io.github.zzuegg.brainiac.tensor.Special;
import io.github.zzuegg.brainiac.tensor.Tensor;

import java.util.List;
import java.util.Optional;
import java.util.SplittableRandom;
import java.util.function.Function;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/** The recent core additions give the CPU's results on a Vulkan device and keep their values there. */
class CoreAdditionsTest {

    private static Device gpu;
    private static final Device CPU = Device.cpu();

    @BeforeAll
    static void findDevice() {
        Optional<Device> found = Device.available().stream().filter(d -> d.name().startsWith("vulkan")).findFirst();
        assumeTrue(found.isPresent(), "no Vulkan device");
        gpu = found.get();
    }

    private static void same(Function<Device, Tensor> f, float tol) {
        Tensor want = f.apply(CPU);
        Tensor got = f.apply(gpu);
        assertEquals(gpu, got.device());
        assertEquals(want.shape(), got.shape());
        float[] w = want.toArray();
        float[] g = got.to(CPU).toArray();
        for (int i = 0; i < w.length; i++) {
            assertEquals(w[i], g[i], tol * Math.max(1, Math.abs(w[i])), "[" + i + "]");
        }
    }

    private static Tensor random(Device d, long seed, int... dims) {
        return Tensor.uniform(Shape.of(dims), -2, 2, new SplittableRandom(seed)).to(d);
    }

    @Test
    void tensorAdditions() {
        same(d -> Special.lgamma(random(d, 1, 8).abs().add(0.1f)), 1e-5f);
        same(d -> Special.digamma(random(d, 2, 8).abs().add(0.1f)), 1e-5f);
        same(d -> Special.erfc(random(d, 3, 8)), 1e-6f);
        same(d -> random(d, 4, 3, 4).maximum(0f).minimum(1f), 0);
        same(d -> random(d, 5, 2, 3, 4).reshape(-1, 4), 0);
        same(d -> Linalg.slogdet(random(d, 6, 2, 3, 3))[1], 1e-5f);
        same(d -> Linalg.squaredDistances(random(d, 14, 2, 5, 3), random(d, 15, 2, 4, 3)), 1e-5f);
        same(d -> Linalg.nearestNeighbours(random(d, 16, 6, 3), random(d, 17, 9, 3), 3)[1], 0);
        Tensor cost = random(gpu, 7, 4, 5);
        assertArrayEquals(Linalg.linearAssignment(cost.to(CPU)), Linalg.linearAssignment(cost));
    }

    @Test
    void varAdditions() {
        same(d -> Var.of(random(d, 8, 3, 4, 2)).softmax(1).value(), 1e-5f);
        same(d -> Var.of(random(d, 9, 3, 4)).normalize(0, 1e-5f).value(), 1e-4f);
        same(d -> Var.of(random(d, 10, 6)).asinh().value(), 1e-5f);
        same(d -> Var.of(random(d, 11, 2, 3)).rot90(1, 0, 1).value(), 0);
        same(d -> Transforms.vjp(xs -> xs.get(0).lgamma(), List.of(random(d, 12, 5).abs().add(0.5f)),
                Tensor.full(Shape.of(5), 1f, DType.FLOAT32, d)).gradients().get(0), 1e-5f);
        // gradient hooks fire on the device's gradient
        same(d -> {
            Var x = Var.param(random(d, 13, 4));
            Tensor[] seen = new Tensor[1];
            Var y = x.mul(x).onGradient(g -> {
                seen[0] = g;
                return g.mul(2f);
            });
            y.sum().backward();
            assertEquals(d, seen[0].device());
            return x.grad();
        }, 1e-6f);
        // integer tensors stay on the CPU and say so
        Tensor ids = Tensor.of(Shape.of(2), new long[] {1, 2}, DType.INT64, CPU);
        assertThrows(UnsupportedOperationException.class, () -> ids.to(gpu));
        assertArrayEquals(new float[] {1, 2}, ids.to(DType.FLOAT32).to(gpu).to(CPU).toArray());
    }

    @Test
    void matrixAndStatisticsOps() {
        same(d -> Var.of(random(d, 20, 2, 3, 4)).tril(0).value(), 0);
        same(d -> Var.of(random(d, 21, 3, 3)).triu(-1).value(), 0);
        same(d -> Var.of(random(d, 22, 2, 3, 3)).trace().value(), 1e-6f);
        same(d -> Var.of(random(d, 23, 4, 3)).cross(Var.of(random(d, 24, 4, 3)), 1).value(), 1e-6f);
        same(d -> Var.of(random(d, 25, 2, 3)).kron(Var.of(random(d, 26, 3, 2))).value(), 1e-6f);
        same(d -> Var.of(random(d, 27, 6)).logaddexp(Var.of(random(d, 28, 6))).value(), 1e-6f);
        same(d -> Var.of(random(d, 29, 6).abs()).xlogy(Var.of(random(d, 30, 6).abs().add(0.1f))).value(), 1e-5f);
        same(d -> Var.of(random(d, 31, 3, 7)).quantile(0.3, 1, false).value(), 1e-6f);
        same(d -> Transforms.vjp(xs -> xs.get(0).median(0, false), List.of(random(d, 32, 4, 3)),
                Tensor.full(Shape.of(3), 1f, DType.FLOAT32, d)).gradients().get(0), 1e-6f);
    }

    @Test
    void activationsLossesFft2AndSteps() {
        same(d -> Var.of(random(d, 40, 8)).silu().value(), 1e-5f);
        same(d -> Var.of(random(d, 41, 8)).gelu().value(), 1e-5f);
        same(d -> Var.of(random(d, 42, 8)).mish().value(), 1e-5f);
        same(d -> Var.of(random(d, 43, 2, 4, 3, 2)).fft2(false).value(), 1e-4f);
        same(d -> io.github.zzuegg.brainiac.nn.Loss.focalFromLogits(2).compute(Var.of(random(d, 44, 3, 4)),
                Tensor.of(Shape.of(3), new float[] {0, 3, 1}, d)).value(), 1e-5f);
        same(d -> io.github.zzuegg.brainiac.nn.Loss.generalizedCrossEntropy(0.7f).compute(Var.of(random(d, 45, 3, 4)),
                Tensor.of(Shape.of(3), new float[] {2, 1, 0}, d)).value(), 1e-5f);
        same(d -> {
            io.github.zzuegg.brainiac.nn.Recurrent lstm = (io.github.zzuegg.brainiac.nn.Recurrent)
                    io.github.zzuegg.brainiac.nn.Recurrent.lstm(4).create(Shape.of(3, 2), new SplittableRandom(46));
            lstm.parameters().forEach(p -> p.assign(p.value().to(d)));
            return lstm.step(Var.of(random(d, 47, 2, 2)), lstm.initialState(2)).h().value();
        }, 1e-5f);
    }

    @Test
    void sinkhornPlansAndGradients() {
        Function<Device, Var> points = d -> Var.param(random(d, 30, 4, 2));
        Function<Device, Var> cost = d -> OptimalTransport.squaredDistances(Var.of(random(d, 31, 4, 2)), Var.of(random(d, 32, 5, 2)));
        same(d -> OptimalTransport.sinkhorn(cost.apply(d), Tensor.of(0.25f, 0.25f, 0.25f, 0.25f).to(d),
                Tensor.of(0.2f, 0.2f, 0.2f, 0.2f, 0.2f).to(d), 0.5f, 20).value(), 1e-4f);
        same(d -> {
            Var x = points.apply(d);
            OptimalTransport.sinkhornCost(OptimalTransport.squaredDistances(x, Var.of(random(d, 33, 3, 2))),
                    Tensor.of(0.25f, 0.25f, 0.25f, 0.25f).to(d), Tensor.of(0.5f, 0.25f, 0.25f).to(d), 0.5f, 20)
                    .backward();
            return x.grad();
        }, 1e-3f);
    }

    @Test
    void decompositionGradients() {
        same(d -> {
            Var a = Var.param(random(d, 40, 4, 3));
            Var[] u = Decompositions.svd(a);
            u[0].mul(u[0]).mul(random(d, 41, 4, 3)).sum().add(u[1].sum()).backward();
            return a.grad();
        }, 1e-4f);
        same(d -> {
            Var a = Var.param(random(d, 42, 3, 3));
            Var[] e = Decompositions.eigh(a);
            e[1].mul(e[1]).mul(random(d, 43, 3, 3)).sum().add(e[0].sum()).backward();
            return a.grad();
        }, 1e-4f);
    }

    @Test
    void gpuRegressionsSoftsignF64AddRmsNormAndSinkAttention() {
        // FLOAT64 SOFTSIGN requires activation_f64_15.spv (16 variants, not 15)
        Tensor x64 = Tensor.of(Shape.of(4), new double[] {-2.5, -0.5, 0.5, 3.0}, DType.FLOAT64, CPU);
        double[] wantSoftsign = x64.activation(io.github.zzuegg.brainiac.tensor.spi.ActivationOp.SOFTSIGN, 0)
                .toDoubleArray();
        double[] gotSoftsign = x64.to(gpu).activation(io.github.zzuegg.brainiac.tensor.spi.ActivationOp.SOFTSIGN, 0)
                .toDoubleArray();
        assertArrayEquals(wantSoftsign, gotSoftsign, 1e-12);

        // Multi-write addRmsNorm followed immediately by GPU reads of BOTH outputs (tests hazard tracking)
        same(d -> {
            Tensor a = random(d, 60, 4, 32);
            Tensor b = random(d, 61, 4, 32);
            Tensor w = random(d, 62, 32);
            if (a.hasRmsNorm()) {
                Tensor[] both = a.addRmsNorm(b, w, 1e-5f);
                return both[0].mul(0.5f).add(both[1]);
            }
            Tensor sum = a.add(b);
            Tensor norm = sum.div(sum.square().mean(-1, true).add(1e-5f).sqrt()).mul(w);
            return sum.mul(0.5f).add(norm);
        }, 1e-4f);

        // Fused inference sinkAttention on Vulkan matches CPU reference (with and without bias, GQA)
        same(d -> {
            Tensor q = random(d, 70, 2, 4, 7, 16);
            Tensor k = random(d, 71, 2, 2, 9, 16);
            Tensor v = random(d, 72, 2, 2, 9, 16);
            Tensor sinks = random(d, 73, 4);
            Tensor mask = io.github.zzuegg.brainiac.nn.Functional.causalMask(7, 9, d);
            return io.github.zzuegg.brainiac.nn.Functional.sinkAttention(
                    Var.of(q), Var.of(k), Var.of(v), mask, 0.25f, Var.of(sinks)).value();
        }, 1e-4f);
        same(d -> {
            Tensor q = random(d, 74, 1, 4, 5, 16);
            Tensor k = random(d, 75, 1, 2, 5, 16);
            Tensor v = random(d, 76, 1, 2, 5, 16);
            Tensor sinks = random(d, 77, 4);
            return io.github.zzuegg.brainiac.nn.Functional.sinkAttention(
                    Var.of(q), Var.of(k), Var.of(v), null, 0.25f, Var.of(sinks)).value();
        }, 1e-4f);

        // Zero-dimension guards do not divide by zero on VulkanBackend
        VulkanBackend vk = VulkanBackend.loaded().orElseThrow();
        VkStorage buf = (VkStorage) vk.allocate(16, DType.FLOAT32);
        VkStorage w = (VkStorage) vk.upload(new double[16], DType.FLOAT32);
        vk.rmsNorm(buf, w, 0, 16, 1e-5f, buf);
        vk.addRmsNorm(buf, buf, w, 0, 16, 1e-5f, buf, buf);
        // Host cache on an uploaded index storage is invalidated after GPU write
        VkStorage idx = (VkStorage) vk.upload(new double[] {0, 1}, DType.FLOAT32);
        VkStorage delta = (VkStorage) vk.upload(new double[] {1, 1}, DType.FLOAT32);
        vk.binary(io.github.zzuegg.brainiac.tensor.spi.BinaryOp.ADD, idx, new long[] {1}, delta, new long[] {1},
                new int[] {2}, idx);
        assertArrayEquals(new float[] {1, 2}, vk.download(idx), 1e-6f);
        assertEquals(null, idx.host);
        buf.release();
        w.release();
        idx.release();
        delta.release();
    }

    @Test
    void tiledAndSplitLatentAttentionMatchCpu() {
        // Exercise attention_tile.comp activeRows branches (<=4, <=8, >8) and Q8 scale staging
        for (int group : new int[] {4, 7, 8, 16}) {
            int heads = group * 2;
            int kvHeads = 2;
            float scale = 1f / (float) Math.sqrt(64);
            // Single-token decode (count == group) with long key cache -> flash decoding + activeRows
            same(d -> Tensor.attention(random(d, 80 + group, 1, heads, 1, 64),
                    random(d, 90 + group, 1, kvHeads, 300, 64),
                    random(d, 100 + group, 1, kvHeads, 300, 64), scale, true)[0], 1e-3f);
            // Causal prefill crossing multiple 16-row tiles
            same(d -> Tensor.attention(random(d, 110 + group, 1, heads, 9, 64),
                    random(d, 120 + group, 1, kvHeads, 140, 64),
                    random(d, 130 + group, 1, kvHeads, 140, 64), scale, true)[0], 1e-3f);
        }
        // Exercise Q8 quantized tiled attention (attention_tile_q8) with activeRows <= 4 and > 8
        for (int heads : new int[] {4, 12}) {
            float scale = 1f / (float) Math.sqrt(64);
            Tensor qCpu = random(CPU, 150 + heads, 1, heads, 1, 64);
            Tensor kCpu = random(CPU, 160 + heads, 1, 1, 200, 64);
            Tensor vCpu = random(CPU, 170 + heads, 1, 1, 200, 64);
            Tensor kqGpu = Tensor.quantizedRows(Shape.of(1, 1, 256, 64), DType.FLOAT32, gpu);
            Tensor vqGpu = Tensor.quantizedRows(Shape.of(1, 1, 256, 64), DType.FLOAT32, gpu);
            kqGpu.write(2, 0, kCpu.to(gpu));
            vqGpu.write(2, 0, vCpu.to(gpu));
            Tensor want = Tensor.attention(qCpu, kCpu, vCpu, scale, true)[0];
            Tensor got = Tensor.attention(qCpu.to(gpu), kqGpu, vqGpu, scale, true, 200)[0];
            float[] w = want.toArray();
            float[] g = got.to(CPU).toArray();
            for (int i = 0; i < w.length; i++) {
                assertEquals(w[i], g[i], 0.05f * Math.max(1, Math.abs(w[i])), "q8[" + i + "]");
            }
        }
        // Exercise latent_attention_split (dc = 288 > GROUP=256 so both o0 and o1 are combined across parts)
        int tk = 1024;
        float scale = 1f / (float) Math.sqrt(288 + 64);
        same(d -> Tensor.latentAttention(random(d, 201, 1, 4, 1, 288), random(d, 202, 1, 4, 1, 64),
                random(d, 203, 1, 1, tk, 288), random(d, 204, 1, 1, tk, 64),
                Tensor.zeros(Shape.of(1, 1, 1, tk), DType.FLOAT32, d), scale), 1e-3f);
    }

    @Test
    void q4AttentionBlockPruningAndMagicPackedMatmul() {
        // 1. 4-bit quantized rows (quantize_rows_q4, unpack_rows_q4, attention_tile_q4)
        for (int heads : new int[] {4, 12}) {
            float scale = 1f / (float) Math.sqrt(64);
            Tensor qCpu = random(CPU, 210 + heads, 1, heads, 1, 64);
            Tensor kCpu = random(CPU, 220 + heads, 1, 1, 192, 64);
            Tensor vCpu = random(CPU, 230 + heads, 1, 1, 192, 64);
            Tensor kqGpu = Tensor.quantizedRows(Shape.of(1, 1, 256, 64), DType.FLOAT32, gpu, 4);
            Tensor vqGpu = Tensor.quantizedRows(Shape.of(1, 1, 256, 64), DType.FLOAT32, gpu, 4);
            kqGpu.write(2, 0, kCpu.to(gpu));
            vqGpu.write(2, 0, vCpu.to(gpu));
            // Verify Q4 unpack on GPU matches CPU QuantizedRows(bits=4)
            Tensor kqCpu = Tensor.quantizedRows(Shape.of(1, 1, 256, 64), DType.FLOAT32, CPU, 4);
            kqCpu.write(2, 0, kCpu);
            assertArrayEquals(kqCpu.slice(2, 0, 192).toArray(), kqGpu.slice(2, 0, 192).to(CPU).toArray(), 1e-4f);
            // Verify attention_tile_q4 matches dequantized reference exactly
            Tensor vqCpu = Tensor.quantizedRows(Shape.of(1, 1, 256, 64), DType.FLOAT32, CPU, 4);
            vqCpu.write(2, 0, vCpu);
            Tensor kRef = Tensor.of(Shape.of(1, 1, 192, 64), kqCpu.slice(2, 0, 192).toArray());
            Tensor vRef = Tensor.of(Shape.of(1, 1, 192, 64), vqCpu.slice(2, 0, 192).toArray());
            Tensor want = Tensor.attention(qCpu, kRef, vRef, scale, true)[0];
            Tensor got = Tensor.attention(qCpu.to(gpu), kqGpu, vqGpu, scale, true, 192)[0];
            assertArrayEquals(want.toArray(), got.to(CPU).toArray(), 1e-3f, "q4 attention heads=" + heads);
            kqGpu.release();
            vqGpu.release();
        }

        // 2. Exact upper-bound block pruning (tk = 640 >= PRUNE_MIN_KEYS = 512) with peaked keys & incremental append
        int tk = 640;
        int cap = 704;
        int dk = 64;
        float scale = 1f / (float) Math.sqrt(dk);
        float[] qArr = new float[4 * dk];
        float[] kArr = new float[tk * dk];
        float[] vArr = new float[tk * dk];
        java.util.Random rng = new java.util.Random(303);
        for (int i = 0; i < qArr.length; i++) {
            qArr[i] = 2.0f;
        }
        // Block 0 (keys 0..63): strongly aligned with q -> huge positive dot product (~+256 * scale = +32)
        // Blocks 1..9 (keys 64..639): opposite sign -> huge negative upper bound -> pruned!
        for (int j = 0; j < tk; j++) {
            float sign = j < 64 ? 2.0f : -1.5f;
            for (int d = 0; d < dk; d++) {
                kArr[j * dk + d] = sign + (float) (rng.nextGaussian() * 0.1);
                vArr[j * dk + d] = (float) rng.nextGaussian();
            }
        }
        Tensor qT = Tensor.of(Shape.of(1, 4, 1, dk), qArr);
        Tensor kT = Tensor.of(Shape.of(1, 1, tk, dk), kArr);
        Tensor vT = Tensor.of(Shape.of(1, 1, tk, dk), vArr);
        for (int bits : new int[] {8, 4}) {
            Tensor kGpu = Tensor.quantizedRows(Shape.of(1, 1, cap, dk), DType.FLOAT32, gpu, bits);
            Tensor vGpu = Tensor.quantizedRows(Shape.of(1, 1, cap, dk), DType.FLOAT32, gpu, bits);
            // Write first 576 keys, run attention (builds bounds for blocks 0..8), then append last 64 (dirty block 9)
            kGpu.write(2, 0, kT.slice(2, 0, 576).to(gpu));
            vGpu.write(2, 0, vT.slice(2, 0, 576).to(gpu));
            Tensor.attention(qT.to(gpu), kGpu, vGpu, scale, true, 576)[0].to(CPU);
            kGpu.write(2, 576, kT.slice(2, 576, tk).to(gpu));
            vGpu.write(2, 576, vT.slice(2, 576, tk).to(gpu));
            Tensor got = Tensor.attention(qT.to(gpu), kGpu, vGpu, scale, true, tk)[0];

            Tensor kCpu = Tensor.quantizedRows(Shape.of(1, 1, tk, dk), DType.FLOAT32, CPU, bits);
            Tensor vCpu = Tensor.quantizedRows(Shape.of(1, 1, tk, dk), DType.FLOAT32, CPU, bits);
            kCpu.write(2, 0, kT);
            vCpu.write(2, 0, vT);
            Tensor want = Tensor.attention(qT, Tensor.of(Shape.of(1, 1, tk, dk), kCpu.toArray()),
                    Tensor.of(Shape.of(1, 1, tk, dk), vCpu.toArray()), scale, true)[0];
            assertArrayEquals(want.toArray(), got.to(CPU).toArray(), 1e-3f, "pruned q" + bits);
            kGpu.release();
            vGpu.release();
        }

        // 3. Magic-float 4-bit packed matmul (matmul_packed.comp & matmul_packed_wide.comp)
        Tensor wCpu = random(CPU, 401, 128, 96).quantized(4, 32);
        Tensor wGpu = wCpu.to(gpu);
        for (int m : new int[] {1, 8, 24}) {
            Tensor xCpu = random(CPU, 410 + m, m, 128);
            Tensor want = xCpu.matmul(wCpu);
            Tensor got = xCpu.to(gpu).matmul(wGpu);
            // m=24 may dispatch float16 cooperative matrices (matmul_coop_packedh*) when coopRows <= 24
            float tol = m <= 8 ? 1e-3f : 5e-2f;
            assertArrayEquals(want.toArray(), got.to(CPU).toArray(), tol, "q4 packed matmul m=" + m);
        }
        wGpu.release();
    }
}
