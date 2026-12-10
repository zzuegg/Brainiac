package io.github.zzuegg.brainiac.backend.vulkan;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import io.github.zzuegg.brainiac.autograd.Var;
import io.github.zzuegg.brainiac.nn.Activation;
import io.github.zzuegg.brainiac.nn.Conv;
import io.github.zzuegg.brainiac.nn.Loss;
import io.github.zzuegg.brainiac.nn.Model;
import io.github.zzuegg.brainiac.nn.Padding;
import io.github.zzuegg.brainiac.tensor.ConvGeometry;
import io.github.zzuegg.brainiac.tensor.DType;
import io.github.zzuegg.brainiac.tensor.Device;
import io.github.zzuegg.brainiac.tensor.Shape;
import io.github.zzuegg.brainiac.tensor.Tensor;
import io.github.zzuegg.brainiac.tensor.spi.ActivationOp;
import io.github.zzuegg.brainiac.tensor.spi.PackedMatrix;

import java.util.List;
import java.util.Optional;
import java.util.SplittableRandom;
import java.util.function.UnaryOperator;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

/**
 * Runs every operation on the Vulkan device and on the CPU and compares. Skipped when no
 * Vulkan driver is installed.
 */
class VulkanBackendTest {

    private static Device gpu;
    private static final Device CPU = Device.cpu();

    @BeforeAll
    static void findDevice() {
        Optional<Device> found = Device.available().stream().filter(d -> d.name().startsWith("vulkan")).findFirst();
        if (found.isEmpty()) {
            System.out.println("no Vulkan device, skipping: " + new VulkanBackend().status());
        }
        assumeTrue(found.isPresent(), "no Vulkan device");
        gpu = found.get();
        System.out.println("testing on " + gpu);
    }

    private static Tensor random(long seed, int... dims) {
        return Tensor.uniform(Shape.of(dims), -1, 1, new SplittableRandom(seed));
    }

    private static double tolerance(DType type) {
        return switch (type) {
            case FLOAT64 -> 1e-6;   // the CPU's erf is an approximation good to 1.5e-7
            case FLOAT32 -> 2e-5;
            case FLOAT16 -> 2e-2;
            case BFLOAT16 -> 8e-2;
            default -> 0;
        };
    }

    /** Runs an operation on the CPU and on the device in the given type and compares. */
    private static void same(DType type, String what, UnaryOperator<Tensor> op, Tensor input) {
        Tensor expected = op.apply(input.to(type));
        Tensor actual = op.apply(input.to(type).to(gpu));
        assertEquals(gpu, actual.device(), what);
        assertEquals(expected.shape(), actual.shape(), what);
        assertEquals(expected.dtype(), actual.dtype(), what);
        double[] e = expected.toDoubleArray();
        double[] a = actual.toDoubleArray();
        double scale = 1;
        for (double v : e) {
            scale = Math.max(scale, Math.abs(v));
        }
        for (int i = 0; i < e.length; i++) {
            assertEquals(e[i], a[i], tolerance(type) * scale, what + " at " + i);
        }
    }

    private static boolean supported(DType type) {
        try {
            Tensor.zeros(Shape.of(1), type, gpu).add(1).toArray();
            return true;
        } catch (UnsupportedOperationException e) {
            return false;
        }
    }

    @ParameterizedTest
    @EnumSource(value = DType.class, names = {"FLOAT32", "FLOAT64", "FLOAT16", "BFLOAT16"})
    void everyOperationMatchesTheCpu(DType type) {
        assumeTrue(supported(type), type + " not supported by " + gpu);
        Tensor x = random(1, 5, 7);
        Tensor y = random(2, 5, 7);
        UnaryOperator<Tensor> onDevice = t -> t.to(type);
        same(type, "add", t -> t.add(onDevice.apply(y).to(t.device())), x);
        same(type, "row broadcast", t -> t.mul(onDevice.apply(y.slice(0, 0, 1)).to(t.device())), x);
        same(type, "column broadcast", t -> t.sub(onDevice.apply(y.slice(1, 0, 1)).to(t.device())), x);
        same(type, "scalar", t -> t.mul(3).add(1).div(2).sub(0.5f), x);
        same(type, "pow", t -> t.abs().pow(1.5f), x);
        same(type, "compare", t -> t.maximum(t.neg()).add(t.minimum(t.square())).add(t.greater(t.square())), x);
        same(type, "unary", t -> t.exp().add(t.tanh()).add(t.sigmoid()).add(t.square().add(1).log())
                .add(t.erf()).add(t.softplus()).add(t.abs().sqrt()).add(t.relu()).add(t.sign()).add(t.step()).add(t.mul(4).round()), x);
        same(type, "trigonometric", t -> t.mul(3).sin().add(t.mul(2).cos()), x);
        for (ActivationOp op : ActivationOp.values()) {
            same(type, op.name(), t -> t.activation(op, 0.1f), x);
            same(type, op + " backward", t -> t.activationBackward(op, 0.1f, t.square()), x);
        }
        same(type, "fill", t -> Tensor.full(Shape.of(3), 2.5f, type, t.device()), x);
        same(type, "zeros", t -> Tensor.zeros(Shape.of(4), type, t.device()).add(t.sum()), x);
        same(type, "reductions", t -> Tensor.concat(1, t.sum(1, true), t.mean(1, true), t.max(1, true),
                t.min(1, true)), x);
        same(type, "reduce axis 0", t -> t.sum(0).add(t.max(0, false)), x);
        same(type, "argmax", t -> t.argmax(1).add(t.argmax(0).sum()), x);
        same(type, "slice, permute, concat", t -> Tensor.concat(0, t.transpose(), t.slice(1, 2, 7).transpose()), x);
        same(type, "permute 3d", t -> t.reshape(5, 7, 1).permute(2, 0, 1).reshape(7, 5).add(0), x);
        same(type, "gather", t -> t.gather(1, Tensor.of(6, 0, 6, 3).to(t.device())), x);
        same(type, "scatterAdd", t -> t.scatterAdd(1, Tensor.of(1, 1, 0, 3, 3, 3, 8).to(t.device()), 9), x);
        same(type, "matmul", t -> t.matmul(t.transpose()), x);
        same(type, "batched matmul", t -> t.reshape(1, 5, 7).expand(Shape.of(3, 5, 7)).mul(2)
                .matmul(t.transpose().reshape(1, 7, 5).expand(Shape.of(3, 7, 5)).add(0)), x);
        ConvGeometry g = ConvGeometry.sliding(1, 5, new int[] {7}, new int[] {3}, new int[] {2}, new int[] {1},
                new int[] {1}, new int[] {1}, false);
        same(type, "im2col", t -> t.reshape(1, 5, 7).im2col(g, 0.5f), x);
        same(type, "col2im", t -> t.reshape(1, 5, 7).im2col(g, 0).col2im(g), x);
        same(type, "convert", t -> t.to(DType.FLOAT32).to(type).add(t), x);
    }

    @ParameterizedTest
    @EnumSource(value = DType.class, names = {"FLOAT32", "FLOAT64", "FLOAT16", "BFLOAT16"})
    void customKernelsMatchTheirJavaVersion(DType type) {
        assumeTrue(supported(type), type + " not supported by " + gpu);
        io.github.zzuegg.brainiac.tensor.Kernel k = io.github.zzuegg.brainiac.tensor.Kernel.of("mix", 2, """
                ACC twice(ACC v) { return v + v; }
                void main() {
                    uint i = gid();
                    if (i >= p.n) return;
                    ACC a = LOAD(p.x0, i);
                    ACC b = LOAD(p.x1, (i + uint(p.ints[0])) % p.n);
                    STORE(p.y, i, twice(a) * ACC(p.floats[0]) - b + ACC(p.floats[1]));
                }""", (in, out, ints, floats) -> {
                    for (int i = 0; i < out.length; i++) {
                        out[i] = 2 * in[0][i] * floats[0] - in[1][(i + ints[0]) % out.length] + floats[1];
                    }
                });
        Tensor x = random(3, 7, 61).to(type);
        Tensor y = random(4, 7, 61).to(type);
        int[] ints = {5};
        float[] floats = {1.5f, -0.25f};
        Tensor cpu = Tensor.custom(k, x.shape(), type, ints, floats, x, y);
        Tensor vk = Tensor.custom(k, x.shape(), type, ints, floats, x.to(gpu), y.to(gpu));
        assertArrayEquals(cpu.toDoubleArray(), vk.to(CPU).toDoubleArray(), tolerance(type) * 8);
        // the inputs may be of another type: converted to the output's
        Tensor mixed = Tensor.custom(k, x.shape(), type, ints, floats, x.to(DType.FLOAT32).to(gpu), y.to(gpu));
        assertArrayEquals(cpu.toDoubleArray(), mixed.to(CPU).toDoubleArray(), tolerance(type) * 8);
    }

    @ParameterizedTest
    @EnumSource(value = DType.class, names = {"FLOAT32", "FLOAT64", "FLOAT16", "BFLOAT16"})
    void sortsLikeTheCpu(DType type) {
        assumeTrue(supported(type), type + " not supported by " + gpu);
        // short rows, a non-power-of-two width, a vocabulary-sized row; ties from rounding
        for (int[] dims : new int[][] {{3, 1}, {4, 7}, {2, 33}, {1, 50_000}}) {
            Tensor x = random(dims[1], dims).mul(8).round().div(8).to(type);
            for (boolean desc : new boolean[] {false, true}) {
                Tensor[] cpu = x.sort(-1, desc);
                Tensor[] vk = x.to(gpu).sort(-1, desc);
                assertArrayEquals(cpu[0].toDoubleArray(), vk[0].to(CPU).toDoubleArray(), type + " " + desc);
                assertArrayEquals(cpu[1].toArray(), vk[1].to(CPU).toArray(), type + " " + desc);
            }
        }
        Tensor nan = Tensor.of(1f, Float.NaN, -3f, 1f).to(type);
        assertArrayEquals(nan.sort(0, true)[1].toArray(), nan.to(gpu).sort(0, true)[1].to(CPU).toArray());
        Tensor m = random(5, 6, 4).to(type);
        assertArrayEquals(m.argsort(0, false).toArray(), m.to(gpu).argsort(0, false).to(CPU).toArray());
    }

    @ParameterizedTest
    @EnumSource(value = DType.class, names = {"FLOAT32", "FLOAT64", "FLOAT16", "BFLOAT16"})
    void uploadsRawValuesFromNativeMemory(DType type) {
        assumeTrue(supported(type), type + " not supported by " + gpu);
        // small (inline update), mid-size (staging ring) and large (own staging block)
        for (int n : new int[] {7, 5_000, 3_000_000}) {
            Tensor host = random(n, n).to(type);
            double[] values = host.toDoubleArray();
            try (java.lang.foreign.Arena arena = java.lang.foreign.Arena.ofConfined()) {
                java.lang.foreign.MemorySegment raw = arena.allocate((long) n * type.bytes());
                for (int i = 0; i < n; i++) {
                    switch (type) {
                        case FLOAT32 -> raw.setAtIndex(io.github.zzuegg.brainiac.tensor.spi.RawValues.FLOAT, i,
                                (float) values[i]);
                        case FLOAT64 -> raw.setAtIndex(io.github.zzuegg.brainiac.tensor.spi.RawValues.DOUBLE, i,
                                values[i]);
                        case FLOAT16 -> raw.setAtIndex(io.github.zzuegg.brainiac.tensor.spi.RawValues.SHORT, i,
                                Float.floatToFloat16((float) values[i]));
                        case BFLOAT16 -> raw.setAtIndex(io.github.zzuegg.brainiac.tensor.spi.RawValues.SHORT, i,
                                DType.floatToBfloat16((float) values[i]));
                    }
                }
                Tensor t = Tensor.of(Shape.of(n), raw, type, gpu);
                assertEquals(type, t.dtype());
                assertEquals(gpu, t.device());
                assertTrue(java.util.Arrays.equals(values, t.toDoubleArray()), type + " x " + n);
                assertTrue(java.util.Arrays.equals(values, Tensor.of(Shape.of(n), raw, type, CPU).toDoubleArray()));
            }
        }
    }

    @Test
    void largeShapesUseTilesAndChunkedReductions() {
        Tensor a = random(3, 67, 131);
        Tensor b = random(4, 131, 45);
        same(DType.FLOAT32, "odd matmul", t -> t.matmul(b.to(t.device())), a);
        // few outputs and a long k: summed in pieces
        Tensor wide = random(6, 9, 8200);
        Tensor tall = random(7, 8200, 21);
        same(DType.FLOAT32, "split matmul", t -> t.matmul(tall.to(t.device())), wide);
        same(DType.FLOAT32, "split batched matmul", t -> t.reshape(1, 9, 8200).expand(Shape.of(2, 9, 8200)).add(0)
                .matmul(tall.to(t.device()).reshape(1, 8200, 21).expand(Shape.of(2, 8200, 21)).mul(2)), wide);
        // 64 x 64 tiles: ragged edges, batches, transposed operands read in place, long k split
        Tensor m1 = random(8, 130, 70);
        Tensor m2 = random(9, 70, 200);
        same(DType.FLOAT32, "big-tile matmul", t -> t.matmul(m2.to(t.device())), m1);
        same(DType.FLOAT32, "big-tile transposed", t -> t.transpose().matmul(t), m1);
        same(DType.FLOAT32, "big-tile batched", t -> t.reshape(2, 65, 70).matmul(m2.to(t.device())
                .reshape(1, 70, 200).expand(Shape.of(2, 70, 200)).add(0)), m1);
        Tensor longK = random(10, 64, 9000);
        same(DType.FLOAT32, "big-tile split", t -> t.matmul(t.transpose()), longK);
        Tensor big = random(5, 300_000);
        same(DType.FLOAT32, "long sum", t -> t.sum().reshape(1).mul(1e-3f), big);
        same(DType.FLOAT32, "long max", Tensor::max, big);
        same(DType.FLOAT32, "long mean of rows", t -> t.reshape(3, 100_000).mean(1), big);
    }

    @Test
    void float64HasDoublePrecision() {
        assumeTrue(supported(DType.FLOAT64), "float64 not supported by " + gpu);
        // GLSL has no double exp or log; the shaders bring their own
        Tensor x = random(13, 64).mul(30).to(DType.FLOAT64);
        UnaryOperator<Tensor> f = t -> t.exp().add(t.abs().add(1e-3f).log()).add(t.tanh()).add(t.sigmoid())
                .add(t.abs().pow(0.7f)).add(t.sin()).add(t.mul(100).cos());
        double[] e = f.apply(x).toDoubleArray();
        double[] a = f.apply(x.to(gpu)).toDoubleArray();
        for (int i = 0; i < e.length; i++) {
            assertEquals(e[i], a[i], 1e-12 * Math.max(1, Math.abs(e[i])), "at " + i);
        }
    }

    @Test
    void highRanksAndLargeUploadsMatchTheCpu() {
        // eight axes that cannot be merged: run as several dispatches over the outer axes
        Tensor x = random(11, 2, 3, 2, 3, 2, 3, 2, 3);
        same(DType.FLOAT32, "permute rank 8", t -> t.permute(7, 5, 3, 1, 0, 2, 4, 6).add(0), x);
        same(DType.FLOAT32, "broadcast rank 8", t -> t.permute(1, 0, 3, 2, 5, 4, 7, 6)
                .add(t.slice(0, 0, 1).permute(1, 0, 3, 2, 5, 4, 7, 6)), x);
        // through a staging buffer of its own
        Tensor big = random(12, 3_000_000);
        same(DType.FLOAT32, "large upload", t -> t.mul(2).slice(0, 2_999_000, 3_000_000), big);
    }

    @Test
    void networksTrainTheSameOnBothDevices() {
        float[] cpuLoss = train(CPU);
        float[] gpuLoss = train(gpu);
        for (int i = 0; i < cpuLoss.length; i++) {
            assertEquals(cpuLoss[i], gpuLoss[i], 1e-3 * Math.max(1, Math.abs(cpuLoss[i])), "step " + i);
        }
        assertTrue(cpuLoss[cpuLoss.length - 1] < cpuLoss[0], "training lowers the loss");
    }

    /** A small conv net trained for a few steps of plain gradient descent. */
    private static float[] train(Device device) {
        Model model = Model.sequential()
                .input(1, 8, 8)
                .add(Conv.of(4, 3, 3).padding(Padding.SAME))
                .activation(Activation.RELU)
                .maxPool(2, 2)
                .flatten()
                .dense(8, Activation.TANH)
                .dense(3, Activation.SOFTMAX)
                .seed(9)
                .build()
                .to(device);
        Tensor x = random(6, 16, 64).add(1).mul(0.5f).to(device);
        float[] labels = new float[16 * 3];
        for (int i = 0; i < 16; i++) {
            labels[i * 3 + i % 3] = 1;
        }
        Tensor y = Tensor.of(Shape.of(16, 3), labels).to(device);
        float[] losses = new float[8];
        for (int step = 0; step < losses.length; step++) {
            Var loss = Loss.CROSS_ENTROPY.compute(model.forward(Var.of(x), true), y);
            loss.backward();
            for (Var p : model.parameters()) {
                p.assign(p.value().sub(p.grad().mul(0.5f)));
                p.zeroGrad();
            }
            losses[step] = loss.value().item();
        }
        return losses;
    }

    @Test
    void embeddingsWithPaddingMasksMatchTheCpu() {
        io.github.zzuegg.brainiac.nn.Node ids = io.github.zzuegg.brainiac.nn.Node.input(6);
        io.github.zzuegg.brainiac.nn.Node mask = ids.layer(new io.github.zzuegg.brainiac.nn.PaddingMask(0));
        io.github.zzuegg.brainiac.nn.Node out = ids
                .add(io.github.zzuegg.brainiac.nn.Embedding.of(9, 8).paddingIndex(0).maxNorm(2))
                .positionalEncoding()
                .merge(io.github.zzuegg.brainiac.nn.TransformerBlock.of(2).keyMask(true), mask)
                .merge(io.github.zzuegg.brainiac.nn.MaskedPool.of(io.github.zzuegg.brainiac.nn.SequencePool.Kind.MAX),
                        mask)
                .dense(3, Activation.SOFTMAX);
        Model cpu = Model.graph(ids, out).seed(3).build();
        Model device = Model.graph(ids, out).seed(3).build().to(gpu);
        Tensor x = Tensor.of(Shape.of(2, 6), 1, 5, 8, 0, 0, 0, 2, 2, 7, 3, 1, 0);
        same(DType.FLOAT32, "embedding model", t -> (t.device().equals(gpu) ? device : cpu).predict(t), x);
    }

    @ParameterizedTest
    @EnumSource(value = DType.class, names = {"FLOAT32", "FLOAT64"})
    void fusedChainsAndViewsMatchTheCpu(DType type) {
        assumeTrue(supported(type), type + " not supported by " + gpu);
        Tensor x = random(21, 6, 9);
        Tensor y = random(22, 9, 6);
        UnaryOperator<Tensor> longChain = t -> {
            Tensor r = t;
            for (int i = 0; i < 70; i++) {
                r = i % 7 == 0 ? r.tanh() : r.mul(0.9f).add(t);   // beyond one shader's limit
            }
            return r;
        };
        same(type, "long chain", longChain, x);
        same(type, "shared values", t -> {
            Tensor a = t.exp();
            Tensor b = a.mul(a).add(a.sigmoid());
            return b.sub(a).div(a.add(1));
        }, x);
        same(type, "transposed result", t -> t.exp().add(1).transpose().mul(2), x);
        same(type, "result read in place by a matmul", t -> t.mul(2).add(1).transpose().matmul(t.relu()), x);
        same(type, "permuted chain", t -> t.reshape(2, 3, 9).permute(2, 0, 1).tanh().permute(1, 2, 0)
                .reshape(6, 9).add(t), x);
        same(type, "slice of a result", t -> t.square().slice(1, 2, 5).add(t.slice(1, 4, 7).exp()), x);
        same(type, "broadcast of a result", t -> t.add(t.sum(1, true).exp().mul(0.1f)), x);
        same(type, "broadcast of a pending row", t -> t.mul(t.slice(0, 1, 2).abs().add(1)), x);
        same(type, "two results of one chain", t -> {
            Tensor a = t.mul(3).sub(1);
            Tensor b = a.relu();
            Tensor c = a.neg().relu();
            Tensor.evaluate(List.of(b, c));
            return b.sub(c).matmul(y.to(type).to(t.device()));
        }, x);
        same(type, "constants", t -> Tensor.full(Shape.of(6, 9), 0.25f, type, t.device()).mul(t)
                .add(Tensor.zeros(Shape.of(9), type, t.device())), x);
        if (type == DType.FLOAT32) {
            // the mask is generated inside the shader that uses it
            same(type, "random mask", t -> t.mul(Tensor.random(t.shape(), 77, t.device()).greater(
                    Tensor.full(t.shape(), 0.5f, type, t.device()))), x);
        }
    }

    /** Uploads larger than a staging block stream through several, in order. */
    @Test
    void largeUploadsArriveWhole() {
        float[] data = new float[(80 << 20) / 4 + 12345];
        SplittableRandom r = new SplittableRandom(81);
        for (int i = 0; i < data.length; i++) {
            data[i] = (float) r.nextDouble();
        }
        Tensor t = Tensor.of(Shape.of(data.length), data, gpu);
        assertArrayEquals(data, t.toArray());
        java.lang.foreign.MemorySegment seg = java.lang.foreign.MemorySegment.ofArray(data);
        assertArrayEquals(data, Tensor.of(Shape.of(data.length), seg, DType.FLOAT32, gpu).toArray());
    }

    /** A full device keeps working: new tensors go to memory the device reads over the bus. */
    @Test
    void spillsToHostMemoryWhenTheDeviceIsFull() {
        VulkanBackend vk = VulkanBackend.loaded().orElseThrow();
        Tensor a = random(51, 1031, 1029);
        Tensor b = random(52, 1029, 1027);
        float[] expected = a.matmul(b).toArray();
        vk.simulateFullDevice(true);
        try {
            long before = vk.spilled();
            // held, so pooled blocks run out and new ones are needed
            List<Tensor> held = new java.util.ArrayList<>();
            for (int i = 0; i < 40 && vk.spilled() == before; i++) {
                held.add(Tensor.zeros(Shape.of(1 << 20), DType.FLOAT32, gpu).add(1f));
                held.getLast().toArray();
            }
            float[] actual = a.to(gpu).matmul(b.to(gpu)).add(held.getLast().sum()).toArray();
            assertTrue(vk.spilled() > before, vk.statistics());
            for (int i = 0; i < expected.length; i += 997) {
                assertEquals(expected[i] + (1 << 20), actual[i], 1e-3f * (1 + Math.abs(expected[i] + (1 << 20))));
            }
        } finally {
            vk.simulateFullDevice(false);
        }
    }

    @Test
    void elementWiseChainsRunAsOneDispatch() {
        VulkanBackend vk = VulkanBackend.loaded().orElseThrow();
        assumeTrue(vk.status().contains("fusion on"), vk.status());
        Tensor x = random(23, 64, 64).to(gpu);
        x.toArray();
        long before = vk.dispatchCount();
        Tensor r = x;
        for (int i = 0; i < 6; i++) {
            r = r.mul(1.01f).add(x).tanh();
        }
        r.transpose().toArray();
        assertEquals(1, vk.dispatchCount() - before, vk.statistics());
    }

    /** Rows of every length and count, along the last axis (32 invocations per row) and others. */
    @ParameterizedTest
    @EnumSource(value = DType.class, names = {"FLOAT32", "FLOAT16"})
    void reductionsMatchTheCpu(DType type) {
        assumeTrue(supported(type), type + " not supported by " + gpu);
        for (int[] dims : new int[][] {{1500, 40}, {9, 300}, {2000, 33}, {7, 31}, {1100, 700}, {3, 5000}}) {
            Tensor x = random(dims[0] * 7L + dims[1], dims);
            String at = dims[0] + "x" + dims[1];
            same(type, "sum " + at, t -> t.sum(1, true), x);
            same(type, "mean " + at, t -> t.mean(1, true), x);
            same(type, "max " + at, t -> t.max(1, true), x);
            same(type, "min " + at, t -> t.min(1, true), x);
            same(type, "sum over rows " + at, t -> t.sum(0, true), x);
        }
    }

    /** Few long rows (the logits of a sampled token): by work groups, in pieces; the first largest wins. */
    @ParameterizedTest
    @EnumSource(value = DType.class, names = {"FLOAT32", "FLOAT16"})
    void argmaxOfLongRowsMatchesTheCpu(DType type) {
        assumeTrue(supported(type), type + " not supported by " + gpu);
        for (int[] dims : new int[][] {{1, 151_936}, {3, 5000}, {8, 1000}, {2, 300}, {700, 257}}) {
            Tensor x = random(dims[0] * 31L + dims[1], dims);
            same(type, "argmax " + dims[0] + "x" + dims[1], t -> t.argmax(1).to(DType.FLOAT32), x);
            same(type, "argmax over rows " + dims[0] + "x" + dims[1], t -> t.argmax(0).to(DType.FLOAT32),
                    x.slice(1, 0, Math.min(dims[1], 300)));
        }
        // ties go to the first; NaN is never the largest, and a leading NaN gives 0
        float[] row = new float[4000];
        row[1234] = 5;
        row[3999] = 5;
        row[2000] = Float.NaN;
        assertEquals(1234f, Tensor.of(row).reshape(1, 4000).to(gpu).argmax(1).to(DType.FLOAT32).item());
        row[0] = Float.NaN;
        assertEquals(0f, Tensor.of(row).reshape(1, 4000).to(gpu).argmax(1).to(DType.FLOAT32).item());
    }

    /** Transposed and sliced operands, read in place by the tiled product. */
    @ParameterizedTest
    @EnumSource(value = DType.class, names = {"FLOAT32", "FLOAT16"})
    void productsOfTransposedOperandsMatchTheCpu(DType type) {
        assumeTrue(supported(type), type + " not supported by " + gpu);
        for (int[] mkn : new int[][] {{70, 33, 45}, {130, 1500, 20}, {9, 64, 300}, {200, 70, 130}}) {
            int m = mkn[0];
            int k = mkn[1];
            int n = mkn[2];
            Tensor at = random(m + 3L * k, k, m);   // a, stored transposed
            Tensor bt = random(n + 5L * k, n, k);   // b, stored transposed
            Tensor a = random(m + 7L * k, m, k);
            Tensor b = random(n + 11L * k, k, n);
            String at_ = m + "x" + k + "x" + n;
            same(type, "aT b " + at_, t -> t.transpose().matmul(b.to(type).to(t.device())), at);
            same(type, "a bT " + at_, t -> a.to(type).to(t.device()).matmul(t.transpose()), bt);
            same(type, "aT bT " + at_, t -> t.transpose().matmul(bt.to(type).to(t.device()).transpose()), at);
            Tensor batched = random(m * 13L + k, 3, k, m);
            same(type, "batched aT b " + at_, t -> t.transpose().matmul(b.to(type).to(t.device())
                    .reshape(1, k, n).expand(Shape.of(3, k, n)).add(0)), batched);
            same(type, "sliced a " + at_, t -> t.slice(1, 1, k - 1).matmul(b.to(type).to(t.device())
                    .slice(0, 1, k - 1)), a);
        }
    }

    /** A few rows times a transposed matrix (the tied output head while decoding), read in place. */
    @ParameterizedTest
    @EnumSource(value = DType.class, names = {"FLOAT32", "FLOAT16"})
    void fewRowsTimesATransposedMatrixMatchTheCpu(DType type) {
        assumeTrue(supported(type), type + " not supported by " + gpu);
        for (int[] mkn : new int[][] {{1, 64, 300}, {2, 33, 70}, {5, 128, 1001}, {8, 70, 9}, {3, 4, 5}}) {
            int m = mkn[0];
            int k = mkn[1];
            int n = mkn[2];
            Tensor a = random(m + 17L * k, m, k);
            Tensor e = random(n + 19L * k, n, k);   // stored [n, k]
            Tensor rows = random(n + 23L * k, n + 2, k);
            Tensor wide = random(n + 29L * k, n, k + 4);
            String at = m + "x" + k + "x" + n;
            same(type, "a eT " + at, t -> a.to(type).to(t.device()).matmul(t.transpose()), e);
            same(type, "a sliced rows eT " + at, t -> a.to(type).to(t.device()).matmul(t.slice(0, 1, n + 1)
                    .transpose()), rows);
            same(type, "a sliced columns eT " + at, t -> a.to(type).to(t.device()).matmul(t.slice(1, 4, k + 4)
                    .transpose()), wide);
            same(type, "a odd sliced columns eT " + at, t -> a.to(type).to(t.device()).matmul(t.slice(1, 1, k + 1)
                    .transpose()), wide);
        }
    }

    /** Embedding gradients of a small vocabulary: long index lists, added up in slices. */
    @ParameterizedTest
    @EnumSource(value = DType.class, names = {"FLOAT32", "FLOAT16"})
    void scatterAddOfLongIndexListsMatchesTheCpu(DType type) {
        assumeTrue(supported(type), type + " not supported by " + gpu);
        for (int[] dims : new int[][] {{4000, 16, 5}, {3000, 130, 65}, {700, 3, 2}, {2, 4000, 7}}) {
            int count = dims[0];
            int length = dims[2];
            float[] idx = new float[count];
            java.util.Random r = new java.util.Random(count);
            for (int i = 0; i < count; i++) {
                idx[i] = i % 3 == 0 ? 0 : r.nextInt(length);   // one frequent target
            }
            Tensor indices = Tensor.of(idx);
            Tensor x = random(count + length, count, dims[1]);
            same(type, "scatterAdd " + count + "x" + dims[1] + " into " + length,
                    t -> t.scatterAdd(0, indices.to(t.device()), length), x);
            Tensor y = random(count * 3L, 2, count, dims[1]);
            same(type, "scatterAdd middle " + count + "x" + dims[1] + " into " + length,
                    t -> t.scatterAdd(1, indices.to(t.device()), length), y);
        }
    }

    @Test
    void manyTemporaryTensorsAreFreed() {
        Tensor t = Tensor.zeros(Shape.of(1 << 18), gpu);
        for (int i = 0; i < 300; i++) {
            t = t.add(1);   // 1 MB each; earlier results become garbage
        }
        assertEquals(300f, t.max().item());
    }

    @Test
    void badIndicesAreRejected() {
        Tensor x = random(7, 3, 4).to(gpu);
        assertThrows(IndexOutOfBoundsException.class, () -> x.gather(1, Tensor.of(4).to(gpu)));
    }

    @Test
    void statusDescribesTheDevice() {
        String status = Device.available().stream().map(Device::name).filter(n -> n.startsWith("vulkan"))
                .findFirst().orElseThrow();
        assertTrue(status.length() > "vulkan".length(), status);
        assertTrue(List.of(DType.values()).stream().filter(DType::floating).count() == 4);
    }

    @ParameterizedTest
    @org.junit.jupiter.params.provider.CsvSource({"2, 4, 2, 5, 7, 8, 6, false", "2, 4, 2, 5, 7, 8, 6, true",
        "1, 2, 2, 1, 600, 64, 64, false", "1, 1, 1, 300, 300, 32, 16, true", "1, 8, 1, 3, 513, 128, 128, true",
        "1, 2, 1, 2, 9, 256, 3, true"})
    void fusedAttentionMatchesTheDefinition(int b, int h, int kvh, int tq, int tk, int dk, int dv, boolean causal) {
        Tensor q = random(21, b, h, tq, dk);
        Tensor k = random(22, b, kvh, tk, dk);
        Tensor v = random(23, b, kvh, tk, dv);
        float scale = (float) (1 / Math.sqrt(dk));
        float[] qa = q.toArray();
        float[] ka = k.toArray();
        float[] va = v.toArray();
        float[] expected = new float[b * h * tq * dv];
        float[] expectedLse = new float[b * h * tq];
        for (int row = 0; row < b * h * tq; row++) {
            int i = row % tq;
            int hh = row / tq % h;
            int bb = row / tq / h;
            int kv = (bb * kvh + hh / (h / kvh)) * tk;
            int last = causal ? Math.min(tk, i + tk - tq + 1) : tk;
            double[] sc = new double[last];
            double max = Double.NEGATIVE_INFINITY;
            for (int j = 0; j < last; j++) {
                for (int d = 0; d < dk; d++) {
                    sc[j] += (double) qa[row * dk + d] * ka[(kv + j) * dk + d];
                }
                sc[j] *= scale;
                max = Math.max(max, sc[j]);
            }
            double sum = 0;
            for (int j = 0; j < last; j++) {
                sum += Math.exp(sc[j] - max);
            }
            expectedLse[row] = (float) (max + Math.log(sum));
            for (int d = 0; d < dv; d++) {
                double o = 0;
                for (int j = 0; j < last; j++) {
                    o += Math.exp(sc[j] - max) / sum * va[(kv + j) * dv + d];
                }
                expected[row * dv + d] = (float) o;
            }
        }
        for (DType type : List.of(DType.FLOAT32, DType.FLOAT16, DType.BFLOAT16)) {
            if (!supported(type)) {
                continue;
            }
            Tensor qg = q.to(type).to(gpu);
            Tensor kg = k.to(type).to(gpu);
            Tensor vg = v.to(type).to(gpu);
            assertTrue(Tensor.hasAttention(qg, kg, vg, false));
            Tensor[] r = Tensor.attention(qg, kg, vg, scale, causal);
            float tolerance = type == DType.FLOAT32 ? 1e-5f : type == DType.FLOAT16 ? 3e-3f : 3e-2f;
            String what = type + " " + b + "x" + h + "/" + kvh + "x" + tq + "x" + tk + "x" + dk + "x" + dv
                    + (causal ? " causal" : "");
            assertArrayEquals(expected, r[0].toArray(), tolerance * 4, what);
            assertArrayEquals(expectedLse, r[1].toArray(), tolerance * 8 + Math.abs(expectedLse[0]) * tolerance, what);
        }
    }

    /** A Llama cache's bias [batch, 1, queries, keys] masking padding and unused positions, fused and not. */
    @ParameterizedTest
    @org.junit.jupiter.params.provider.CsvSource({"2, 4, 2, 1, 70, 16, 16", "2, 4, 4, 6, 300, 64, 32", "1, 2, 1, 3, 5, 8, 8"})
    void fusedAttentionWithABiasMatchesTheUnfusedOne(int b, int h, int kvh, int tq, int tk, int dk, int dv) {
        Tensor q = random(31, b, h, tq, dk);
        Tensor k = random(32, b, kvh, tk, dk);
        Tensor v = random(33, b, kvh, tk, dv);
        float[] mask = new float[b * tq * tk];
        SplittableRandom r = new SplittableRandom(4);
        for (int i = 0; i < mask.length; i++) {
            mask[i] = r.nextInt(4) == 0 && i % tk != 0 ? -1e9f : (float) r.nextDouble(-1, 1);
        }
        Tensor bias = Tensor.of(Shape.of(b, 1, tq, tk), mask);
        float scale = 0.3f;
        // on the CPU, which has no fused kernel with a bias: weights built, masked and normalized
        float[] expected = io.github.zzuegg.brainiac.nn.Functional.attention(Var.of(q), Var.of(k), Var.of(v), bias,
                scale, 0, null).value().toArray();
        for (DType type : List.of(DType.FLOAT32, DType.FLOAT16)) {
            if (!supported(type)) {
                continue;
            }
            Tensor qg = q.to(type).to(gpu);
            assertTrue(Tensor.hasAttentionWithBias(qg, k.to(type).to(gpu), v.to(type).to(gpu)));
            float[] fused = Tensor.attention(qg, k.to(type).to(gpu), v.to(type).to(gpu), bias.to(gpu), scale, false)[0]
                    .toArray();
            assertArrayEquals(expected, fused, type == DType.FLOAT32 ? 1e-5f : 1e-2f, type.toString());
            // and through Functional, which picks the fused kernel for inference
            float[] viaFunctional = io.github.zzuegg.brainiac.nn.Functional.attention(Var.of(qg),
                    Var.of(k.to(type).to(gpu)), Var.of(v.to(type).to(gpu)), bias.to(gpu), scale, 0, null).value()
                    .toArray();
            assertArrayEquals(fused, viaFunctional, 0f, type.toString());
        }
    }

    /**
     * DeepSeek's latent attention over cached latents: every head reads the one head of
     * latents, which are keys and values at once. 512 latents and 64 rotary features are
     * DeepSeek's own sizes (two output components per invocation).
     */
    @ParameterizedTest
    @org.junit.jupiter.params.provider.CsvSource({"2, 4, 1, 70, 16, 4", "1, 3, 5, 300, 512, 64", "2, 2, 3, 5, 8, 8"})
    void latentAttentionMatchesTheCpu(int b, int h, int tq, int tk, int dc, int dr) {
        Tensor qc = random(61, b, h, tq, dc).mul(0.2f);
        Tensor qr = random(62, b, h, tq, dr);
        Tensor c = random(63, b, 1, tk, dc);
        Tensor r = random(64, b, 1, tk, dr);
        float[] mask = new float[b * tq * tk];
        SplittableRandom rnd = new SplittableRandom(6);
        for (int i = 0; i < mask.length; i++) {
            mask[i] = rnd.nextInt(4) == 0 && i % tk != 0 ? -1e9f : (float) rnd.nextDouble(-1, 1);
        }
        Tensor bias = Tensor.of(Shape.of(b, 1, tq, tk), mask);
        float scale = 0.3f;
        // built from separate operations on the CPU, and the CPU's fused kernel
        Tensor scores = qc.matmul(c.transpose()).add(qr.matmul(r.transpose())).mul(scale).add(bias);
        float[] expected = io.github.zzuegg.brainiac.nn.Activation.SOFTMAX.forward(Var.of(scores)).value().matmul(c)
                .toArray();
        assertArrayEquals(expected, Tensor.latentAttention(qc, qr, c, r, bias, scale).toArray(), 1e-5f, "cpu");
        for (DType type : List.of(DType.FLOAT32, DType.FLOAT16, DType.BFLOAT16)) {
            if (!supported(type)) {
                continue;
            }
            Tensor[] g = {qc.to(type).to(gpu), qr.to(type).to(gpu), c.to(type).to(gpu), r.to(type).to(gpu)};
            assertTrue(Tensor.hasLatentAttention(g[0], g[1], g[2], g[3]));
            float[] fused = Tensor.latentAttention(g[0], g[1], g[2], g[3], bias.to(gpu), scale).toArray();
            float tolerance = type == DType.FLOAT32 ? 1e-5f : type == DType.FLOAT16 ? 2e-2f : 6e-2f;
            assertArrayEquals(expected, fused, tolerance, type + " " + b + "x" + h + "x" + tq + "x" + tk + "x" + dc);
        }
    }

    /** 8-bit rows: written in pieces, read back and attended over as the CPU does. */
    @ParameterizedTest
    @org.junit.jupiter.params.provider.CsvSource({"2, 4, 2, 1, 70, 16, 16", "2, 4, 4, 6, 300, 64, 32",
        "1, 2, 1, 3, 5, 8, 8"})
    void eightBitRowsMatchTheCpu(int b, int h, int kvh, int tq, int tk, int dk, int dv) {
        Tensor q = random(51, b, h, tq, dk);
        Tensor k = random(52, b, kvh, tk, dk);
        Tensor v = random(53, b, kvh, tk, dv);
        float[] mask = new float[b * tq * tk];
        SplittableRandom r = new SplittableRandom(5);
        for (int i = 0; i < mask.length; i++) {
            mask[i] = r.nextInt(4) == 0 && i % tk != 0 ? -1e9f : (float) r.nextDouble(-1, 1);
        }
        Tensor bias = Tensor.of(Shape.of(b, 1, tq, tk), mask);
        float scale = 0.3f;
        int split = tk / 3;
        Tensor kc = Tensor.quantizedRows(k.shape(), DType.FLOAT32, CPU);
        Tensor vc = Tensor.quantizedRows(v.shape(), DType.FLOAT32, CPU);
        kc.write(2, 0, k.slice(2, 0, split));
        kc.write(2, split, k.slice(2, split, tk));
        vc.write(2, 0, v);
        float[] kValues = kc.unpacked().toArray();
        assertArrayEquals(k.toArray(), kValues, 0.01f);   // within half a level of 1/127 of the largest
        float[] expected = io.github.zzuegg.brainiac.nn.Functional.attention(Var.of(q), Var.of(kc), Var.of(vc), bias,
                scale, 0, null).value().toArray();
        for (DType type : List.of(DType.FLOAT32, DType.FLOAT16)) {
            if (!supported(type)) {
                continue;
            }
            Tensor kg = Tensor.quantizedRows(k.shape(), type, gpu);
            Tensor vg = Tensor.quantizedRows(v.shape(), type, gpu);
            assertTrue(kg.isQuantizedRows());
            assertEquals(k.size() + 4L * k.size() / dk, kg.bytes());
            kg.write(2, 0, k.slice(2, 0, split).to(type).to(gpu));
            kg.write(2, split, k.slice(2, split, tk).to(type).to(gpu));
            vg.write(2, 0, v.to(type).to(gpu));
            // a value halfway between levels may round to either: GPUs divide less exactly
            float close = 1.1f / 127;
            assertArrayEquals(kValues, kg.unpacked().toArray(), close, type.toString());
            assertArrayEquals(kValues, kg.to(CPU).unpacked().toArray(), close, type.toString());
            Tensor qg = q.to(type).to(gpu);
            assertTrue(Tensor.hasAttentionWithBias(qg, kg, vg));
            float[] fused = io.github.zzuegg.brainiac.nn.Functional.attention(Var.of(qg), Var.of(kg), Var.of(vg),
                    bias.to(gpu), scale, 0, null).value().toArray();
            assertArrayEquals(expected, fused, type == DType.FLOAT32 ? 1e-4f : 3e-2f, type.toString());
        }
    }

    /** Attention over the filled front of a longer cache, plain and 8-bit, as over that front alone. */
    @ParameterizedTest
    @org.junit.jupiter.params.provider.CsvSource({"24, 4, 1, 70, 256", "24, 4, 3, 300, 256", "4, 2, 2, 5, 16",
        "2, 1, 1, 1000, 8", "24, 4, 1, 5000, 256", "12, 2, 45, 333, 100", "3, 3, 20, 20, 64", "24, 4, 16, 300, 256",
        "24, 4, 45, 1000, 256", "24, 4, 70, 70, 256"})
    void attentionReadsTheFrontOfACache(int h, int kvh, int tq, int keys, int d) {
        int rows = keys + 37;
        Tensor q = random(61, 1, h, tq, d);
        Tensor k = random(62, 1, kvh, rows, d);
        Tensor v = random(63, 1, kvh, rows, d);
        float scale = 0.2f;
        float[] expected = Tensor.attention(q, k.slice(2, 0, keys), v.slice(2, 0, keys), scale, true)[0].toArray();
        Tensor qg = q.to(gpu);
        Tensor kg = k.to(gpu);
        Tensor vg = v.to(gpu);
        assertArrayEquals(expected, Tensor.attention(qg, kg, vg, scale, true, keys)[0].toArray(), 1e-4f);
        assertArrayEquals(expected, Tensor.attention(q, k, v, scale, true, keys)[0].toArray(), 1e-5f, "on the CPU");
        Tensor kc = Tensor.quantizedRows(k.shape(), DType.FLOAT32, CPU);
        Tensor vc = Tensor.quantizedRows(v.shape(), DType.FLOAT32, CPU);
        kc.write(2, 0, k);
        vc.write(2, 0, v);
        float[] eight = Tensor.attention(q, kc.unpacked().slice(2, 0, keys), vc.unpacked().slice(2, 0, keys), scale,
                true)[0].toArray();
        Tensor kq = Tensor.quantizedRows(k.shape(), DType.FLOAT32, gpu);
        Tensor vq = Tensor.quantizedRows(v.shape(), DType.FLOAT32, gpu);
        kq.write(2, 0, kg);
        vq.write(2, 0, vg);
        // from 64 query rows of a key head with heads of 256, on float16 cooperative matrices where the device has them
        float tolerance = d == 256 && h / kvh * tq >= 64 ? 4e-3f : 1e-3f;
        assertArrayEquals(eight, Tensor.attention(qg, kq, vq, scale, true, keys)[0].toArray(), tolerance, "8-bit");
    }

    /** One kernel for RMSNorm, against the operations Llama builds it from; the input a pending sum. */
    @ParameterizedTest
    @org.junit.jupiter.params.provider.CsvSource({"1, 576", "5, 2048", "3, 100", "2, 7"})
    void rmsNormMatchesItsOperations(int rows, int cols) {
        Tensor a = random(41, rows, cols);
        Tensor b = random(42, rows, cols);
        Tensor w = random(43, cols);
        for (DType type : List.of(DType.FLOAT32, DType.FLOAT16, DType.BFLOAT16)) {
            if (!supported(type)) {
                continue;
            }
            Var x = Var.of(a.to(type).add(b.to(type)));
            Var x32 = x.to(DType.FLOAT32);
            float[] expected = x32.div(x32.square().mean(1, true).add(1e-5f).sqrt()).to(type).mul(Var.of(w.to(type)))
                    .value().toArray();
            Tensor xg = a.to(type).to(gpu).add(b.to(type).to(gpu));
            assertTrue(xg.hasRmsNorm());
            float[] fused = xg.rmsNorm(w.to(gpu), 1e-5f).toArray();
            float tolerance = type == DType.FLOAT32 ? 1e-5f : type == DType.FLOAT16 ? 4e-3f : 3e-2f;
            for (int i = 0; i < fused.length; i++) {
                assertEquals(expected[i], fused[i], tolerance * (1 + Math.abs(expected[i])), type + " at " + i);
            }
        }
    }

    /** A pending value written into part of an array (a cache step) lands where a copy puts it. */
    @Test
    void pendingValuesWrittenIntoPartOfAnArrayMatchTheCpu() {
        Tensor a = random(47, 2, 3, 1, 4);
        Tensor b = random(48, 2, 3, 1, 4);
        Tensor c = random(49, 2, 1, 3, 4);
        Tensor cpu = Tensor.zeros(Shape.of(2, 3, 5, 4), DType.FLOAT32, Device.cpu());
        Tensor dev = Tensor.zeros(Shape.of(2, 3, 5, 4), DType.FLOAT32, gpu);
        // a sum doubled: exact everywhere, where a product plus a constant may be one fused multiply-add
        cpu.write(2, 2, a.add(b).mul(2f));
        dev.write(2, 2, a.to(gpu).add(b.to(gpu)).mul(2f));
        cpu.write(2, 4, c.permute(0, 2, 1, 3));   // a view
        dev.write(2, 4, c.to(gpu).permute(0, 2, 1, 3));
        Tensor whole = random(50, 2, 3, 5, 4);
        Tensor cpu2 = Tensor.zeros(Shape.of(2, 3, 5, 4), DType.FLOAT32, Device.cpu());
        Tensor dev2 = Tensor.zeros(Shape.of(2, 3, 5, 4), DType.FLOAT32, gpu);
        cpu2.write(0, 0, whole.mul(2f));
        dev2.write(0, 0, whole.to(gpu).mul(2f));
        assertArrayEquals(cpu.toArray(), dev.toArray());
        assertArrayEquals(cpu2.toArray(), dev2.toArray());
    }

    /** The residual add and RMSNorm in one kernel give what the add and the norm give apart. */
    @ParameterizedTest
    @org.junit.jupiter.params.provider.CsvSource({"1, 896", "3, 1000", "2, 7", "1, 3584"})
    void addRmsNormMatchesTheAddAndTheNorm(int rows, int cols) {
        Tensor a = random(44, rows, cols);
        Tensor b = random(45, rows, cols);
        Tensor w = random(46, cols);
        for (DType type : List.of(DType.FLOAT32, DType.FLOAT16, DType.BFLOAT16)) {
            if (!supported(type)) {
                continue;
            }
            Tensor x = a.to(type).to(gpu);
            Tensor r = b.to(type).to(gpu);
            Tensor sum = x.add(r);
            float[] expectedSum = sum.toArray();
            float[] expected = sum.rmsNorm(w.to(gpu), 1e-5f).toArray();
            Tensor[] fused = x.addRmsNorm(r, w.to(gpu), 1e-5f);
            assertArrayEquals(expectedSum, fused[0].toArray(), type.toString());
            float[] got = fused[1].toArray();
            // the mean square may round differently (contracted multiply-adds): a unit in the last place
            float tolerance = type == DType.FLOAT32 ? 1e-6f : type == DType.FLOAT16 ? 2e-3f : 1.6e-2f;
            for (int i = 0; i < got.length; i++) {
                assertEquals(expected[i], got[i], tolerance * (1 + Math.abs(expected[i])), type + " at " + i);
            }
        }
    }

    /** Decoding's products of a few rows: one pass over the matrix, in pieces of rows added up. */
    @ParameterizedTest
    @org.junit.jupiter.params.provider.CsvSource({"1, 896, 896", "1, 4864, 896", "2, 64, 7", "3, 1000, 130", "5, 17, 4",
        "8, 2048, 516", "1, 3, 1"})
    void productsOfFewRowsMatchTheCpu(int m, int k, int n) {
        Tensor a = random(61, m, k);
        Tensor b = random(62, k, n);
        for (DType type : List.of(DType.FLOAT32, DType.FLOAT16, DType.BFLOAT16)) {
            if (!supported(type)) {
                continue;
            }
            float[] expected = a.to(type).to(DType.FLOAT32).matmul(b.to(type).to(DType.FLOAT32)).toArray();
            float[] actual = a.to(type).to(gpu).matmul(b.to(type).to(gpu)).toArray();
            double tolerance = type == DType.FLOAT32 ? 1e-4 : type == DType.FLOAT16 ? 4e-3 : 3e-2;
            for (int i = 0; i < expected.length; i++) {
                assertEquals(expected[i], actual[i], tolerance * (Math.sqrt(k) + Math.abs(expected[i])),
                        type + " " + m + "x" + k + "x" + n + " at " + i);
            }
        }
    }

    /** Fourier transforms in shared memory for powers of two up to 2048, on the host otherwise. */
    @ParameterizedTest
    @org.junit.jupiter.params.provider.ValueSource(ints = {1, 2, 8, 64, 2048, 12, 4096})
    void fourierTransformsMatchTheCpu(int n) {
        Tensor x = random(71, 3, n, 2);
        for (boolean inverse : new boolean[] {false, true}) {
            float[] expected = x.fft(inverse).toArray();
            float[] actual = x.to(gpu).fft(inverse).toArray();
            float tolerance = (inverse ? 1e-5f : 1e-5f * n) * (float) Math.log(n + 1) + 1e-5f;
            assertArrayEquals(expected, actual, tolerance, (inverse ? "inverse " : "") + n);
        }
        if (supported(DType.FLOAT16)) {
            Tensor h = x.to(DType.FLOAT16);
            assertArrayEquals(h.fft(false).toArray(), h.to(gpu).fft(false).toArray(), 2e-3f * n + 1e-2f, "f16 " + n);
        }
    }

    /** Float16 products: on cooperative matrices where the device has them (see the status). */
    @ParameterizedTest
    @org.junit.jupiter.params.provider.CsvSource({"1, 16, 16, 16", "1, 64, 64, 64", "1, 17, 33, 70", "3, 100, 48, 130",
        "1, 16, 4096, 24", "2, 300, 520, 260", "1, 1, 64, 64", "1, 128, 5, 128"})
    void float16ProductsMatchTheCpu(int batch, int m, int k, int n) {
        assumeTrue(supported(DType.FLOAT16), "float16 not supported by " + gpu);
        Tensor a = random(5, batch, m, k).to(DType.FLOAT16);
        Tensor b = random(6, batch, k, n).to(DType.FLOAT16);
        float[] expected = a.to(DType.FLOAT32).matmul(b.to(DType.FLOAT32)).toArray();   // exact sums of the halves
        float[] actual = a.to(gpu).matmul(b.to(gpu)).toArray();
        // rounding the result to float16, and sums in float32 in another order
        double tolerance = 2e-3 * Math.sqrt(k) + 1e-3;
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], actual[i], tolerance + Math.abs(expected[i]) * 1e-3,
                    batch + "x" + m + "x" + k + "x" + n + " at " + i + "; " + gpu);
        }
    }

    @ParameterizedTest
    @org.junit.jupiter.params.provider.CsvSource({"256, 64", "16, 1024", "64, 4", "8, 36", "12, 6"})
    void quantizesOnTheDeviceAsTheCpuDoes(int rows, int cols) {
        Tensor x = random(11, rows, cols).mul(3);
        x = x.mul(Tensor.uniform(Shape.of(1, cols), 0, 1, new SplittableRandom(2)));   // a column of near zeros
        int group = rows % 8 == 0 ? rows / 2 : rows;
        PackedMatrix expected = PackedMatrix.quantize(x.toArray(), rows, cols, 8, group);
        Tensor q = x.to(gpu).quantized(8, group);
        assertTrue(q.isPacked());
        float[] values = new float[rows * cols];
        expected.dequantize(values);
        float[] actual = q.toArray();
        float[] scales = expected.scales();
        for (int i = 0; i < values.length; i++) {
            // the GPU divides to within a few ulps: a level may round the other way at .5
            float step = scales[i / cols / group * cols + i % cols];
            assertEquals(values[i], actual[i], step * 1.001f + 1e-6f, rows + "x" + cols + " at " + i);
        }
        Tensor back = q.to(CPU);   // levels read back from the device
        assertArrayEquals(actual, back.toArray(), 0f);
        Tensor again = Tensor.packed(PackedMatrix.quantize(new float[rows * cols], rows, cols, 8, group), gpu);
        assertArrayEquals(new float[rows * cols], again.toArray(), 0f);
    }

    @ParameterizedTest
    @org.junit.jupiter.params.provider.CsvSource({"4, 32, 64, 96, 5", "4, 32, 64, 96, 70", "3, 16, 48, 40, 3",
        "2, 8, 16, 24, 130"})
    void quantizesFewBitsWithoutAHostCopy(int bits, int group, int rows, int cols, int m) {
        Tensor x = random(13, rows, cols).mul(2);
        PackedMatrix expected = PackedMatrix.quantize(x.toArray(), rows, cols, bits, group);
        Tensor q = x.to(gpu).quantized(bits, group);
        assertTrue(q.isPacked());
        float[] values = new float[rows * cols];
        expected.dequantize(values);
        assertArrayEquals(values, q.toArray(), 0f);
        assertArrayEquals(values, q.to(CPU).toArray(), 0f);   // nibbles read back from the device
        Tensor a = random(14, m, rows);
        float[] want = a.matmul(Tensor.of(Shape.of(rows, cols), values, CPU)).toArray();
        float[] got = a.to(gpu).matmul(q).toArray();
        for (int i = 0; i < want.length; i++) {
            assertEquals(want[i], got[i], 1e-3 * Math.sqrt(rows) + Math.abs(want[i]) * 1e-3, bits + " bits at " + i);
        }
    }

    @ParameterizedTest
    @org.junit.jupiter.params.provider.CsvSource({"8, 64, 1", "8, 64, 5", "4, 64, 1", "4, 32, 8", "3, 48, 2",
        "4, 3, 9", "8, 64, 20", "8, 1536, 1", "4, 32, 3", "2, 2, 4", "4, 32, 70", "8, 1536, 40", "4, 3, 130", "3, 48, 70", "4, 16, 140"})
    void packedMatricesMatchTheCpu(int bits, int group, int m) {
        packedMatches(bits, group, m, group > 192 ? 3072 : 192, 77, false);
        packedMatches(bits, group, m, 768, 256, false);
    }

    @ParameterizedTest
    @org.junit.jupiter.params.provider.CsvSource({"4, 32, 1", "5, 32, 3", "6, 16, 8", "2, 16, 2", "8, 32, 12"})
    void packedMatricesWithOffsetsMatchTheCpu(int bits, int group, int m) {
        packedMatches(bits, group, m, 192, 77, true);
        packedMatches(bits, group, m, 768, 256, true);
    }

    /** Scales and offsets factored as GGUF's k-quants store them, kept factored on the device. */
    @ParameterizedTest
    @org.junit.jupiter.params.provider.CsvSource({"4, 32, 1, true", "5, 32, 3, true", "6, 16, 8, false",
            "2, 16, 2, true", "3, 16, 4, false", "8, 32, 12, false", "4, 32, 2, false", "5, 32, 1, false",
            "4, 32, 70, true", "6, 16, 33, false", "6, 16, 1, false", "5, 32, 1, true"})
    void packedMatricesWithFactoredScalesMatchTheCpu(int bits, int group, int m, boolean withOffsets) {
        packedMatches(bits, group, m, 192, 77, withOffsets, true);
        packedMatches(bits, group, m, 768, 256, withOffsets, true);
    }

    /** 6-bit levels whose runs of rows start two rows into a word of high bits (208 rows: runs of 26). */
    @ParameterizedTest
    @org.junit.jupiter.params.provider.ValueSource(ints = {1, 2, 8})
    void sixBitLevelsFromAnyRowMatchTheCpu(int m) {
        packedMatches(6, 16, m, 208, 256, false, false);
        packedMatches(6, 16, m, 208, 77, true, false);
    }

    /**
     * Asserts a product through packed weights: sums in another order err with the largest
     * value, and on matrix cores (many rows, where the device has them) the values are
     * rounded to float16 as well, up to 2^-11 of each |x w| in the sum.
     */
    private static void assertProduct(float[] expected, float[] actual, Tensor x, Tensor w, String what) {
        assertProduct(expected, actual, x, w, 1e-3, what);
    }

    /** As above, within {@code relative} of the sum of the magnitudes of the terms. */
    private static void assertProduct(float[] expected, float[] actual, Tensor x, Tensor w, double relative,
            String what) {
        double scale = 1;
        for (float v : expected) {
            scale = Math.max(scale, Math.abs(v));
        }
        float[] magnitude = x.to(CPU).abs().matmul(w.to(CPU).abs()).toArray();
        assertEquals(expected.length, actual.length, what);
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], actual[i], 5e-5 * scale + relative * magnitude[i], what + " at " + i);
        }
    }

    /** Ternary levels (TQ1_0, PTQ1_0) in groups of 128, kept four to a byte on the device. */
    @ParameterizedTest
    @org.junit.jupiter.params.provider.ValueSource(ints = {1, 2, 3, 4, 8, 12, 70, 256})
    void ternaryLevelsGoFourToAByte(int m) {
        for (int[] dims : new int[][] {{256, 77}, {768, 256}, {256, 16384}}) {
            int rows = dims[0];
            int cols = dims[1];
            SplittableRandom r = new SplittableRandom(m + rows);
            byte[] levels = new byte[rows * cols];
            for (int i = 0; i < levels.length; i++) {
                levels[i] = (byte) r.nextInt(-1, 2);
            }
            float[] scales = new float[rows / 128 * cols];
            for (int i = 0; i < scales.length; i++) {
                scales[i] = (float) r.nextDouble(0.001, 0.05);
            }
            Tensor onCpu = Tensor.packed(PackedMatrix.of(levels, scales, rows, cols, 2, 128), CPU);
            Tensor onGpu = onCpu.to(gpu);
            Tensor x = random(5, m, rows);
            float[] expected = x.matmul(onCpu).toArray();
            double scale = 1;
            for (float v : expected) {
                scale = Math.max(scale, Math.abs(v));
            }
            String what = "ternary levels, " + m + " x " + rows + " x " + cols;
            assertArrayEquals(onCpu.toArray(), onGpu.toArray(), 1e-6f, what);
            // three to eight rows may be rounded to 8 bits per group for integer dot products
            boolean dot = m >= 3 && m <= 8 && cols % 4 == 0;
            assertProduct(expected, x.to(gpu).matmul(onGpu).toArray(), x, onCpu, dot ? 4e-3 : 1e-3, what);
            assertTrue(onGpu.bytes() <= (long) rows * cols / 4 + 4L * scales.length, what + ": four levels a byte");
        }
    }

    /** 8-bit levels of at most 16 values (IQ4_NL's table), kept as 4-bit indices on the device. */
    @ParameterizedTest
    @org.junit.jupiter.params.provider.ValueSource(ints = {1, 3, 8, 12, 70})
    void packedMatricesOfFewLevelsMatchTheCpu(int m) {
        int[] table = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        for (int[] dims : new int[][] {{192, 77}, {768, 256}}) {
            int rows = dims[0];
            int cols = dims[1];
            SplittableRandom r = new SplittableRandom(m + rows);
            byte[] levels = new byte[rows * cols];
            for (int i = 0; i < levels.length; i++) {
                levels[i] = (byte) table[r.nextInt(16)];
            }
            float[] scales = new float[rows / 32 * cols];
            for (int i = 0; i < scales.length; i++) {
                scales[i] = Float.float16ToFloat(Float.floatToFloat16((float) r.nextDouble(1e-4, 1e-3)));
            }
            Tensor onCpu = Tensor.packed(PackedMatrix.of(levels, scales, rows, cols, 8, 32), CPU);
            Tensor onGpu = onCpu.to(gpu);
            Tensor x = random(5, m, rows);
            float[] expected = x.matmul(onCpu).toArray();
            double scale = 1;
            for (float v : expected) {
                scale = Math.max(scale, Math.abs(v));
            }
            String what = "table levels, " + m + " x " + rows + " x " + cols;
            assertArrayEquals(onCpu.toArray(), onGpu.toArray(), 1e-6f, what);
            assertProduct(expected, x.to(gpu).matmul(onGpu).toArray(), x, onCpu, what);
            assertTrue(onGpu.bytes()
                    < (long) rows * cols * 3 / 4, what + ": 4-bit indices and float16 scales");
        }
    }

    private static void packedMatches(int bits, int group, int m, int rows, int cols, boolean withOffsets) {
        packedMatches(bits, group, m, rows, cols, withOffsets, false);
    }

    private static void packedMatches(int bits, int group, int m, int rows, int cols, boolean withOffsets,
            boolean factored) {
        if (rows % group != 0) {
            return;
        }
        SplittableRandom r = new SplittableRandom(bits * 100L + m + rows);
        int limit = (1 << (bits - 1)) - 1;
        byte[] levels = new byte[rows * cols];
        for (int i = 0; i < levels.length; i++) {
            levels[i] = (byte) r.nextInt(-limit, limit + 1);
        }
        float[] scales = new float[rows / group * cols];
        for (int i = 0; i < scales.length; i++) {
            scales[i] = (float) r.nextDouble(0.001, 0.05);
        }
        float[] offsets = null;
        if (withOffsets) {
            offsets = new float[scales.length];
            for (int i = 0; i < offsets.length; i++) {
                offsets[i] = (float) r.nextDouble(-0.2, 0.2);
            }
        }
        PackedMatrix w = PackedMatrix.of(levels, scales, offsets, rows, cols, bits, group);
        if (factored) {
            // codes per group times float16 values per super-group; offsets add a multiple of the scale
            int superGroup = rows % 256 == 0 ? 256 : 2 * group;
            boolean codes = bits != 4 || withOffsets;   // 4 bits without offsets: one value per group, as Q4_0
            if (!codes) {
                superGroup = group;
            }
            byte[] scaleCodes = codes ? new byte[scales.length] : null;
            byte[] offsetCodes = codes && withOffsets ? new byte[scales.length] : null;
            float[] superScales = new float[rows / superGroup * cols];
            float[] superOffsets = withOffsets ? new float[superScales.length] : null;
            for (int i = 0; i < scales.length; i++) {
                if (scaleCodes != null) {
                    scaleCodes[i] = (byte) (bits == 6 || bits == 3 ? r.nextInt(-32, 32) : r.nextInt(0, 64));
                }
                if (offsetCodes != null) {
                    offsetCodes[i] = (byte) r.nextInt(0, 64);
                }
            }
            for (int i = 0; i < superScales.length; i++) {
                superScales[i] = Float.float16ToFloat(Float.floatToFloat16((float) r.nextDouble(1e-4, 1e-3)));
                if (superOffsets != null) {
                    superOffsets[i] = Float.float16ToFloat(Float.floatToFloat16((float) -r.nextDouble(1e-4, 3e-3)));
                }
            }
            int shift = withOffsets ? 1 << (bits - 1) : 0;
            w = PackedMatrix.of(levels, new PackedMatrix.Factors(scaleCodes, superScales, offsetCodes, superOffsets,
                    superGroup, shift), rows, cols, bits, group);
        }
        Tensor x = random(3, m, rows);
        Tensor onCpu = Tensor.packed(w, CPU);
        Tensor onGpu = onCpu.to(gpu);
        String what = bits + " bits, groups of " + group + ", " + m + " x " + rows + " x " + cols
                + (factored ? ", factored" : "");
        assertTrue(onGpu.isPacked());
        assertArrayEquals(onCpu.toArray(), onGpu.toArray(), 1e-6f, what);
        float[] expected = x.matmul(onCpu).toArray();
        double scale = 1;
        for (float v : expected) {
            scale = Math.max(scale, Math.abs(v));
        }
        assertProduct(expected, x.to(gpu).matmul(onGpu).toArray(), x, onCpu, what);
        assertProduct(expected, x.to(gpu).matmul(onGpu.to(CPU).to(gpu)).toArray(), x, onCpu, what);
        // uploaded in the background, staged and copied without the backend's lock
        Tensor later = Tensor.packed(w, gpu, true);
        Tensor.evaluate(List.of(later));
        assertProduct(expected, x.to(gpu).matmul(later).toArray(), x, onCpu, what + ", uploaded in the background");
        // uploaded on this thread, with no copy kept in host memory
        Tensor now = Tensor.packed(w, gpu, true);
        Tensor.prefetchNow(List.of(now));
        assertProduct(expected, x.to(gpu).matmul(now).toArray(), x, onCpu, what + ", uploaded at once");
        now.release();   // freed at once, with no host copy to use again
        assertThrows(IllegalStateException.class, () -> x.to(gpu).matmul(now).toArray());
        for (DType type : List.of(DType.FLOAT64, DType.FLOAT16, DType.BFLOAT16)) {
            if (supported(type)) {
                // inputs rounded to 16 bits: errors relative to the largest output
                Tensor product = x.to(type).to(gpu).matmul(onGpu);
                assertEquals(type, product.dtype(), "packed weights multiply in the activations' type");
                float[] actual = product.toArray();
                double tolerance = (type == DType.FLOAT64 ? 1e-5 : type == DType.FLOAT16 ? 4e-3 : 3e-2) * scale;
                for (int i = 0; i < expected.length; i++) {
                    assertEquals(expected[i], actual[i], tolerance, what + ", " + type + " at " + i);
                }
            }
        }
    }

    /** Every kernel choice a tuning can make computes the same products. */
    @Test
    void everyTuningChoiceMatchesTheCpu() {
        int[][] shapes = {{130, 1100, 200}, {70, 64, 300}, {257, 2050, 129}, {300, 96, 260}};
        List<String[]> choices = new java.util.ArrayList<>();
        for (int c = -1; c < Tuning.COOP_SHAPES.size(); c++) {
            choices.add(new String[] {"coopShape", Integer.toString(c), "coopRows", "1"});
        }
        choices.add(new String[] {"bigTileGroups", "1", "splitBelow", "100000"});
        choices.add(new String[] {"bigTileGroups", "100000", "splitBelow", "1"});
        choices.add(new String[] {"packedWide", "1", "packedGroups", "1024", "packedPiece", "32"});
        for (String[] choice : choices) {
            for (int i = 0; i < choice.length; i += 2) {
                System.setProperty("brainiac.vulkan." + choice[i], choice[i + 1]);
            }
            try {
                for (int[] s : shapes) {
                    Tensor a = random(s[0], s[0], s[1]);
                    Tensor b = random(s[2], s[1], s[2]);
                    float[] expected = a.matmul(b).toArray();
                    for (DType type : List.of(DType.FLOAT32, DType.FLOAT16)) {
                        if (!supported(type)) {
                            continue;
                        }
                        float[] actual = a.to(type).to(gpu).matmul(b.to(type).to(gpu)).toArray();
                        double tol = (type == DType.FLOAT16 ? 0.05 : 1e-3) * Math.sqrt(s[1]);
                        for (int j = 0; j < expected.length; j++) {
                            assertEquals(expected[j], actual[j], tol, String.join(" ", choice) + ", " + type + ", "
                                    + java.util.Arrays.toString(s) + " at " + j);
                        }
                    }
                }
                // packed weights in the tiles: 4 bits in groups of 32
                int rows = 1024;
                int cols = 136;
                byte[] levels = new byte[rows * cols];
                SplittableRandom r = new SplittableRandom(7);
                for (int j = 0; j < levels.length; j++) {
                    levels[j] = (byte) (r.nextInt(16) - 8);
                }
                float[] scales = new float[rows / 32 * cols];
                java.util.Arrays.fill(scales, 0.01f);
                Tensor w = Tensor.packed(PackedMatrix.of(levels, scales, rows, cols, 4, 32), CPU);
                Tensor x = random(9, 150, rows);
                float[] expected = x.matmul(w).toArray();
                if (supported(DType.FLOAT16)) {
                    float[] actual = x.to(DType.FLOAT16).to(gpu).matmul(w.to(gpu)).toArray();
                    for (int j = 0; j < expected.length; j++) {
                        assertEquals(expected[j], actual[j], 0.05, String.join(" ", choice) + ", packed at " + j);
                    }
                }
                // one row (decode), 144 columns as the wide kernel needs: 4-bit, 8-bit and codebook levels
                for (int bits : new int[] {4, 8, 0}) {
                    int wide = 144;
                    byte[] lv = new byte[rows * wide];
                    byte[] book = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
                    for (int j = 0; j < lv.length; j++) {
                        lv[j] = bits == 0 ? book[r.nextInt(16)] : (byte) (r.nextInt(1 << bits) - (1 << (bits - 1)));
                    }
                    float[] sc = new float[rows / 32 * wide];
                    for (int j = 0; j < sc.length; j++) {
                        sc[j] = 0.001f * (1 + j % 7);
                    }
                    Tensor w1 = Tensor.packed(PackedMatrix.of(lv, sc, rows, wide, bits == 0 ? 8 : bits, 32), CPU);
                    Tensor x1 = random(10, 1, rows);
                    float[] want = x1.matmul(w1).toArray();
                    for (DType type : List.of(DType.FLOAT32, DType.FLOAT16)) {
                        if (!supported(type)) {
                            continue;
                        }
                        float[] got = x1.to(type).to(gpu).matmul(w1.to(gpu)).toArray();
                        for (int j = 0; j < want.length; j++) {
                            assertEquals(want[j], got[j], type == DType.FLOAT16 ? 0.05 : 1e-3,
                                    String.join(" ", choice) + ", one row, " + bits + " bits, " + type + " at " + j);
                        }
                    }
                }
            } finally {
                for (int i = 0; i < choice.length; i += 2) {
                    System.clearProperty("brainiac.vulkan." + choice[i]);
                }
            }
        }
    }

    /** Stacked indexed packed matmul matches per-expert CPU matmul across 4-bit, 8-bit, and codebook+factored layouts. */
    @Test
    void matmulPackedIndexedMatchesPerExpertCpuMatmul() {
        SplittableRandom r = new SplittableRandom(123);
        int experts = 6;
        int k = 256;
        int n = 144;
        byte[] book = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        for (int mode : new int[] {4, 8, 0}) {
            Tensor[] cpuExp = new Tensor[experts];
            Tensor[] gpuExp = new Tensor[experts];
            for (int e = 0; e < experts; e++) {
                byte[] lv = new byte[k * n];
                for (int j = 0; j < lv.length; j++) {
                    lv[j] = mode == 0 ? book[r.nextInt(16)]
                            : (byte) (r.nextInt(1 << mode) - (1 << (mode - 1)));
                }
                PackedMatrix pm;
                if (mode == 0) {
                    byte[] sc = new byte[k / 32 * n];
                    for (int j = 0; j < sc.length; j++) {
                        sc[j] = (byte) (r.nextInt(63) - 32);
                    }
                    float[] ss = new float[k / 256 * n];
                    for (int j = 0; j < ss.length; j++) {
                        ss[j] = 0.002f * (1 + j % 5);
                    }
                    pm = PackedMatrix.of(lv, new PackedMatrix.Factors(sc, ss, null, null, 256, 0), k, n, 8, 32);
                } else {
                    float[] sc = new float[k / 32 * n];
                    for (int j = 0; j < sc.length; j++) {
                        sc[j] = 0.002f * (1 + (j + e) % 7);
                    }
                    pm = PackedMatrix.of(lv, sc, k, n, mode, 32);
                }
                cpuExp[e] = Tensor.packed(pm, CPU);
                gpuExp[e] = Tensor.packed(pm, gpu, true);
            }
            Tensor stacked = Tensor.stackPacked(gpuExp);
            for (Tensor t : gpuExp) {
                t.release();
            }
            assertTrue(stacked != null && stacked.hasMatmulPackedIndexed());
            // Test both aRows = 1 (slots = 3) and aRows = 2 (slots = 6, 3 experts/token)
            for (int aRows : new int[] {1, 2}) {
                int perTok = 3;
                int slots = aRows * perTok;
                float[] idx = new float[slots];
                for (int s = 0; s < slots; s++) {
                    idx[s] = (s * 2 + aRows) % experts;
                }
                Tensor aCpu = random(300 + mode * 10 + aRows, aRows, k);
                Tensor aGpu = aCpu.to(gpu);
                Tensor idxGpu = Tensor.of(Shape.of(slots), idx, gpu);
                float[] got = aGpu.matmulPackedIndexed(stacked, idxGpu, slots, k).toArray();
                for (int s = 0; s < slots; s++) {
                    int tok = s / perTok;
                    int ex = (int) idx[s];
                    float[] want = aCpu.slice(0, tok, tok + 1).matmul(cpuExp[ex]).toArray();
                    for (int c = 0; c < n; c++) {
                        assertEquals(want[c], got[s * n + c], 1e-3f,
                                "mode=" + mode + " aRows=" + aRows + " slot=" + s + " col=" + c);
                    }
                }
                idxGpu.release();
                aGpu.release();
            }
            stacked.release();
        }
    }

    /** Parts written into a stack, and written anew, multiply as matrices of their own do on the CPU. */
    @Test
    void packedStackPartsAreWrittenAndReadOneByOne() {
        SplittableRandom r = new SplittableRandom(7);
        int k = 256;
        int n = 144;
        Tensor aCpu = random(11, 1, k);
        Tensor a = aCpu.to(gpu);
        for (int bits : new int[] {4, 8}) {
            Tensor[] cpu = new Tensor[3];
            Tensor[] later = new Tensor[3];
            for (int e = 0; e < 3; e++) {
                byte[] levels = new byte[k * n];
                for (int j = 0; j < levels.length; j++) {
                    levels[j] = (byte) (r.nextInt(1 << bits) - (1 << (bits - 1)));
                }
                float[] scales = new float[k / 32 * n];
                for (int j = 0; j < scales.length; j++) {
                    scales[j] = 0.002f * (1 + (j + e) % 7);
                }
                PackedMatrix pm = PackedMatrix.of(levels, scales, k, n, bits, 32);
                cpu[e] = Tensor.packed(pm, CPU);
                later[e] = Tensor.packed(pm, gpu, true);
            }
            assertTrue(later[0].packedPartBytes() > 0);
            Tensor stack = later[0].packedStack(4);
            assertTrue(stack != null && stack.shape().dim(0) == 4 * k);
            assertTrue(stack.setPackedPart(3, later[0]));
            assertTrue(stack.setPackedPart(1, later[1]));
            assertPartEquals(stack, 3, a, aCpu.matmul(cpu[0]).toArray(), bits);
            assertPartEquals(stack, 1, a, aCpu.matmul(cpu[1]).toArray(), bits);
            // a part written anew reads as the new matrix, the others as before
            assertTrue(stack.setPackedPart(1, later[2]));
            assertPartEquals(stack, 1, a, aCpu.matmul(cpu[2]).toArray(), bits);
            assertPartEquals(stack, 3, a, aCpu.matmul(cpu[0]).toArray(), bits);
            stack.release();
        }
    }

    /** Part {@code part} of {@code stack} times {@code a}, picked by index and as a view of its own. */
    private void assertPartEquals(Tensor stack, int part, Tensor a, float[] want, int bits) {
        int k = a.shape().dim(1);
        Tensor index = Tensor.of(Shape.of(1), new float[] {part}, gpu);
        float[] picked = a.matmulPackedIndexed(stack, index, 1, k).toArray();
        Tensor view = stack.packedPart(part, k);
        float[] alone = a.matmul(view).toArray();
        for (int c = 0; c < want.length; c++) {
            assertEquals(want[c], picked[c], 1e-3f, bits + " bits, part " + part + ", col " + c);
            assertEquals(want[c], alone[c], 1e-3f, bits + " bits, view of part " + part + ", col " + c);
        }
        view.release();
        index.release();
    }
}
