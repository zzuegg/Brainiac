package io.github.zzuegg.brainiac.llm;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

import io.github.zzuegg.brainiac.tensor.DType;
import io.github.zzuegg.brainiac.tensor.Device;
import io.github.zzuegg.brainiac.tensor.Shape;
import io.github.zzuegg.brainiac.tensor.Tensor;

import java.util.Random;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/** The Hadamard rotation's shaders against its Java version, for blocks the tiny models do not have. */
class Qwen35KernelsTest {

    static final Device DEVICE = LlamaTest.DEVICE;

    @ParameterizedTest
    @CsvSource({"2048, 512, 0, 1", "2048, 1024, 2, 4", "4096, 4096, 0, 1", "1536, 512, 2, 3", "512, 128, 0, 1",
        "16384, 8192, 0, 1"})
    void rotatesAsTheJavaVersion(int width, int block, int nk, int rep) {
        Random r = new Random(width + block);
        int rows = 3;
        float[] x = new float[rows * width];
        float[] signs = new float[width];
        for (int i = 0; i < x.length; i++) {
            x[i] = (float) r.nextGaussian();
        }
        for (int i = 0; i < width; i++) {
            signs[i] = r.nextBoolean() ? 1 : -1;
        }
        double[] expected = new double[x.length];
        double[] xd = new double[x.length];
        double[] sd = new double[width];
        for (int i = 0; i < x.length; i++) {
            xd[i] = x[i];
        }
        for (int i = 0; i < width; i++) {
            sd[i] = signs[i];
        }
        Qwen35Kernels.ROTATE.reference().run(new double[][] {xd, sd}, expected, new int[] {width, block, nk, rep},
                new float[0]);
        float[] want = new float[x.length];
        for (int i = 0; i < x.length; i++) {
            want[i] = (float) expected[i];
        }
        Tensor got = Qwen35Kernels.rotate(Tensor.of(Shape.of(rows, width), x, DEVICE),
                Tensor.of(Shape.of(width), signs, DEVICE), width, block, nk, rep);
        assertArrayEquals(want, got.to(DType.FLOAT32).toArray(), 1e-4f);
    }

    /** SwiGLU of gate and up side by side in one product, as of the two apart. */
    @ParameterizedTest
    @CsvSource({"1, 2048, 512", "3, 1536, 512", "4, 4096, 4096"})
    void swiGluOfOneProductAsOfTwo(int rows, int width, int block) {
        Random r = new Random(rows + width);
        float[] gu = new float[rows * 2 * width];
        float[] gate = new float[rows * width];
        float[] up = new float[rows * width];
        float[] signs = new float[width];
        for (int i = 0; i < gu.length; i++) {
            gu[i] = (float) r.nextGaussian();
        }
        for (int t = 0; t < rows; t++) {
            System.arraycopy(gu, t * 2 * width, gate, t * width, width);
            System.arraycopy(gu, t * 2 * width + width, up, t * width, width);
        }
        for (int i = 0; i < width; i++) {
            signs[i] = r.nextBoolean() ? 1 : -1;
        }
        Tensor s = Tensor.of(Shape.of(width), signs, DEVICE);
        float[] want = Qwen35Kernels.rotateFused(2, Tensor.of(Shape.of(rows, width), gate, DEVICE),
                Tensor.of(Shape.of(rows, width), up, DEVICE), null, s, width, block, 0).to(DType.FLOAT32).toArray();
        float[] got = Qwen35Kernels.rotateSwiGlu(Tensor.of(Shape.of(rows, 2 * width), gu, DEVICE), s, width, block)
                .to(DType.FLOAT32).toArray();
        assertArrayEquals(want, got, 1e-4f);
    }

    /** The delta rule's shaders (four values an invocation, and one) against its Java version. */
    @ParameterizedTest
    @CsvSource({"1, 2, 4, 128, 8, false", "7, 2, 4, 128, 8, true", "5, 1, 2, 16, 16, false", "3, 2, 2, 8, 4, true",
        "33, 2, 4, 64, 8, false", "4, 1, 1, 2, 4, false"})
    void deltaRuleAsTheJavaVersion(int n, int nk, int nv, int dk, int dv, boolean each) {
        Random r = new Random(n * 31 + dk);
        int cd = 2 * nk * dk + nv * dv;
        int xsAt = 3;
        int stateAt = 5;
        int states = nv * dv * dk;
        int baStride = 2 * nv + 1;
        float[] xs = gaussian(r, xsAt + n * cd, 1);
        float[] state = gaussian(r, stateAt + states, 0.1);
        float[] beta = gaussian(r, n * baStride, 1);
        float[] alpha = gaussian(r, n * baStride, 1);
        float[] dtBias = gaussian(r, nv, 1);
        float[] a = new float[nv];
        for (int h = 0; h < nv; h++) {
            a[h] = (float) -Math.exp(r.nextGaussian());
        }
        float[] want = Qwen35Kernels.delta(Tensor.of(Shape.of(xs.length), xs, Device.cpu()), xsAt,
                Tensor.of(Shape.of(state.length), state, Device.cpu()), stateAt, each,
                Tensor.of(Shape.of(beta.length), beta, Device.cpu()), Tensor.of(Shape.of(alpha.length), alpha, Device.cpu()),
                baStride, nv, Tensor.of(Shape.of(nv), dtBias, Device.cpu()), Tensor.of(Shape.of(nv), a, Device.cpu()),
                n, nk, nv, dk, dv, 1e-6f).toArray();
        float[] got = Qwen35Kernels.delta(Tensor.of(Shape.of(xs.length), xs, DEVICE), xsAt,
                Tensor.of(Shape.of(state.length), state, DEVICE), stateAt, each,
                Tensor.of(Shape.of(beta.length), beta, DEVICE), Tensor.of(Shape.of(alpha.length), alpha, DEVICE),
                baStride, nv, Tensor.of(Shape.of(nv), dtBias, DEVICE), Tensor.of(Shape.of(nv), a, DEVICE),
                n, nk, nv, dk, dv, 1e-6f).to(DType.FLOAT32).toArray();
        assertArrayEquals(want, got, 1e-4f);
    }

    private static float[] gaussian(Random r, int size, double sigma) {
        float[] out = new float[size];
        for (int i = 0; i < size; i++) {
            out[i] = (float) (r.nextGaussian() * sigma);
        }
        return out;
    }
}
