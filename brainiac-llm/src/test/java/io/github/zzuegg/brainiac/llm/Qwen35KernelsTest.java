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
}
