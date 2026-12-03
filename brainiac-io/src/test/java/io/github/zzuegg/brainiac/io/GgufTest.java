package io.github.zzuegg.brainiac.io;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.zzuegg.brainiac.tensor.DType;
import io.github.zzuegg.brainiac.tensor.Device;
import io.github.zzuegg.brainiac.tensor.Shape;
import io.github.zzuegg.brainiac.tensor.Tensor;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Reads fixture.gguf, written by llama.cpp's own gguf-py (make_fixture_gguf.py): random
 * blocks of every quantized format next to gguf-py's dequantization of them; and lowbit.gguf
 * (make_lowbit_gguf.py), the same for the ternary and 1-bit formats, with values from ports of
 * llama.cpp's decoders.
 */
class GgufTest {

    @TempDir
    static Path dir;

    private static Path file;
    private static Path lowBit;

    /** The ternary and 1-bit formats, which are in lowbit.gguf. */
    private static final java.util.Set<String> LOW_BIT = java.util.Set.of("TQ1_0", "TQ2_0", "Q1_0", "Q2_0", "PQ2_0",
            "PTQ1_0");

    private static Path fileFor(String format) {
        return LOW_BIT.contains(format) ? lowBit : file;
    }
    private static final Device DEVICE = TestDevice.get();

    @BeforeAll
    static void copyFixture() throws IOException {
        file = dir.resolve("fixture.gguf");
        try (InputStream in = GgufTest.class.getResourceAsStream("fixture.gguf")) {
            Files.copy(in, file);
        }
        lowBit = dir.resolve("lowbit.gguf");
        try (InputStream in = GgufTest.class.getResourceAsStream("lowbit.gguf")) {
            Files.copy(in, lowBit);
        }
    }

    @Test
    void readsMetadata() {
        try (Gguf g = Gguf.open(file)) {
            assertEquals(3, g.version());
            assertEquals("llama", g.architecture());
            assertEquals(42L, g.metadata().get("test.u32"));
            assertEquals(0.25, g.metadata().get("test.f32"));
            assertEquals("héllo", g.metadata().get("test.str"));
            assertEquals(true, g.metadata().get("test.bool"));
            assertEquals(List.of("a", "b"), g.metadata().get("test.arr"));
            assertEquals(List.of(1L, 2L, 3L), g.metadata().get("test.ints"));
            assertEquals(1L << 40, g.metadata().get("test.u64"));
            assertEquals(-3L, g.metadata().get("test.i8"));
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K", "IQ4_NL",
        "IQ4_XS", "MXFP4", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "TQ1_0", "TQ2_0", "Q1_0", "Q2_0", "PQ2_0", "PTQ1_0"})
    void decodesQuantizedFormatsLikeLlamaCpp(String format) {
        try (WeightSource g = WeightSource.open(fileFor(format))) {
            String name = "q." + format;
            assertEquals(format, g.format(name));
            Tensor expected = g.tensor("expected." + format, DEVICE);
            Tensor actual = g.tensor(name, DEVICE);
            assertEquals(expected.shape(), actual.shape());
            assertArrayEquals(expected.toArray(), actual.toArray(), 1e-6f, format);
        }
    }

    @Test
    void readsPlainTypesRowMajor() {
        try (Gguf g = Gguf.open(file)) {
            assertEquals(Shape.of(2, 3, 4), g.shape("plain.f32"));
            assertEquals(DType.FLOAT16, g.naturalType("plain.f16"));
            float[] f32 = g.tensor("plain.f32", DEVICE).toArray();
            float[] f16 = g.tensor("plain.f16", DEVICE, DType.FLOAT32).toArray();
            assertArrayEquals(f32, f16, 1e-3f);
            assertArrayEquals(g.tensor("expected.bf16", DEVICE).toArray(), g.tensor("plain.bf16", DEVICE, DType.FLOAT32)
                    .toArray());
            assertArrayEquals(new float[] {0, 1, 2, 3, 4}, g.tensor("plain.i32", DEVICE).toArray());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_NL", "IQ4_XS",
        "MXFP4", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "TQ1_0", "TQ2_0", "Q1_0", "Q2_0", "PQ2_0", "PTQ1_0"})
    void keepsQuantizedMatricesPacked(String format) {
        try (Gguf g = Gguf.open(fileFor(format))) {
            String name = "q." + format;
            assertTrue(g.packable(name));
            Tensor packed = g.packedTransposed(name, DEVICE);
            assertTrue(packed.isPacked());
            Tensor dense = g.tensor("expected." + format, DEVICE);
            assertEquals(dense.transpose().shape(), packed.shape(), format);
            if (dense.shape().rank() != 2) {
                return;
            }
            assertArrayEquals(dense.transpose().toArray(), packed.unpacked().toArray(), 1e-6f, format);
            // multiplying by it reads the levels directly
            Tensor x = Tensor.uniform(Shape.of(2, packed.shape().dim(0)), -1, 1, new java.util.SplittableRandom(3))
                    .to(DEVICE);
            float[] expected = x.matmul(dense.transpose()).toArray();
            float largest = 1;
            for (float v : expected) {
                largest = Math.max(largest, Math.abs(v));
            }
            // sums in another order: rounding grows with the values
            assertArrayEquals(expected, x.matmul(packed).toArray(), 1e-5f * largest, format);
            if (!LOW_BIT.contains(format)) {
                assertFalse(g.packable("q.Q8_K"));
                assertFalse(g.packable("plain.f32"));
                assertThrows(IllegalArgumentException.class, () -> g.packedTransposed("q.Q8_K", DEVICE));
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K", "IQ4_NL",
        "IQ4_XS", "MXFP4", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "TQ1_0", "TQ2_0", "Q1_0", "Q2_0", "PQ2_0", "PTQ1_0"})
    void readsMatricesInPlace(String format) {
        Device cpu = Device.cpu();
        try (Gguf g = Gguf.open(fileFor(format))) {
            String name = "q." + format;
            Tensor dense = g.tensor("expected." + format, cpu);
            if (dense.shape().rank() != 2) {
                assertFalse(g.mappable(name));
                return;
            }
            assertTrue(g.mappable(name));
            Tensor blocks = g.blocks(name);
            assertTrue(blocks.isPacked());
            assertEquals(g.raw(name).byteSize(), blocks.bytes(), "takes the file's bytes");
            assertEquals(dense.transpose().shape(), blocks.shape(), format);
            assertArrayEquals(dense.transpose().toArray(), blocks.unpacked().toArray(), 1e-6f, format);
            // row by row (few left rows), decoded in chunks (some) and unpacked first (many)
            for (int rows : new int[] {1, 3, 13, 70}) {
                Tensor x = Tensor.uniform(Shape.of(rows, blocks.shape().dim(0)), -1, 1,
                        new java.util.SplittableRandom(rows));
                float[] expected = x.matmul(dense.transpose()).toArray();
                float largest = 1;
                for (float v : expected) {
                    largest = Math.max(largest, Math.abs(v));
                }
                assertArrayEquals(expected, x.matmul(blocks).toArray(), 1e-5f * largest, format + " x" + rows);
            }
            // elsewhere the values are requantized to 8 bits and packed
            Tensor moved = blocks.to(DEVICE);
            assertTrue(moved.isPacked());
            assertArrayEquals(dense.transpose().toArray(), moved.unpacked().to(cpu).toArray(),
                    DEVICE.equals(cpu) ? 1e-6f : 0.02f * largest(dense), format);
        }
    }

    @Test
    void readsPlainMatricesInPlace() {
        try (Gguf g = Gguf.open(file, true)) {
            for (String name : new String[] {"plain.f32", "plain.f16", "plain.bf16"}) {
                if (g.shape(name).rank() != 2) {
                    assertFalse(g.mappable(name));
                    continue;
                }
                Tensor dense = g.tensor(name, Device.cpu(), DType.FLOAT32);
                assertArrayEquals(dense.transpose().toArray(), g.blocks(name).unpacked().toArray(), 1e-6f, name);
            }
            assertFalse(g.mappable("plain.i32"));
            assertThrows(IllegalArgumentException.class, () -> g.blocks("plain.i32"));
        }
    }

    @Test
    void aRetainedFileStaysMappedForItsTensors() {
        Tensor blocks;
        float[] expected;
        try (Gguf g = Gguf.open(file, true)) {
            expected = g.tensor("expected.Q4_K", Device.cpu()).transpose().toArray();
            blocks = g.blocks("q.Q4_K");
        }
        // closed, but the mapping stays while the tensor uses it
        assertArrayEquals(expected, blocks.unpacked().toArray(), 1e-6f);
    }

    private static float largest(Tensor t) {
        float m = 0;
        for (float v : t.toArray()) {
            m = Math.max(m, Math.abs(v));
        }
        return m;
    }

    @Test
    void rejectsOtherFiles() throws IOException {
        Path bad = dir.resolve("bad.gguf");
        Files.write(bad, new byte[64]);
        assertThrows(IllegalArgumentException.class, () -> Gguf.open(bad));
    }
}
