package io.github.zzuegg.brainiac.tensor.spi;

import io.github.zzuegg.brainiac.tensor.DType;

/**
 * Rows of 8-bit or 4-bit levels with one float scale per row, in Java memory: the form of
 * {@link Backend#allocateQuantizedRows} that backends without their own use, such as a
 * key/value cache at half (8-bit) or a quarter (4-bit) of float16's memory.
 *
 * <p>A row's scale is its largest magnitude over 127 (8-bit) or 7 (4-bit), and each level is its
 * value over the scale, rounded half to even, so the values are {@code level * scale}. In 4-bit
 * mode two signed nibbles share a byte (even column in the low nibble, odd column in the high
 * nibble).
 */
public final class QuantizedRows implements RowQuantizedStorage {

    private final long rows;
    private final int cols;
    private final int bits;
    private final DType dtype;
    private final byte[] levels;
    private final float[] scales;

    /**
     * Creates 8-bit rows of zeros.
     *
     * @param rows the rows
     * @param cols the values per row
     * @param dtype the type the values are read as
     */
    public QuantizedRows(long rows, int cols, DType dtype) {
        this(rows, cols, 8, dtype);
    }

    /**
     * Creates 8-bit or 4-bit rows of zeros.
     *
     * @param rows the rows
     * @param cols the values per row (must be even for 4-bit)
     * @param bits the bit width, 8 or 4
     * @param dtype the type the values are read as
     */
    public QuantizedRows(long rows, int cols, int bits, DType dtype) {
        if (rows < 0 || cols < 1 || (bits != 8 && bits != 4) || (bits == 4 && (cols & 1) != 0)) {
            throw new IllegalArgumentException("bad quantized rows: " + rows + " x " + cols + " (" + bits + "-bit)");
        }
        this.rows = rows;
        this.cols = cols;
        this.bits = bits;
        this.dtype = dtype;
        int rowBytes = bits == 4 ? cols / 2 : cols;
        this.levels = new byte[Math.toIntExact(rows * rowBytes)];
        this.scales = new float[Math.toIntExact(rows)];
    }

    @Override
    public int bits() {
        return bits;
    }

    @Override
    public int rows() {
        return Math.toIntExact(rows);
    }

    @Override
    public int cols() {
        return cols;
    }

    @Override
    public long size() {
        return rows * cols;
    }

    @Override
    public DType dtype() {
        return dtype;
    }

    @Override
    public long bytes() {
        return levels.length + 4L * scales.length;
    }

    /** @return the levels, row-major (packed two nibbles per byte for 4-bit); not a copy */
    public byte[] levels() {
        return levels;
    }

    /** @return one scale per row; not a copy */
    public float[] scales() {
        return scales;
    }

    /**
     * Quantizes rows into place: for each of {@code outer} blocks of {@code blockRows} rows
     * here, source rows {@code [o * sourceRows, (o + 1) * sourceRows)} go to rows
     * {@code start ..} of block {@code o}.
     *
     * @param values the source rows, row-major
     * @param outer the blocks
     * @param blockRows rows per block here
     * @param sourceRows rows per block in {@code values}
     * @param start the first row written in each block
     */
    public void write(float[] values, long outer, int blockRows, int sourceRows, int start) {
        int rowBytes = bits == 4 ? cols / 2 : cols;
        for (long o = 0; o < outer; o++) {
            for (int t = 0; t < sourceRows; t++) {
                int from = Math.toIntExact((o * sourceRows + t) * cols);
                int row = Math.toIntExact(o * blockRows + start + t);
                if (bits == 4) {
                    quantize4(values, from, cols, levels, row * rowBytes, scales, row);
                } else {
                    quantize(values, from, cols, levels, row * rowBytes, scales, row);
                }
            }
        }
    }

    /**
     * Quantizes one row to 8-bit levels.
     *
     * @param values the source
     * @param from where the row starts in it
     * @param cols the row's length
     * @param levels where the levels go
     * @param to where the row's levels start
     * @param scales where the scale goes
     * @param row the scale's index
     */
    public static void quantize(float[] values, int from, int cols, byte[] levels, int to, float[] scales, int row) {
        float largest = 0;
        for (int c = 0; c < cols; c++) {
            largest = Math.max(largest, Math.abs(values[from + c]));
        }
        float scale = largest / 127;
        scales[row] = scale;
        for (int c = 0; c < cols; c++) {
            levels[to + c] = scale == 0 ? 0 : (byte) Math.clamp((long) Math.rint(values[from + c] / scale), -127, 127);
        }
    }

    /**
     * Quantizes one row to signed 4-bit levels in {@code [-7, 7]}, two nibbles per byte.
     *
     * @param values the source
     * @param from where the row starts in it
     * @param cols the row's length (must be even)
     * @param levels where the packed bytes go
     * @param to where the row's packed bytes start
     * @param scales where the scale goes
     * @param row the scale's index
     */
    public static void quantize4(float[] values, int from, int cols, byte[] levels, int to, float[] scales, int row) {
        float largest = 0;
        for (int c = 0; c < cols; c++) {
            largest = Math.max(largest, Math.abs(values[from + c]));
        }
        float scale = largest / 7.0f;
        scales[row] = scale;
        for (int c = 0; c < cols; c += 2) {
            int lo = scale == 0 ? 0 : Math.clamp((long) Math.rint(values[from + c] / scale), -7, 7);
            int hi = scale == 0 ? 0 : Math.clamp((long) Math.rint(values[from + c + 1] / scale), -7, 7);
            levels[to + (c >> 1)] = (byte) ((lo & 0xF) | ((hi & 0xF) << 4));
        }
    }

    /**
     * Computes the values, row-major.
     *
     * @param out {@code rows * cols} floats to fill
     */
    public void dequantize(float[] out) {
        if (bits == 4) {
            int rowBytes = cols / 2;
            for (int r = 0; r < scales.length; r++) {
                float s = scales[r];
                int src = r * rowBytes;
                int dst = r * cols;
                for (int c = 0; c < cols; c += 2) {
                    int b = levels[src + (c >> 1)];
                    int lo = (b << 28) >> 28;
                    int hi = (b << 24) >> 28;
                    out[dst + c] = lo * s;
                    out[dst + c + 1] = hi * s;
                }
            }
            return;
        }
        for (int r = 0; r < scales.length; r++) {
            float s = scales[r];
            for (int c = 0; c < cols; c++) {
                out[r * cols + c] = levels[r * cols + c] * s;
            }
        }
    }

    @Override
    public String toString() {
        return "QuantizedRows[" + rows + "x" + cols + ", q" + bits + ", " + dtype + "]";
    }
}
