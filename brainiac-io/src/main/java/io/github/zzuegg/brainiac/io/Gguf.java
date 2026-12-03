package io.github.zzuegg.brainiac.io;

import io.github.zzuegg.brainiac.tensor.DType;
import io.github.zzuegg.brainiac.tensor.Device;
import io.github.zzuegg.brainiac.tensor.Shape;
import io.github.zzuegg.brainiac.tensor.Tensor;
import io.github.zzuegg.brainiac.tensor.spi.GgmlBlocks;
import io.github.zzuegg.brainiac.tensor.spi.PackedMatrix;
import io.github.zzuegg.brainiac.tensor.spi.RawValues;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * A <a href="https://github.com/ggml-org/ggml/blob/master/docs/gguf.md">GGUF</a> file, the
 * format llama.cpp runs quantized models from, memory-mapped.
 *
 * <p>The metadata (architecture, hyperparameters, the tokenizer's vocabulary) is read into
 * {@link #metadata()}. Tensors are read on demand:
 *
 * <ul>
 *   <li>{@code F32, F16, BF16, F64} go straight from the mapping to the device;
 *   <li>the quantized formats {@code Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K,
 *       Q6_K, Q8_K}, the i-quants {@code IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
 *       IQ4_NL, IQ4_XS}, {@code MXFP4}, the ternary and 1-bit formats {@code TQ1_0, TQ2_0, Q1_0,
 *       Q2_0} and PrismML's {@code PQ2_0, PTQ1_0} (the Bonsai models), and the integer types are
 *       decoded on the host by {@link
 *       #tensor(String, Device, DType)};
 *   <li>matrices in any of those formats but {@code Q8_K} also map onto Brainiac's own
 *       packed weights with {@link #packedTransposed(String, Device)}, so they stay at 2 to 8
 *       bits on the device and multiply without being expanded.
 * </ul>
 *
 * <p>Shapes are reported row-major, as everywhere in Brainiac: GGUF lists dimensions
 * fastest first, so a weight GGUF calls {@code [4096, 11008]} is {@code [11008, 4096]} here
 * (output rows, input columns).
 */
public final class Gguf implements WeightSource {

    private static final int MAGIC = 0x46554747;   // "GGUF" little-endian
    private static final ValueLayout.OfInt INT = ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfLong LONG = ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    /**
     * Returns the names of the GGML tensor types this reader decodes, as GGUF tools name them,
     * such as {@code "Q4_K"}, {@code "Q8_0"} or {@code "BF16"}.
     *
     * @return the names
     */
    public static java.util.Set<String> formats() {
        java.util.Set<String> out = new java.util.LinkedHashSet<>();
        for (Format f : Format.values()) {
            out.add(f.name());
        }
        return java.util.Collections.unmodifiableSet(out);
    }

    /** The GGML tensor types this reader knows: id, values per block, bytes per block. */
    enum Format {
        F32(0, 1, 4), F16(1, 1, 2), Q4_0(2, 32, 18), Q4_1(3, 32, 20), Q5_0(6, 32, 22), Q5_1(7, 32, 24),
        Q8_0(8, 32, 34), Q8_1(9, 32, 36), Q2_K(10, 256, 84), Q3_K(11, 256, 110), Q4_K(12, 256, 144),
        Q5_K(13, 256, 176), Q6_K(14, 256, 210), Q8_K(15, 256, 292), I8(24, 1, 1), I16(25, 1, 2), I32(26, 1, 4),
        I64(27, 1, 8), F64(28, 1, 8), BF16(30, 1, 2), IQ4_NL(20, 32, 18), IQ4_XS(23, 256, 136),
        MXFP4(39, 32, 17), IQ2_XXS(16, 256, 66), IQ2_XS(17, 256, 74), IQ3_XXS(18, 256, 98), IQ1_S(19, 256, 50),
        IQ3_S(21, 256, 110), IQ2_S(22, 256, 82), IQ1_M(29, 256, 56),
        // ternary and 1-bit: llama.cpp's TQ1_0, TQ2_0, Q1_0 and Q2_0, and PrismML's PQ2_0 and PTQ1_0
        TQ1_0(34, 256, 54), TQ2_0(35, 256, 66), Q1_0(41, 128, 18), Q2_0(42, 64, 18), PQ2_0(142, 128, 34),
        PTQ1_0(143, 128, 28);

        final int id;
        final int block;
        final int bytes;

        Format(int id, int block, int bytes) {
            this.id = id;
            this.block = block;
            this.bytes = bytes;
        }

        static Format of(int id) {
            for (Format f : values()) {
                if (f.id == id) {
                    return f;
                }
            }
            throw new IllegalArgumentException("GGML tensor type " + id + " is not supported");
        }
    }

    private record Entry(Format format, Shape shape, MemorySegment data, long offset, long bytes) {
    }

    /** Names a shard of a split model, as llama.cpp's {@code gguf-split} writes them. */
    private static final Pattern SHARD = Pattern.compile("(.*)-(\\d{5})-of-(\\d{5})\\.gguf");

    /** One file's header and tensor data. */
    private record Part(int version, Map<String, Object> metadata, Map<String, Entry> entries) {
    }

    private final Path path;
    private final Arena arena;
    private final int version;
    private final Map<String, Object> metadata;
    private final Map<String, Entry> entries;
    private final int files;

    private Gguf(Path path, Arena arena, int version, Map<String, Object> metadata, Map<String, Entry> entries,
            int files) {
        this.path = path;
        this.arena = arena;
        this.version = version;
        this.metadata = metadata;
        this.entries = entries;
        this.files = files;
    }

    /** Reads the header fields in order. */
    private static final class Reader {
        final MemorySegment m;
        long at;

        Reader(MemorySegment m) {
            this.m = m;
        }

        int u32() {
            int v = m.get(INT, at);
            at += 4;
            return v;
        }

        long u64() {
            long v = m.get(LONG, at);
            at += 8;
            return v;
        }

        String string() {
            long n = u64();
            if (n < 0 || n > m.byteSize() - at) {
                throw new IllegalArgumentException("bad GGUF string length " + n);
            }
            String s = new String(m.asSlice(at, n).toArray(ValueLayout.JAVA_BYTE), StandardCharsets.UTF_8);
            at += n;
            return s;
        }

        Object value(int type) {
            return switch (type) {
                case 0 -> (long) Byte.toUnsignedInt(m.get(ValueLayout.JAVA_BYTE, at++));
                case 1 -> (long) m.get(ValueLayout.JAVA_BYTE, at++);
                case 2 -> {
                    long v = Short.toUnsignedInt(m.get(RawValues.SHORT, at));
                    at += 2;
                    yield v;
                }
                case 3 -> {
                    long v = m.get(RawValues.SHORT, at);
                    at += 2;
                    yield v;
                }
                case 4 -> Integer.toUnsignedLong(u32());
                case 5 -> (long) u32();
                case 6 -> {
                    double v = m.get(RawValues.FLOAT, at);
                    at += 4;
                    yield v;
                }
                case 7 -> m.get(ValueLayout.JAVA_BYTE, at++) != 0;
                case 8 -> string();
                case 9 -> {
                    int itemType = u32();
                    long n = u64();
                    if (n < 0 || n > m.byteSize()) {
                        throw new IllegalArgumentException("bad GGUF array length " + n);
                    }
                    List<Object> list = new ArrayList<>((int) Math.min(n, 1 << 20));
                    for (long i = 0; i < n; i++) {
                        list.add(value(itemType));
                    }
                    yield Collections.unmodifiableList(list);
                }
                case 10, 11 -> u64();
                case 12 -> {
                    double v = m.get(RawValues.DOUBLE, at);
                    at += 8;
                    yield v;
                }
                default -> throw new IllegalArgumentException("unknown GGUF value type " + type);
            };
        }
    }

    /**
     * Opens and maps a GGUF file (versions 2 and 3). A model split by llama.cpp's {@code
     * gguf-split} into {@code name-00001-of-00003.gguf} and its siblings is opened whole from
     * any of its shards: the metadata is the first shard's and the tensors are all of them.
     *
     * @param file the {@code .gguf} file, or one shard of a split model
     * @return the opened file; close it to unmap
     * @throws UncheckedIOException if it cannot be read
     * @throws IllegalArgumentException if it is not a valid GGUF file, or a shard is missing
     */
    public static Gguf open(Path file) {
        return open(file, false);
    }

    /**
     * As {@link #open(Path)}; with {@code retained}, the mapping is not undone by {@link
     * #close()} but once nothing uses it any more: neither this object nor a tensor read
     * with {@link #blocks}. For a model that runs from the file.
     *
     * @param file the {@code .gguf} file, or one shard of a split model
     * @param retained whether the mapping stays while tensors read in place use it
     * @return the opened file
     */
    public static Gguf open(Path file, boolean retained) {
        Objects.requireNonNull(file, "file");
        Matcher shard = SHARD.matcher(file.getFileName().toString());
        List<Path> paths = new ArrayList<>();
        if (shard.matches()) {
            int count = Integer.parseInt(shard.group(3));
            if (count < 1) {
                throw new IllegalArgumentException(file + ": a split of 0 files");
            }
            for (int i = 1; i <= count; i++) {
                paths.add(file.resolveSibling(String.format("%s-%05d-of-%05d.gguf", shard.group(1), i, count)));
            }
        } else {
            paths.add(file);
        }
        Arena arena = retained ? Arena.ofAuto() : Arena.ofShared();
        try {
            Part first = null;
            Map<String, Entry> entries = new LinkedHashMap<>();
            for (int i = 0; i < paths.size(); i++) {
                Path p = paths.get(i);
                if (paths.size() > 1 && !Files.exists(p)) {
                    throw new IllegalArgumentException(file + " is one of " + paths.size() + " shards, but " + p
                            + " is missing");
                }
                Part part = read(p, arena);
                if (i == 0) {
                    first = part;
                } else if (part.metadata.get("split.no") instanceof Long no && no != i) {
                    throw new IllegalArgumentException(p + " says it is shard " + (no + 1) + ", not " + (i + 1));
                }
                if (part.metadata.get("split.count") instanceof Long n && n != paths.size()) {
                    throw new IllegalArgumentException(p + " says the model has " + n + " shards, not "
                            + paths.size());
                }
                for (Map.Entry<String, Entry> e : part.entries.entrySet()) {
                    if (entries.putIfAbsent(e.getKey(), e.getValue()) != null) {
                        throw new IllegalArgumentException(p + ": tensor " + e.getKey() + " is in two shards");
                    }
                }
            }
            if (first.metadata.get("split.tensors.count") instanceof Long n && n != entries.size()) {
                throw new IllegalArgumentException(file + ": the split should hold " + n + " tensors, found "
                        + entries.size());
            }
            return new Gguf(paths.getFirst(), arena, first.version, first.metadata, entries, paths.size());
        } catch (RuntimeException e) {
            close(arena);
            throw e;
        }
    }

    /** Closes an arena that can be closed: an automatic one is left to the garbage collector. */
    private static void close(Arena arena) {
        if (arena.scope().isAlive()) {
            try {
                arena.close();
            } catch (UnsupportedOperationException automatic) {
                // freed once unreachable
            }
        }
    }

    /** Maps one file into the arena and reads its header. */
    private static Part read(Path file, Arena arena) {
        try (FileChannel ch = FileChannel.open(file, StandardOpenOption.READ)) {
            MemorySegment all = ch.map(FileChannel.MapMode.READ_ONLY, 0, ch.size(), arena);
            Reader r = new Reader(all);
            if (all.byteSize() < 24 || r.u32() != MAGIC) {
                throw new IllegalArgumentException(file + " is not a GGUF file");
            }
            int version = r.u32();
            if (version < 2 || version > 3) {
                throw new IllegalArgumentException(file + " is GGUF version " + version + "; 2 and 3 are supported");
            }
            long tensors = r.u64();
            long kvs = r.u64();
            Map<String, Object> metadata = new LinkedHashMap<>();
            for (long i = 0; i < kvs; i++) {
                String key = r.string();
                metadata.put(key, r.value(r.u32()));
            }
            record Info(String name, Format format, Shape shape, long offset) {
            }
            List<Info> infos = new ArrayList<>();
            for (long i = 0; i < tensors; i++) {
                String name = r.string();
                int dims = r.u32();
                int[] shape = new int[dims];
                for (int d = 0; d < dims; d++) {
                    shape[dims - 1 - d] = Math.toIntExact(r.u64());   // fastest first in the file
                }
                Format format = Format.of(r.u32());
                infos.add(new Info(name, format, Shape.of(shape), r.u64()));
            }
            long alignment = metadata.get("general.alignment") instanceof Long a ? a : 32;
            long start = (r.at + alignment - 1) / alignment * alignment;
            MemorySegment data = all.asSlice(Math.min(start, all.byteSize()));
            Map<String, Entry> entries = new LinkedHashMap<>();
            for (Info info : infos) {
                long n = info.shape.size();
                int row = info.shape.rank() == 0 ? 1 : info.shape.dim(info.shape.rank() - 1);
                if (row % info.format.block != 0) {
                    throw new IllegalArgumentException(info.name + ": rows of " + row + " values do not fill "
                            + info.format + " blocks of " + info.format.block);
                }
                long bytes = n / info.format.block * info.format.bytes;
                if (info.offset < 0 || info.offset + bytes > data.byteSize()) {
                    throw new IllegalArgumentException(file + ": tensor " + info.name + " lies outside the file");
                }
                entries.put(info.name, new Entry(info.format, info.shape, data, info.offset, bytes));
            }
            return new Part(version, Collections.unmodifiableMap(metadata), entries);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** @return the files the model is in: 1, or the number of shards of a split model */
    public int files() {
        return files;
    }

    /** @return the file this was opened from: the first shard of a split model */
    public Path path() {
        return path;
    }

    /** @return the GGUF version, 2 or 3 */
    public int version() {
        return version;
    }

    /**
     * Returns the metadata: whole numbers as {@code Long}, floats as {@code Double}, and
     * strings, booleans and lists of those.
     *
     * @return the key-value pairs in file order
     */
    public Map<String, Object> metadata() {
        return metadata;
    }

    /** @return the model architecture ({@code general.architecture}), such as {@code "llama"} */
    public String architecture() {
        return String.valueOf(metadata.get("general.architecture"));
    }

    @Override
    public List<String> names() {
        return List.copyOf(entries.keySet());
    }

    @Override
    public boolean contains(String name) {
        return entries.containsKey(name) || slices.containsKey(name);
    }

    /** The views {@link #slice} made, by name; not among {@link #names()}. */
    private final Map<String, Entry> slices = new java.util.concurrent.ConcurrentHashMap<>();

    /**
     * Names one matrix of a stack, such as one expert of the {@code [experts, out, in]}
     * weights llama.cpp stores a mixture of experts' projections in, so it can be read like
     * any tensor ({@link #tensor}, {@link #packedTransposed}) without copying the others.
     *
     * @param name a tensor of rank 3
     * @param index which matrix
     * @return the name of a view of it, {@code name[index]}
     */
    public String slice(String name, int index) {
        Entry e = entry(name);
        if (e.shape.rank() != 3) {
            throw new IllegalArgumentException(name + " is " + e.shape + ", not a stack of matrices");
        }
        int count = e.shape.dim(0);
        if (index < 0 || index >= count) {
            throw new IndexOutOfBoundsException(index + " of " + count + " in " + name);
        }
        long each = e.bytes / count;
        String view = name + "[" + index + "]";
        slices.computeIfAbsent(view, k -> new Entry(e.format, Shape.of(e.shape.dim(1), e.shape.dim(2)), e.data,
                e.offset + index * each, each));
        return view;
    }

    private Entry entry(String name) {
        Entry e = entries.get(name);
        if (e == null) {
            e = slices.get(name);
        }
        if (e == null) {
            throw new IllegalArgumentException("no tensor named " + name + " in " + path);
        }
        return e;
    }

    @Override
    public Shape shape(String name) {
        return entry(name).shape;
    }

    @Override
    public String format(String name) {
        return entry(name).format.name();
    }

    @Override
    public DType naturalType(String name) {
        return switch (entry(name).format) {
            case F64 -> DType.FLOAT64;
            case F16 -> DType.FLOAT16;
            case BF16 -> DType.BFLOAT16;
            default -> DType.FLOAT32;
        };
    }

    /**
     * Returns a tensor's raw bytes as stored, without copying. Valid until this file is
     * closed.
     *
     * @param name the name
     * @return its bytes
     */
    public MemorySegment raw(String name) {
        Entry e = entry(name);
        return e.data.asSlice(e.offset, e.bytes);
    }

    @Override
    public Tensor tensor(String name, Device device, DType dtype) {
        Objects.requireNonNull(device, "device");
        Objects.requireNonNull(dtype, "dtype");
        Entry e = entry(name);
        DType stored = switch (e.format) {
            case F32 -> DType.FLOAT32;
            case F64 -> DType.FLOAT64;
            case F16 -> DType.FLOAT16;
            case BF16 -> DType.BFLOAT16;
            default -> null;
        };
        if (stored != null && device.supports(stored)) {
            Tensor t = Tensor.of(e.shape, raw(name), stored, device);
            return t.to(dtype);
        }
        if (stored == null && dtype != DType.FLOAT64 && switch (e.format) {
            case I8, I16, I32, I64 -> false;
            default -> true;
        }) {
            float[] values = GgmlQuants.decodeFloatsParallel(e.format, raw(name), e.shape.size());
            if (dtype == DType.FLOAT32) {
                return Tensor.of(e.shape, values, device);
            }
            Tensor t = Tensor.of(e.shape, values, device);
            Tensor out = t.to(dtype);
            Tensor.evaluate(java.util.List.of(out));
            t.release();
            return out;
        }
        double[] values = stored != null ? RawValues.decode(raw(name), stored, e.shape.size())
                : GgmlQuants.decode(e.format, raw(name), e.shape.size());
        return Tensor.of(e.shape, values, dtype, device);
    }

    /**
     * Returns whether {@link #blocks} can read a tensor in place: a matrix in any format but
     * the integer ones and {@code F64}.
     *
     * @param name the name
     * @return {@code true} if it can
     */
    public boolean mappable(String name) {
        Entry e = entry(name);
        return e.shape.rank() == 2 && switch (e.format) {
            case I8, I16, I32, I64, F64 -> false;
            default -> true;
        };
    }

    /**
     * Reads a weight matrix in place, as a {@linkplain GgmlBlocks packed} {@code [in, out]}
     * tensor on the CPU over this file's mapping: nothing is copied or expanded, so the matrix
     * takes its file size in memory, and the operating system reads it from disk when it is
     * first used (and may drop it again when memory runs short). The tensor stays valid while
     * this file is open; see {@link #open(Path, boolean)} for a file that stays mapped as long
     * as its tensors are in use.
     *
     * @param name the name of a {@linkplain #mappable mappable} matrix
     * @return the packed {@code [in, out]} matrix
     * @throws IllegalArgumentException if the tensor is not mappable
     */
    public Tensor blocks(String name) {
        return Tensor.packed(mapped(name), Device.cpu());
    }

    /**
     * As {@link #blocks}, the storage itself: the stored blocks over this file's mapping.
     *
     * @param name the name of a {@linkplain #mappable mappable} matrix
     * @return the blocks
     * @throws IllegalArgumentException if the tensor is not mappable
     */
    public GgmlBlocks mapped(String name) {
        if (!mappable(name)) {
            throw new IllegalArgumentException(name + " is " + format(name) + " " + shape(name)
                    + "; it cannot be read in place");
        }
        Entry e = entry(name);
        Format f = e.format;
        return new GgmlBlocks(raw(name), f.name(), e.shape.dim(0), e.shape.dim(1), f.block, f.bytes,
                (m, count, out, at) -> GgmlQuants.decodeFloats(f, m, count, out, at));
    }

    /** @return the bytes of all tensors, as stored: about the memory the model takes in its file's formats */
    public long bytes() {
        long n = 0;
        for (Entry e : entries.values()) {
            n += e.bytes;
        }
        return n;
    }

    /**
     * Returns whether {@link #packedTransposed} can keep a tensor packed: a matrix in {@code
     * Q8_0}, {@code Q4_0}, {@code Q4_1}, {@code Q5_0}, {@code Q5_1}, {@code Q2_K}, {@code
     * Q3_K}, {@code Q4_K}, {@code Q5_K}, {@code Q6_K}, an i-quant or {@code MXFP4}. The
     * i-quants and {@code MXFP4} keep their levels (codebook values) as one byte per weight,
     * more memory than their files take.
     *
     * @param name the name
     * @return {@code true} if it can
     */
    public boolean packable(String name) {
        Entry e = entry(name);
        return e.shape.rank() == 2 && GgmlQuants.group(e.format) > 0 && e.shape.dim(1) % e.format.block == 0;
    }

    /**
     * Reads a quantized weight matrix as a {@linkplain Tensor#packed packed} tensor,
     * transposed: GGUF stores a layer's weights as {@code [out, in]} with blocks along the
     * input, while Brainiac multiplies {@code x.matmul(w)} with {@code w} as {@code [in, out]}.
     * The levels are kept exactly, with a scale for every 32 inputs of an output (16 for
     * {@code Q2_K}, {@code Q3_K} and {@code Q6_K}) and, for the formats with a minimum
     * ({@code Q4_1}, {@code Q5_1}, {@code Q2_K}, {@code Q4_K}, {@code Q5_K}), an offset. Their
     * unsigned levels are shifted to signed ones, the shift moving into the offset, so values
     * can differ from the file's in the last bit of a float.
     *
     * @param name the name of a {@linkplain #packable packable} matrix
     * @param device where to put it
     * @return the packed {@code [in, out]} matrix
     * @throws IllegalArgumentException if the tensor is not packable
     */
    public Tensor packedTransposed(String name, Device device) {
        return packedTransposed(name, device, null);
    }

    /**
     * As {@link #packedTransposed(String, Device)}, with the outputs reordered: output
     * {@code c} of the result is row {@code order[c]} of the stored matrix. Used to undo the
     * row permutation llama.cpp's converter applies to Llama's query and key weights.
     *
     * @param name the name of a {@linkplain #packable packable} matrix
     * @param device where to put it
     * @param order the stored row for each output, or {@code null} to keep the order
     * @return the packed {@code [in, out]} matrix
     */
    public Tensor packedTransposed(String name, Device device, int[] order) {
        return packedTransposed(name, device, order, false);
    }

    /**
     * As {@link #packedTransposed(String, Device, int[])}; {@code later} lets a GPU keep the
     * matrix in host memory until its first use (see {@link Tensor#packed(PackedMatrix, Device,
     * boolean)}), for a projection that will be joined with others.
     *
     * @param name the name of a {@linkplain #packable packable} matrix
     * @param device where to put it
     * @param order the stored row for each output, or {@code null} to keep the order
     * @param later whether it may wait for its first use
     * @return the packed {@code [in, out]} matrix
     */
    public Tensor packedTransposed(String name, Device device, int[] order, boolean later) {
        if (!packable(name)) {
            throw new IllegalArgumentException(name + " is " + format(name) + " " + shape(name)
                    + "; it cannot stay packed");
        }
        Entry e = entry(name);
        int out = e.shape.dim(0);
        int in = e.shape.dim(1);
        int group = GgmlQuants.group(e.format);
        int bits = GgmlQuants.bits(e.format);
        boolean shifted = GgmlQuants.offsets(e.format);
        int shift = shifted ? 1 << (bits - 1) : 0;
        if (order != null && order.length != out) {
            throw new IllegalArgumentException("order has " + order.length + " entries for " + out + " outputs");
        }
        int[] column = new int[out];   // the output each stored row becomes
        for (int c = 0; c < out; c++) {
            column[order == null ? c : order[c]] = c;
        }
        if (!GgmlQuants.factored(e.format)) {
            return packedPlain(e, name, device, column, group, bits, shifted, shift, later);
        }
        // scales and offsets as GGUF stores them: a small code per group times a value per
        // super-block of 256 inputs (k-quants), or a value per group (the others)
        boolean superBlocks = e.format.block == 256;
        int superGroup = superBlocks ? 256 : group;
        byte[] levels = new byte[in * out];
        byte[] scaleCodes = superBlocks ? new byte[in / group * out] : null;
        float[] superScales = new float[in / superGroup * out];
        byte[] offsetCodes = shifted && superBlocks ? new byte[in / group * out] : null;
        float[] superOffsets = shifted ? new float[superScales.length] : null;
        int perSuper = superGroup / group;
        tiles(e, raw(name), out, in, group, (c, r0, len, row) -> {
            for (int g = 0; g < len / group; g++) {
                int at = (r0 / group + g) * out + c;
                if (scaleCodes != null) {
                    scaleCodes[at] = row.scaleCodes()[g];
                }
                if (offsetCodes != null) {
                    offsetCodes[at] = row.offsetCodes()[g];
                }
                if (g % perSuper == 0) {
                    superScales[(r0 / group + g) / perSuper * out + c] = row.d()[g];
                    if (superOffsets != null) {
                        superOffsets[(r0 / group + g) / perSuper * out + c] = row.m()[g];
                    }
                }
            }
        }, levels, column, shift);
        PackedMatrix.Factors factors = new PackedMatrix.Factors(scaleCodes, superScales, offsetCodes, superOffsets,
                superGroup, shift);
        return Tensor.packed(PackedMatrix.of(levels, factors, in, out, bits, group), device, later);
    }

    /** As packedTransposed, with a float scale and offset per group. */
    private Tensor packedPlain(Entry e, String name, Device device, int[] column, int group, int bits, boolean shifted,
            int shift, boolean later) {
        int out = e.shape.dim(0);
        int in = e.shape.dim(1);
        byte[] levels = new byte[in * out];
        float[] scales = new float[in / group * out];
        float[] offsets = shifted ? new float[scales.length] : null;
        tiles(e, raw(name), out, in, group, (c, r0, len, row) -> {
            float[] s = row.scales();
            float[] f = row.offsets();
            for (int g = 0; g < len / group; g++) {
                int at = (r0 / group + g) * out + c;
                scales[at] = s[g];
                if (shifted) {
                    offsets[at] = (float) (f[g] + (double) s[g] * shift);
                }
            }
        }, levels, column, shift);
        return Tensor.packed(PackedMatrix.of(levels, scales, offsets, in, out, bits, group), device, later);
    }

    /** Receives the scales of output {@code c} for inputs {@code r0} to {@code r0 + len}, decoded in {@code row}. */
    private interface TileFactors {
        void accept(int c, int r0, int len, GgmlQuants.Row row);
    }

    /** Outputs per tile: 64 levels of an input, one cache line. */
    private static final int TILE_OUTPUTS = 64;
    /** Inputs per tile, a multiple of every block size: a tile stays in the cache. */
    private static final int TILE_INPUTS = 2048;

    /**
     * Decodes a stored {@code [out, in]} matrix into transposed levels {@code [in, out]}, less
     * {@code shift}, in tiles of 64 outputs by up to 2048 inputs, in parallel. A tile is
     * gathered in a small buffer and written an input at a time, 64 adjacent bytes, instead of
     * one byte every {@code out} bytes; and matrices with few outputs still split into enough
     * tasks for every core. {@code factors} copies the scales of each row piece.
     */
    private static void tiles(Entry e, MemorySegment m, int out, int in, int group, TileFactors factors,
            byte[] levels, int[] column, int shift) {
        int[] stored = new int[out];   // the stored row of each output
        for (int o = 0; o < out; o++) {
            stored[column[o]] = o;
        }
        int block = e.format.block;
        long rowBytes = (long) in / block * e.format.bytes;
        int span = Math.max(block, TILE_INPUTS / block * block);
        int inputTiles = Math.ceilDiv(in, span);
        int outputTiles = Math.ceilDiv(out, TILE_OUTPUTS);
        java.util.stream.IntStream.range(0, inputTiles * outputTiles).parallel().forEach(task -> {
            int c0 = task / inputTiles * TILE_OUTPUTS;
            int r0 = task % inputTiles * span;
            int width = Math.min(TILE_OUTPUTS, out - c0);
            int len = Math.min(span, in - r0);
            GgmlQuants.Row row = new GgmlQuants.Row(len, group);
            byte[] tile = new byte[width * len];   // the tile's rows as stored, one after another
            long from = (long) r0 / block * e.format.bytes;
            long bytes = (long) len / block * e.format.bytes;
            for (int t = 0; t < width; t++) {
                GgmlQuants.levels(e.format, m.asSlice(stored[c0 + t] * rowBytes + from, bytes), len, row);
                System.arraycopy(row.levels(), 0, tile, t * len, len);
                factors.accept(c0 + t, r0, len, row);
            }
            // transposed: each input's levels of the tile's outputs are adjacent
            for (int r = 0; r < len; r++) {
                int at = (r0 + r) * out + c0;
                for (int t = 0; t < width; t++) {
                    levels[at + t] = (byte) (tile[t * len + r] - shift);
                }
            }
        });
    }

    @Override
    public void close() {
        close(arena);
    }

    @Override
    public String toString() {
        return "Gguf[" + path + ", " + architecture() + ", " + entries.size() + " tensors]";
    }
}
