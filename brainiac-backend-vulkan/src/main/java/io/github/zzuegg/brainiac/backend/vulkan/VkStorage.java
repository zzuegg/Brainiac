package io.github.zzuegg.brainiac.backend.vulkan;

import io.github.zzuegg.brainiac.tensor.DType;
import io.github.zzuegg.brainiac.tensor.spi.Storage;

import java.lang.ref.Cleaner;

/**
 * Values of one {@link DType} in Vulkan device memory: a slot carved out of a larger memory block,
 * taken when the values are first written and returned to the pool when this object is released
 * or garbage collected. A result that is only ever inlined into fused shaders never takes one.
 */
final class VkStorage implements Storage {

    /** The slot, or null until it is needed; shared with the cleaner action. */
    private static final class Holder {
        volatile VkContext.Slot slot;
    }

    final VulkanBackend owner;
    final long size;
    final DType dtype;
    /** The values as uploaded, kept for small uploads so indices can be checked without a download. */
    float[] host;
    /** The element-wise expression not yet computed into the slot, or null once it is. */
    Fusion.Expr pending;
    /** The size of {@link #pending} in nodes, inlined inputs included. */
    int pendingNodes;
    /** The backend's fusion generation when {@link #pending} was recorded. */
    long pendingGeneration;
    /**
     * Above every value when they are indices made on the device, such as an argmax over rows of
     * this length, or 0: a gather over at least this many entries need not download them to check.
     */
    long indexBound;
    private final VkContext context;
    private final Holder holder = new Holder();
    /** Frees the slot; null for a view. */
    private final Cleaner.Cleanable cleanable;
    private boolean released;
    /** The storage this one is a view into, from byte {@link #from}, or null. */
    private final VkStorage whole;
    private final long from;

    VkStorage(VulkanBackend owner, long size, DType dtype, float[] host, Cleaner cleaner, VkContext context) {
        this.owner = owner;
        this.size = size;
        this.dtype = dtype;
        this.host = host;
        this.context = context;
        this.cleanable = cleaner.register(this, new Free(context, holder));
        this.whole = null;
        this.from = 0;
    }

    private VkStorage(VkStorage whole, long from, long size) {
        this.owner = whole.owner;
        this.size = size;
        this.dtype = whole.dtype;
        this.context = whole.context;
        this.cleanable = null;
        this.whole = whole;
        this.from = from;
    }

    /**
     * {@code size} elements of this storage from byte {@code from}, a multiple of 4, sharing its
     * memory. Accesses are tracked by address: whoever writes through the whole must put
     * barriers around the write.
     */
    VkStorage view(long from, long size) {
        return new VkStorage(this, from, size);
    }

    /** Clears cached host values and index bounds when the device contents are overwritten. */
    void invalidate() {
        host = null;
        indexBound = 0;
    }

    /** The cleaner action; must not reference the storage itself. */
    private record Free(VkContext context, Holder holder) implements Runnable {
        @Override
        public void run() {
            VkContext.Slot s = holder.slot;
            if (s != null) {
                context.free(s);
            }
        }
    }

    @Override
    public long size() {
        return size;
    }

    @Override
    public DType dtype() {
        return dtype;
    }

    /** The device memory, taken from the pool on first use. */
    VkContext.Slot slot() {
        if (released) {
            throw new IllegalStateException("a released tensor was used");
        }
        VkContext.Slot s = holder.slot;
        if (s == null && whole != null) {
            VkContext.Slot w = whole.slot();
            s = new VkContext.Slot(w.block(), w.offset() + from, bytes(), w.address() + from);
            holder.slot = s;
        } else if (s == null) {
            s = context.allocate(bytes());
            holder.slot = s;
        }
        return s;
    }

    /** The device address of element {@code index}. */
    long address(long index) {
        return slot().address() + index * dtype.bytes();
    }

    /** The device address of the first element. */
    long address() {
        return address(0);
    }

    long bytes() {
        return size * dtype.bytes();
    }

    void release() {
        if (!released) {
            released = true;
            if (cleanable != null) {
                cleanable.clean();
            }
        }
    }

    @Override
    public String toString() {
        return "VkStorage[" + size + " " + dtype + "]";
    }
}
