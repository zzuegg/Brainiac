package io.github.zzuegg.brainiac.backend.vulkan;

import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.NavigableMap;
import java.util.TreeMap;
import java.util.TreeSet;

/**
 * The free ranges of large memory blocks that slots of any size are cut from: the smallest
 * range that holds a request is split, and a range given back joins the free ones beside it. A
 * slot freed at one size so serves any other, where one block per slot would have to be given
 * back to the device and allocated again.
 *
 * @param <B> the block type, compared by identity
 */
final class Arenas<B> {

    /** A part of a block. */
    record Range<B>(B block, long offset, long bytes) {
    }

    /**
     * Ranges given back while commands recorded since the last barrier still use them. A slot cut
     * anew may start elsewhere in such a range, where tracking accesses by a slot's address does
     * not see it: it needs a barrier first.
     */
    static final class Used {
        /** Disjoint ranges, start to end. */
        private final NavigableMap<Long, Long> ranges = new TreeMap<>();

        void add(long from, long bytes) {
            ranges.put(from, from + bytes);
        }

        boolean overlaps(long from, long bytes) {
            Map.Entry<Long, Long> e = ranges.lowerEntry(from + bytes);
            return e != null && e.getValue() > from;
        }

        void clear() {
            ranges.clear();
        }
    }

    private static final class Arena<B> {
        final B block;
        final long size;
        final int number;
        /** The free ranges, offset to length. */
        final NavigableMap<Long, Long> free = new TreeMap<>();

        Arena(B block, long size, int number) {
            this.block = block;
            this.size = size;
            this.number = number;
        }

        boolean unused() {
            return free.size() == 1 && free.firstEntry().getValue() == size;
        }
    }

    private record Span<B>(Arena<B> arena, long offset, long bytes) {
    }

    private final Map<B, Arena<B>> arenas = new IdentityHashMap<>();
    private int numbered;
    /** Every free range, the smallest first. */
    private final TreeSet<Span<B>> spans = new TreeSet<>((a, b) -> {
        int c = Long.compare(a.bytes, b.bytes);
        if (c == 0) {
            c = Integer.compare(a.arena.number, b.arena.number);
        }
        return c != 0 ? c : Long.compare(a.offset, b.offset);
    });

    /** Adds a block of {@code size} bytes, all free. */
    void add(B block, long size) {
        Arena<B> a = new Arena<>(block, size, numbered++);
        arenas.put(block, a);
        insert(a, 0, size);
    }

    /** @return whether {@code block} is one of these */
    boolean holds(B block) {
        return arenas.containsKey(block);
    }

    /** @return {@code bytes} of a block, or null if no free range is that long */
    Range<B> take(long bytes) {
        Span<B> probe = new Span<>(new Arena<B>(null, 0, -1), 0, bytes);
        Span<B> s = spans.ceiling(probe);
        if (s == null) {
            return null;
        }
        spans.remove(s);
        s.arena.free.remove(s.offset);
        if (s.bytes > bytes) {
            insert(s.arena, s.offset + bytes, s.bytes - bytes);
        }
        return new Range<>(s.arena.block, s.offset, bytes);
    }

    /** Frees a range {@link #take} gave out. */
    void give(B block, long offset, long bytes) {
        Arena<B> a = arenas.get(block);
        long from = offset;
        long length = bytes;
        Map.Entry<Long, Long> before = a.free.floorEntry(offset);
        if (before != null && before.getKey() + before.getValue() == offset) {
            remove(a, before.getKey(), before.getValue());
            from = before.getKey();
            length += before.getValue();
        }
        Long after = a.free.get(offset + bytes);
        if (after != null) {
            remove(a, offset + bytes, after);
            length += after;
        }
        insert(a, from, length);
    }

    /** @return the bytes of the blocks no slot is cut from */
    long unused() {
        long bytes = 0;
        for (Arena<B> a : arenas.values()) {
            if (a.unused()) {
                bytes += a.size;
            }
        }
        return bytes;
    }

    /**
     * Removes unused blocks, the largest first, until at least {@code bytes} are removed.
     *
     * @return the blocks removed, for the caller to free
     */
    List<B> removeUnused(long bytes) {
        List<Arena<B>> candidates = new ArrayList<>();
        for (Arena<B> a : arenas.values()) {
            if (a.unused()) {
                candidates.add(a);
            }
        }
        candidates.sort((x, y) -> x.size != y.size ? Long.compare(y.size, x.size) : Integer.compare(x.number, y.number));
        List<B> removed = new ArrayList<>();
        long given = 0;
        for (Arena<B> a : candidates) {
            if (given >= bytes) {
                break;
            }
            remove(a, 0, a.size);
            arenas.remove(a.block);
            removed.add(a.block);
            given += a.size;
        }
        return removed;
    }

    private void insert(Arena<B> a, long offset, long bytes) {
        a.free.put(offset, bytes);
        spans.add(new Span<>(a, offset, bytes));
    }

    private void remove(Arena<B> a, long offset, long bytes) {
        a.free.remove(offset);
        spans.remove(new Span<>(a, offset, bytes));
    }
}
