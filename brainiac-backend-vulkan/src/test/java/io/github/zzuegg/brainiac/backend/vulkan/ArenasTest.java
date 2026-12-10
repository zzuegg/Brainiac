package io.github.zzuegg.brainiac.backend.vulkan;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.Test;

class ArenasTest {

    @Test
    void freedRangesJoinAndServeOtherSizes() {
        Arenas<String> arenas = new Arenas<>();
        arenas.add("a", 100);
        Arenas.Range<String> x = arenas.take(40);
        Arenas.Range<String> y = arenas.take(40);
        Arenas.Range<String> z = arenas.take(20);
        assertNull(arenas.take(1));
        arenas.give("a", x.offset(), x.bytes());
        arenas.give("a", z.offset(), z.bytes());
        assertNull(arenas.take(41));
        assertEquals(0, arenas.unused());
        arenas.give("a", y.offset(), y.bytes());
        assertEquals(100, arenas.unused());
        assertEquals(0, arenas.take(100).offset());
    }

    @Test
    void takesTheSmallestRangeThatFits() {
        Arenas<String> arenas = new Arenas<>();
        arenas.add("large", 100);
        arenas.add("small", 30);
        assertEquals("small", arenas.take(25).block());
        assertEquals("large", arenas.take(25).block());
    }

    @Test
    void removesOnlyUnusedBlocksTheLargestFirst() {
        Arenas<String> arenas = new Arenas<>();
        arenas.add("used", 200);
        arenas.take(200);
        arenas.add("small", 10);
        arenas.add("middle", 50);
        assertEquals(List.of("middle"), arenas.removeUnused(20));
        assertTrue(arenas.holds("used") && arenas.holds("small") && !arenas.holds("middle"));
        assertEquals(List.of("small"), arenas.removeUnused(1000));
    }

    @Test
    void usedRangesAreFoundByAnyOverlap() {
        Arenas.Used used = new Arenas.Used();
        used.add(100, 50);
        used.add(200, 10);
        assertTrue(used.overlaps(120, 4) && used.overlaps(90, 11) && used.overlaps(149, 100));
        assertFalse(used.overlaps(90, 10) || used.overlaps(150, 50) || used.overlaps(210, 1));
        used.clear();
        assertFalse(used.overlaps(100, 50));
    }

    @Test
    void rangesNeverOverlap() {
        Arenas<Integer> arenas = new Arenas<>();
        Random random = new Random(1);
        List<Arenas.Range<Integer>> held = new ArrayList<>();
        int blocks = 0;
        for (int step = 0; step < 5000; step++) {
            if (!held.isEmpty() && random.nextInt(2) == 0) {
                Arenas.Range<Integer> r = held.remove(random.nextInt(held.size()));
                arenas.give(r.block(), r.offset(), r.bytes());
                continue;
            }
            long bytes = 1 + random.nextInt(64);
            Arenas.Range<Integer> r = arenas.take(bytes);
            if (r == null) {
                arenas.add(blocks++, 256);
                r = arenas.take(bytes);
            }
            assertTrue(r.offset() >= 0 && r.offset() + r.bytes() <= 256);
            for (Arenas.Range<Integer> other : held) {
                assertTrue(!other.block().equals(r.block()) || other.offset() >= r.offset() + r.bytes()
                        || r.offset() >= other.offset() + other.bytes(), r + " overlaps " + other);
            }
            held.add(r);
        }
        for (Arenas.Range<Integer> r : held) {
            arenas.give(r.block(), r.offset(), r.bytes());
        }
        assertEquals(256L * blocks, arenas.unused());
    }
}
