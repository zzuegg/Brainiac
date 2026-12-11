package io.github.zzuegg.brainiac.experiments.generative;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.Map;

import org.junit.jupiter.api.Test;

class NcmFromPretrainedTest {

    @Test
    void keepsTheMostFrequentIdsAndCutsWindows() {
        int[] ids = {7, 7, 7, 3, 3, 9, 7, 3, 5};
        NcmFromPretrained.Corpus c = NcmFromPretrained.corpus(ids, 4, 3);
        // 7 (4x) and 3 (3x) are kept, everything else is unknown (id 2); the last partial window is dropped
        assertArrayEquals(new int[] {7, 3, -1}, c.toModel());
        assertEquals(2, c.windows().length);
        assertArrayEquals(new int[] {0, 0, 0, 1}, c.windows()[0]);
        assertArrayEquals(new int[] {1, 2, 0, 1}, c.windows()[1]);
    }

    @Test
    void parsesNamedArguments() {
        Map<String, String> a = NcmFromPretrained.parse(new String[] {"--model", "m", "--baseline=false", "--flag"});
        assertEquals("m", a.get("model"));
        assertEquals("false", a.get("baseline"));
        assertEquals("true", a.get("flag"));
    }
}
