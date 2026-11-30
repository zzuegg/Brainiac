package io.github.zzuegg.brainiac.llm;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class FunctionCallingTest {

    private static final String AREA = "{\"name\": \"geometry.area\", \"description\": \"Area of a triangle.\", "
            + "\"parameters\": {\"type\": \"dict\", \"properties\": {\"base\": {\"type\": \"integer\"}, "
            + "\"height\": {\"type\": \"float\"}, \"unit\": {\"type\": \"string\"}, "
            + "\"opts\": {\"type\": \"dict\", \"properties\": {\"round\": {\"type\": \"boolean\"}}}}, "
            + "\"required\": [\"base\", \"height\"]}}";

    private static List<FunctionCalling.Case> load(Path dir, String id, String answer) throws IOException {
        Path q = dir.resolve("q.json");
        Path a = dir.resolve("a.json");
        Files.writeString(q, "{\"id\": \"" + id + "\", \"question\": [[{\"role\": \"user\", \"content\": \"Area?\"}]], "
                + "\"function\": [" + AREA + "]}\n");
        Files.writeString(a, "{\"id\": \"" + id + "\", \"ground_truth\": " + answer + "}\n");
        return FunctionCalling.load(q, a);
    }

    private static Map<String, Object> call(String name, Map<String, Object> args) {
        return Map.of("name", name, "arguments", args);
    }

    @Test
    void checksCallsAsBfclsAstChecker() throws IOException {
        FunctionCalling.Case c = load(dir, "simple_3", "[{\"geometry.area\": {\"base\": [10], \"height\": [5.0], "
                + "\"unit\": [\"cm\", \"\"], \"opts\": [{\"round\": [true]}, \"\"]}}]").getFirst();
        assertEquals("simple", c.category());
        assertEquals("user", c.messages().getFirst().get("role"));
        Map<?, ?> fn = (Map<?, ?>) FunctionCalling.tools(c).getFirst().get("function");
        assertEquals("object", ((Map<?, ?>) fn.get("parameters")).get("type"));
        assertTrue(FunctionCalling.check(c, List.of(call("geometry_area", Map.of("base", 10L, "height", 5L)))).correct(),
                "a whole number is a float, and _ is .");
        assertTrue(FunctionCalling.check(c, List.of(call("geometry.area", Map.of("base", 10L, "height", 5.0, "unit", "CM")))).correct());
        assertTrue(FunctionCalling.check(c, List.of(call("geometry.area", Map.of("base", 10L, "height", 5.0,
                "opts", Map.of("round", true))))).correct());
        assertFalse(FunctionCalling.check(c, List.of(call("geometry.area", Map.of("base", 10.0, "height", 5.0)))).correct(),
                "a float is not an integer");
        assertFalse(FunctionCalling.check(c, List.of(call("geometry.area", Map.of("base", 10L)))).correct());
        assertFalse(FunctionCalling.check(c, List.of(call("geometry.area", Map.of("base", 10L, "height", 5.0, "unit", "m")))).correct());
        assertFalse(FunctionCalling.check(c, List.of(call("geometry.area", Map.of("base", 10L, "height", 5.0, "x", 1L)))).correct());
        assertFalse(FunctionCalling.check(c, List.of()).correct());
    }

    @Test
    void parallelCallsMatchInAnyOrder() throws IOException {
        FunctionCalling.Case c = load(dir, "live_parallel_2-1-0", "[{\"geometry.area\": {\"base\": [1], \"height\": [2.0]}}, "
                + "{\"geometry.area\": {\"base\": [3], \"height\": [4.0]}}]").getFirst();
        assertEquals("live_parallel", c.category());
        Map<String, Object> a = call("geometry.area", Map.of("base", 1L, "height", 2.0));
        Map<String, Object> b = call("geometry.area", Map.of("base", 3L, "height", 4.0));
        assertTrue(FunctionCalling.check(c, List.of(b, a)).correct());
        assertFalse(FunctionCalling.check(c, List.of(a, a)).correct());
        assertFalse(FunctionCalling.check(c, List.of(a)).correct());
    }

    @Test
    void irrelevanceExpectsNoCall() throws IOException {
        Path q = dir.resolve("i.json");
        Files.writeString(q, "{\"id\": \"irrelevance_0\", \"question\": [[{\"role\": \"user\", \"content\": \"Hi\"}]], "
                + "\"function\": [" + AREA + "]}\n");
        FunctionCalling.Case c = FunctionCalling.load(q, null).getFirst();
        assertTrue(FunctionCalling.check(c, List.of()).correct());
        assertFalse(FunctionCalling.check(c, List.of(call("geometry.area", Map.of()))).correct());
    }

    @TempDir
    Path dir;
}
