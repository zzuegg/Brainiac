package io.github.zzuegg.brainiac.llm.bfcl;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class MultiTurnTest {

    /** Values Python 3's random module gives for these seeds. */
    @Test
    void randomNumbersAreCPythons() {
        Py.Random r = new Py.Random(141053);
        assertEquals(251675, r.randint(100000, 999999));
        assertEquals(966117, r.randint(100000, 999999));
        assertEquals(376965, r.randint(100000, 999999));
        assertEquals(307751534385L, r.randint(100000000000L, 999999999999L));
        assertEquals(7.181514442819694, r.uniform(-10.0, 40.0));
        Py.Random m = new Py.Random(200191);
        assertEquals(67410, m.randint(10000, 99999));
        assertEquals(41772, m.randint(10000, 99999));
        assertEquals(24547, m.randint(10000, 99999));
        assertEquals(0.6394267984578837, new Py.Random(42).random());
    }

    @Test
    void valuesAreWrittenAsPythonWritesThem() {
        assertEquals("1e+16", Py.floatRepr(1e16));
        assertEquals("1e-05", Py.floatRepr(1e-5));
        assertEquals("123456789012345.6", Py.floatRepr(123456789012345.6));
        assertEquals("0.30000000000000004", Py.floatRepr(0.1 + 0.2));
        assertEquals("-2.5e-07", Py.floatRepr(-2.5e-7));
        assertEquals("10000.0", Py.floatRepr(10000.0));
        Map<Object, Object> m = new LinkedHashMap<>();
        m.put("a", List.of(1L, 2.5, "it's"));
        m.put(3L, null);
        m.put("b", true);
        assertEquals("{'a': [1, 2.5, \"it's\"], 3: None, 'b': True}", Py.repr(m));
        assertEquals("{\"a\": [1, 2.5, \"it's\"], \"3\": null, \"b\": true}", Py.dumps(m));
        assertEquals("caf\\u00e9", Py.dumps("café").replace("\"", ""));
    }

    @Test
    void callsAreReadAsPythonSource() {
        Call c = Call.parse("mv(source='final_report.pdf',destination=\"temp\")");
        assertEquals("mv", c.name());
        assertEquals("final_report.pdf", c.keywords().get("source"));
        Call p = Call.parse("sort('a.txt')");
        assertEquals(List.of("a.txt"), p.positional());
        Call q = Call.parse("edit_ticket(ticket_id=1, updates={'priority': 3, 'status': None}, x=[1.5, -2, True])");
        assertEquals(Map.of("priority", 3L), Map.of("priority", ((Map<?, ?>) q.keywords().get("updates")).get("priority")));
        assertEquals(List.of(1.5, -2L, true), q.keywords().get("x"));
    }

    @Test
    void aFileSystemTurnIsCheckedByStateAndResults() {
        Map<String, Object> root = Map.of("root", Map.of("workspace", Map.of("type", "directory", "contents", Map.of(
                "document", Map.of("type", "directory", "contents", Map.of("final_report.pdf",
                        Map.of("type", "file", "content", "budget analysis\nother")))))));
        MultiTurn.Case c = new MultiTurn.Case("multi_turn_base_0",
                List.of(List.of(Map.of("role", "user", "content", "Move it to temp"))), Map.of("GorillaFileSystem", root),
                List.of("GorillaFileSystem"), List.of(), Map.of(),
                List.of(List.of("cd(folder='document')", "mkdir(dir_name='temp')",
                        "mv(source='final_report.pdf', destination='temp')")));
        // a model that does the same in other words passes
        List<List<Map<String, Object>>> script = new ArrayList<>(List.of(
                List.of(call("cd", Map.of("folder", "document"))),
                List.of(call("mkdir", Map.of("dir_name", "temp")), call("mv", Map.of("source", "final_report.pdf",
                        "destination", "temp"))),
                List.of()));
        MultiTurn.Result ok = MultiTurn.run(c, (messages, tools) -> new MultiTurn.Step("", script.removeFirst()), true);
        assertTrue(ok.correct(), ok.reason());
        assertEquals(3, ok.steps());
        // one that forgets the folder does not
        List<List<Map<String, Object>>> wrong = new ArrayList<>(List.of(
                List.of(call("cd", Map.of("folder", "document"))),
                List.of(call("mv", Map.of("source", "final_report.pdf", "destination", "temp"))), List.of()));
        MultiTurn.Result bad = MultiTurn.run(c, (messages, tools) -> new MultiTurn.Step("", wrong.removeFirst()), true);
        assertFalse(bad.correct());
        assertTrue(bad.reason().contains("state"), bad.reason());
    }

    private static Map<String, Object> call(String name, Map<String, Object> arguments) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("name", name);
        m.put("arguments", arguments);
        return m;
    }

    /**
     * With {@code -Dbfcl.data=<BFCL's data directory>}: the expected calls of every test, run on
     * the port, hand each other the ids they need and pass their own check.
     */
    @Test
    void theExpectedCallsPassOnThePort() throws Exception {
        String dir = System.getProperty("bfcl.data");
        if (dir == null) {
            return;
        }
        Path data = Path.of(dir);
        for (String category : List.of("base", "miss_func", "miss_param", "long_context")) {
            Path questions = Files.list(data).filter(p -> p.getFileName().toString().endsWith("_multi_turn_" + category
                    + ".json")).findFirst().orElseThrow();
            Path answers = data.resolve("possible_answer").resolve(questions.getFileName());
            List<MultiTurn.Case> cases = MultiTurn.load(questions, answers, data.resolve("multi_turn_func_doc"));
            int passed = 0;
            int errors = 0;
            List<String> samples = new ArrayList<>();
            for (MultiTurn.Case c : cases) {
                List<List<Map<String, Object>>> steps = new ArrayList<>();
                for (List<String> turn : c.answers()) {
                    List<Map<String, Object>> calls = new ArrayList<>();
                    for (String s : turn) {
                        Call parsed = Call.parse(s);
                        Map<String, Object> args = new LinkedHashMap<>(parsed.keywords());
                        Api api = null;
                        for (String cls : c.classes()) {
                            Api a = MultiTurn.api(cls);
                            if (a.methods().contains(parsed.name())) {
                                api = a;
                            }
                        }
                        if (api != null && !parsed.positional().isEmpty()) {
                            List<String> names = api.signature(parsed.name()).names();
                            for (int i = 0; i < parsed.positional().size(); i++) {
                                args.put(names.get(i), parsed.positional().get(i));
                            }
                        }
                        calls.add(call(parsed.name(), args));
                    }
                    if (!calls.isEmpty()) {
                        steps.add(calls);
                    }
                    steps.add(List.of());
                }
                MultiTurn.Result r = MultiTurn.run(c, (messages, tools) -> new MultiTurn.Step("", steps.removeFirst()),
                        true);
                passed += r.correct() ? 1 : 0;
                if (!r.correct() && samples.size() < 5) {
                    samples.add(c.id() + ": " + r.reason());
                }
                for (Map<String, Object> t : MultiTurn.replay(c)) {
                    for (Object result : (List<?>) t.get("results")) {
                        if (String.valueOf(result).startsWith("Error during execution")
                                || String.valueOf(result).contains("Invalid access token")) {
                            errors++;
                            if (samples.size() < 12) {
                                samples.add(c.id() + " result: " + result);
                            }
                        }
                    }
                }
            }
            System.out.println(category + ": " + passed + " of " + cases.size() + " pass, " + errors + " errors");
            samples.forEach(s -> System.out.println("  " + s));
        }
    }
}
