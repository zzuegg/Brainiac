package io.github.zzuegg.brainiac.llm;

import io.github.zzuegg.brainiac.io.Json;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

/**
 * Scores function calling as the Berkeley Function Calling Leaderboard (BFCL v3) scores its
 * single-turn categories: the calls a model writes are compared with the possible answers
 * argument by argument (BFCL's AST checker), not run.
 *
 * <pre>{@code
 * List<FunctionCalling.Case> cases = FunctionCalling.load(
 *         Path.of("BFCL_v3_simple.json"), Path.of("possible_answer/BFCL_v3_simple.json"));
 * for (FunctionCalling.Case c : cases) {
 *     String prompt = tokenizer.applyChatTemplate(c.messages(), true, Map.of("tools", FunctionCalling.tools(c)));
 *     List<Map<String, Object>> calls = Agent.read(generator.generate(prompt, options), c.names()).calls();
 *     FunctionCalling.Verdict v = FunctionCalling.check(c, calls);
 * }
 * }</pre>
 *
 * <p>The rules follow BFCL's checker for Python functions: the right function (with
 * {@code .} and {@code _} in names alike, as BFCL renames functions for native tool calls),
 * every required argument and no unknown one, each value of the declared type (a whole number
 * counts as a float) and among the possible values, an optional argument left out only where
 * {@code ""} is among them, and strings compared without case, spaces and {@code ,./-_*^}.
 * Parallel categories need one call per expected call, in any order; {@code irrelevance}
 * cases expect no call and {@code live_relevance} cases at least one.
 */
public final class FunctionCalling {

    private FunctionCalling() {
    }

    /**
     * One test.
     *
     * @param id BFCL's id, which starts with its category, such as {@code parallel_multiple_7}
     * @param messages the conversation, ending with the user's turn
     * @param functions the functions offered, as BFCL declares them
     * @param answers the expected calls, each {@code {function: {argument: [possible values]}}},
     *     or null where any call (relevance) or none (irrelevance) is expected
     */
    public record Case(String id, List<Map<String, Object>> messages, List<Map<String, Object>> functions,
            List<Map<String, Object>> answers) {

        /**
         * @return the functions' names
         */
        public java.util.Set<String> names() {
            java.util.Set<String> out = new java.util.LinkedHashSet<>();
            for (Map<String, Object> f : functions) {
                out.add(String.valueOf(f.get("name")));
            }
            return out;
        }

        /**
         * @return the category, the id without its number
         */
        public String category() {
            int cut = id.length();
            while (cut > 0 && (Character.isDigit(id.charAt(cut - 1)) || id.charAt(cut - 1) == '-')) {
                cut--;
            }
            return cut > 0 && id.charAt(cut - 1) == '_' ? id.substring(0, cut - 1) : id.substring(0, cut);
        }
    }

    /**
     * Whether a test was passed.
     *
     * @param correct whether the calls were right
     * @param reason why not, or empty
     */
    public record Verdict(boolean correct, String reason) {

        static final Verdict OK = new Verdict(true, "");

        static Verdict no(String reason) {
            return new Verdict(false, reason);
        }
    }

    /**
     * Reads a BFCL category: its questions in JSON lines, and its possible answers.
     *
     * @param questions the file of questions, such as {@code BFCL_v3_simple.json}
     * @param answers the file of possible answers, or null for the relevance categories
     * @return the tests in the file's order
     * @throws IOException if a file cannot be read
     */
    public static List<Case> load(Path questions, Path answers) throws IOException {
        Map<String, List<Map<String, Object>>> truth = new HashMap<>();
        if (answers != null) {
            for (String line : Files.readAllLines(answers, StandardCharsets.UTF_8)) {
                if (line.isBlank()) {
                    continue;
                }
                Map<String, Object> o = Json.object(Json.parse(line));
                List<Map<String, Object>> calls = new ArrayList<>();
                for (Object c : Json.array(o.get("ground_truth"))) {
                    calls.add(Json.object(c));
                }
                truth.put(String.valueOf(o.get("id")), calls);
            }
        }
        List<Case> out = new ArrayList<>();
        for (String line : Files.readAllLines(questions, StandardCharsets.UTF_8)) {
            if (line.isBlank()) {
                continue;
            }
            Map<String, Object> o = Json.object(Json.parse(line));
            String id = String.valueOf(o.get("id"));
            List<Object> question = Json.array(o.get("question"));
            // [[turn messages]] in v3; a flat list of messages in older files
            List<Object> turn = !question.isEmpty() && question.getFirst() instanceof List<?> l
                    ? Json.array(l) : question;
            List<Map<String, Object>> messages = new ArrayList<>();
            for (Object m : turn) {
                messages.add(new LinkedHashMap<>(Json.object(m)));
            }
            List<Map<String, Object>> functions = new ArrayList<>();
            Object fs = o.get("function");
            for (Object f : fs instanceof List<?> list ? list : List.of(fs)) {
                functions.add(Json.object(f));
            }
            out.add(new Case(id, messages, functions, answers == null ? null : truth.get(id)));
        }
        return out;
    }

    /**
     * The functions as a chat template's {@code tools}, as BFCL offers them to models with
     * native tool calls: OpenAI's {@code {"type": "function", "function": {...}}} with JSON
     * Schema types ({@code dict} as {@code object}, {@code float} as {@code number},
     * {@code tuple} as {@code array}, {@code any} as {@code string}) and a note that the
     * functions are Python's.
     *
     * @param c the test
     * @return the tools
     */
    public static List<Map<String, Object>> tools(Case c) {
        List<Map<String, Object>> out = new ArrayList<>();
        for (Map<String, Object> f : c.functions()) {
            Map<String, Object> fn = new LinkedHashMap<>();
            fn.put("name", f.get("name"));
            String description = f.get("description") instanceof String s ? s : "";
            fn.put("description", description + " Note that the provided function is in Python 3 syntax.");
            fn.put("parameters", f.get("parameters") == null ? Map.of("type", "object", "properties", Map.of())
                    : jsonSchema(f.get("parameters")));
            Map<String, Object> tool = new LinkedHashMap<>();
            tool.put("type", "function");
            tool.put("function", fn);
            out.add(tool);
        }
        return out;
    }

    private static Object jsonSchema(Object schema) {
        if (schema instanceof Map<?, ?> m) {
            Map<String, Object> out = new LinkedHashMap<>();
            for (Map.Entry<?, ?> e : m.entrySet()) {
                String key = String.valueOf(e.getKey());
                Object v = e.getValue();
                if (key.equals("type") && v instanceof String t) {
                    out.put(key, switch (t) {
                        case "dict" -> "object";
                        case "float" -> "number";
                        case "tuple" -> "array";
                        case "any" -> "string";
                        default -> t;
                    });
                } else if (key.equals("properties") && v instanceof Map<?, ?> props) {
                    Map<String, Object> p = new LinkedHashMap<>();
                    for (Map.Entry<?, ?> pe : props.entrySet()) {
                        p.put(String.valueOf(pe.getKey()), jsonSchema(pe.getValue()));
                    }
                    out.put(key, p);
                } else if (key.equals("items")) {
                    out.put(key, jsonSchema(v));
                } else {
                    out.put(key, v);
                }
            }
            return out;
        }
        return schema;
    }

    /**
     * Checks the calls a model wrote for a test.
     *
     * @param c the test
     * @param calls the calls, each {@code {"name": ..., "arguments": {...}}}, as
     *     {@link Agent#read} finds them
     * @return whether they are right, and why not
     */
    public static Verdict check(Case c, List<Map<String, Object>> calls) {
        String category = c.category();
        if (c.answers() == null) {
            if (category.contains("irrelevance")) {
                return calls.isEmpty() ? Verdict.OK : Verdict.no("called a function where none fits");
            }
            return calls.isEmpty() ? Verdict.no("no call") : Verdict.OK;
        }
        List<Map<String, Object>> expected = c.answers();
        if (category.contains("parallel")) {
            if (calls.size() != expected.size()) {
                return Verdict.no(calls.size() + " calls, expected " + expected.size());
            }
            boolean[] used = new boolean[calls.size()];
            for (Map<String, Object> want : expected) {
                Verdict last = Verdict.no("no call matches " + want.keySet());
                boolean found = false;
                for (int i = 0; i < calls.size() && !found; i++) {
                    if (used[i]) {
                        continue;
                    }
                    Verdict v = one(c, want, calls.get(i));
                    if (v.correct()) {
                        used[i] = true;
                        found = true;
                    } else if (sameName(name(want), String.valueOf(calls.get(i).get("name")))) {
                        last = v;
                    }
                }
                if (!found) {
                    return last;
                }
            }
            return Verdict.OK;
        }
        if (calls.size() != 1) {
            return Verdict.no(calls.size() + " calls, expected 1");
        }
        return one(c, expected.getFirst(), calls.getFirst());
    }

    private static String name(Map<String, Object> want) {
        return want.keySet().iterator().next();
    }

    private static boolean sameName(String a, String b) {
        return a.replace('.', '_').equals(b.replace('.', '_'));
    }

    // one call against one expected call
    private static Verdict one(Case c, Map<String, Object> want, Map<String, Object> call) {
        String expectedName = name(want);
        String got = String.valueOf(call.get("name"));
        if (!sameName(expectedName, got)) {
            return Verdict.no("called " + got + ", expected " + expectedName);
        }
        Map<String, Object> function = null;
        for (Map<String, Object> f : c.functions()) {
            if (sameName(String.valueOf(f.get("name")), expectedName)) {
                function = f;
            }
        }
        Map<String, Object> parameters = function != null && function.get("parameters") instanceof Map<?, ?> p
                ? Json.object(p) : Map.of();
        Map<String, Object> properties = parameters.get("properties") instanceof Map<?, ?> p ? Json.object(p) : Map.of();
        List<Object> required = parameters.get("required") instanceof List<?> r ? Json.array(r) : List.of();
        Map<String, Object> possible = Json.object(want.get(expectedName));
        Map<String, Object> args = call.get("arguments") instanceof Map<?, ?> a ? Json.object(a) : Map.of();
        for (Object r : required) {
            if (!args.containsKey(String.valueOf(r))) {
                return Verdict.no("missing required argument " + r);
            }
        }
        for (Map.Entry<String, Object> e : args.entrySet()) {
            String key = e.getKey();
            if (!possible.containsKey(key)) {
                return Verdict.no("unexpected argument " + key);
            }
            Map<String, Object> schema = properties.get(key) instanceof Map<?, ?> s ? Json.object(s) : Map.of();
            String type = schema.get("type") instanceof String t ? t : "any";
            Object value = e.getValue();
            if (type.equals("string") && (value instanceof Number || value instanceof Boolean)) {
                value = String.valueOf(value);   // XML arguments come untyped
            }
            if ((type.equals("float") || type.equals("number")) && (value instanceof Long || value instanceof Integer)) {
                value = ((Number) value).doubleValue();
            }
            if (!ofType(value, type)) {
                return Verdict.no("argument " + key + " is not of type " + type + ": " + Json.write(value));
            }
            boolean any = false;
            for (Object allowed : Json.array(possible.get(key))) {
                if (!"".equals(allowed) && matches(value, allowed)) {
                    any = true;
                    break;
                }
            }
            if (!any) {
                return Verdict.no("argument " + key + " = " + Json.write(value) + ", expected one of "
                        + Json.write(possible.get(key)));
            }
        }
        for (Map.Entry<String, Object> e : possible.entrySet()) {
            if (!args.containsKey(e.getKey()) && !Json.array(e.getValue()).contains("")) {
                return Verdict.no("missing argument " + e.getKey());
            }
        }
        return Verdict.OK;
    }

    private static boolean ofType(Object value, String type) {
        return switch (type) {
            case "string" -> value instanceof String;
            case "integer" -> value instanceof Long || value instanceof Integer;
            case "float", "number" -> value instanceof Double || value instanceof Float;
            case "boolean" -> value instanceof Boolean;
            case "array", "tuple" -> value instanceof List<?>;
            case "dict", "object" -> value instanceof Map<?, ?>;
            default -> true;
        };
    }

    // a value against one possible value; a possible dictionary holds lists of possible values
    private static boolean matches(Object value, Object allowed) {
        if (value instanceof String s && allowed instanceof String a) {
            return standard(s).equals(standard(a));
        }
        if (value instanceof Boolean || allowed instanceof Boolean) {
            return Objects.equals(value, allowed);
        }
        if (value instanceof Number n && allowed instanceof Number a) {
            return n.doubleValue() == a.doubleValue();
        }
        if (value instanceof List<?> l && allowed instanceof List<?> a) {
            if (l.size() != a.size()) {
                return false;
            }
            for (int i = 0; i < l.size(); i++) {
                if (!matches(l.get(i), a.get(i))) {
                    return false;
                }
            }
            return true;
        }
        if (value instanceof Map<?, ?> m && allowed instanceof Map<?, ?> a) {
            for (Map.Entry<?, ?> e : m.entrySet()) {
                if (!a.containsKey(e.getKey())) {
                    return false;
                }
                Object options = a.get(e.getKey());
                boolean any = false;
                for (Object o : options instanceof List<?> list ? list : List.of(options)) {
                    if (matches(e.getValue(), o)) {
                        any = true;
                        break;
                    }
                }
                if (!any) {
                    return false;
                }
            }
            for (Map.Entry<?, ?> e : a.entrySet()) {
                if (!m.containsKey(e.getKey())
                        && !(e.getValue() instanceof List<?> list && list.contains(""))) {
                    return false;
                }
            }
            return true;
        }
        return value == null && allowed == null;
    }

    // as BFCL compares strings: no case, spaces or ,./-_*^, and ' as "
    private static String standard(String s) {
        return s.replaceAll("[ ,./\\-_*^]", "").toLowerCase(Locale.ROOT).replace('\'', '"');
    }
}
