package io.github.zzuegg.brainiac.llm.bfcl;

import io.github.zzuegg.brainiac.io.Json;
import io.github.zzuegg.brainiac.llm.FunctionCalling;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.BiFunction;

/**
 * BFCL's multi-turn categories (base, miss_func, miss_param, long_context): a model works a
 * simulated file system, trading account, travel agency, messenger and so on over several user
 * turns, calling functions and reading their results until it answers without a call. After
 * each turn, the expected calls run on a second copy of the APIs; the turn passes when every API
 * ends in the same state and the model's results so far include every expected result. A test
 * passes when every turn does. The APIs are BFCL's Python classes ported to Java (Apache
 * License 2.0), down to the random ids they hand out, which the expected calls name.
 */
public final class MultiTurn {

    /** What BFCL tells a model when the functions a turn missed are added. */
    public static final String MORE_FUNCTIONS = "I have updated some more functions you can choose from. What about now?";

    /** BFCL's limit of model steps within one turn. */
    public static final int MAX_STEPS = 20;

    private MultiTurn() {
    }

    /**
     * One test.
     *
     * @param id BFCL's id, such as {@code multi_turn_base_7}
     * @param turns each turn's user messages (empty where held-back functions arrive)
     * @param config each API's starting state
     * @param classes the APIs in play, by BFCL's class names
     * @param functions the functions offered from the start
     * @param held functions offered only from a turn on (miss_func), by turn
     * @param answers each turn's expected calls, in Python syntax
     */
    public record Case(String id, List<List<Map<String, Object>>> turns, Map<String, Object> config,
            List<String> classes, List<Map<String, Object>> functions, Map<Integer, List<Map<String, Object>>> held,
            List<List<String>> answers) {

        /**
         * @return the category, such as {@code multi_turn_base}
         */
        public String category() {
            return id.substring(0, id.lastIndexOf('_'));
        }

        boolean longContext() {
            return id.contains("long_context") || id.contains("composite");
        }
    }

    /**
     * A model's step: what it wrote, and its calls, each {@code {"name": ..., "arguments": {...}}}
     * (none ends the turn).
     *
     * @param text the text
     * @param calls the calls
     */
    public record Step(String text, List<Map<String, Object>> calls) {
    }

    /**
     * How a test went.
     *
     * @param id the test
     * @param correct whether every turn passed
     * @param reason why not, or empty
     * @param turns the turns the model took (it stops at the first that fails)
     * @param steps the model's steps in all
     * @param messages the conversation
     */
    public record Result(String id, boolean correct, String reason, int turns, int steps,
            List<Map<String, Object>> messages) {
    }

    private static final Map<String, String> DOCS = Map.of("GorillaFileSystem", "gorilla_file_system.json",
            "MathAPI", "math_api.json", "MessageAPI", "message_api.json", "TwitterAPI", "posting_api.json",
            "TicketAPI", "ticket_api.json", "TradingBot", "trading_bot.json", "TravelAPI", "travel_booking.json",
            "VehicleControlAPI", "vehicle_control.json");

    static Api api(String className) {
        return switch (className) {
            case "GorillaFileSystem" -> new FileSystemApi();
            case "MathAPI" -> new MathApi();
            case "MessageAPI" -> new MessageApi();
            case "TwitterAPI" -> new TwitterApi();
            case "TicketAPI" -> new TicketApi();
            case "TradingBot" -> new TradingApi();
            case "TravelAPI" -> new TravelApi();
            case "VehicleControlAPI" -> new VehicleApi();
            default -> throw new IllegalArgumentException("no API " + className);
        };
    }

    /**
     * Reads a multi-turn category.
     *
     * @param questions the questions, such as {@code BFCL_v3_multi_turn_base.json}
     * @param answers the expected calls, such as {@code possible_answer/BFCL_v3_multi_turn_base.json}
     * @param docs the directory of the APIs' function docs ({@code multi_turn_func_doc})
     * @return the tests in the file's order
     * @throws IOException if a file cannot be read
     */
    public static List<Case> load(Path questions, Path answers, Path docs) throws IOException {
        Map<String, List<List<String>>> truth = new HashMap<>();
        for (String line : Files.readAllLines(answers, StandardCharsets.UTF_8)) {
            if (line.isBlank()) {
                continue;
            }
            Map<String, Object> o = Json.object(Json.parse(line));
            List<List<String>> turns = new ArrayList<>();
            for (Object t : Json.array(o.get("ground_truth"))) {
                List<String> calls = new ArrayList<>();
                for (Object c : Json.array(t)) {
                    calls.add(String.valueOf(c));
                }
                turns.add(calls);
            }
            truth.put(String.valueOf(o.get("id")), turns);
        }
        Map<String, List<Map<String, Object>>> docCache = new HashMap<>();
        List<Case> out = new ArrayList<>();
        for (String line : Files.readAllLines(questions, StandardCharsets.UTF_8)) {
            if (line.isBlank()) {
                continue;
            }
            Map<String, Object> o = Json.object(Json.parse(line));
            String id = String.valueOf(o.get("id"));
            List<List<Map<String, Object>>> turns = new ArrayList<>();
            for (Object t : Json.array(o.get("question"))) {
                List<Map<String, Object>> messages = new ArrayList<>();
                for (Object m : Json.array(t)) {
                    messages.add(Json.object(m));
                }
                turns.add(messages);
            }
            List<String> classes = new ArrayList<>();
            for (Object c : Json.array(o.get("involved_classes"))) {
                classes.add(String.valueOf(c));
            }
            List<Map<String, Object>> functions = new ArrayList<>();
            for (String c : classes) {
                List<Map<String, Object>> doc = docCache.get(c);
                if (doc == null) {
                    doc = new ArrayList<>();
                    for (String l : Files.readAllLines(docs.resolve(DOCS.get(c)), StandardCharsets.UTF_8)) {
                        if (!l.isBlank()) {
                            doc.add(Json.object(Json.parse(l)));
                        }
                    }
                    docCache.put(c, doc);
                }
                functions.addAll(doc);
            }
            Map<Integer, List<Map<String, Object>>> held = new LinkedHashMap<>();
            if (o.get("missed_function") instanceof Map<?, ?> missed) {
                for (Map.Entry<?, ?> e : missed.entrySet()) {
                    List<Map<String, Object>> fs = new ArrayList<>();
                    for (Object name : Json.array(e.getValue())) {
                        for (int i = 0; i < functions.size(); i++) {
                            if (name.equals(functions.get(i).get("name"))) {
                                fs.add(functions.remove(i));
                                break;
                            }
                        }
                    }
                    held.put(Integer.parseInt(String.valueOf(e.getKey())), fs);
                }
            }
            Map<String, Object> config = o.get("initial_config") instanceof Map<?, ?> m ? Json.object(m) : Map.of();
            out.add(new Case(id, turns, config, classes, functions, held, truth.get(id)));
        }
        return out;
    }

    /**
     * The functions as a chat template's tools, as BFCL offers them (see
     * {@link FunctionCalling#tools}).
     *
     * @param functions the functions, as BFCL declares them
     * @return the tools
     */
    public static List<Map<String, Object>> tools(List<Map<String, Object>> functions) {
        return FunctionCalling.tools(new FunctionCalling.Case("multi_turn", List.of(), functions, null));
    }

    /** The APIs of a test, in their state, running calls as BFCL's executor does. */
    static final class Env {
        final Map<String, Api> apis = new LinkedHashMap<>();
        final Map<String, Api> byMethod = new HashMap<>();

        @SuppressWarnings("unchecked")
        Env(Case c) {
            for (String name : c.classes()) {
                Api api = api(name);
                if (!name.equals("MathAPI")) {
                    Object scenario = c.config().get(name);
                    api.load(scenario instanceof Map<?, ?> m ? (Map<String, Object>) Py.copy(m) : new LinkedHashMap<>(),
                            c.longContext());
                }
                apis.put(name, api);
                for (String m : api.methods()) {
                    byMethod.put(m, api);   // a later class's method of the same name wins, as in BFCL
                }
            }
        }

        String run(Call call) {
            try {
                if (Set.of("kill", "exit", "quit", "remove", "unlink", "popen", "Popen", "run").contains(call.name())) {
                    throw new Py.Error("Function call " + call.name() + " is not allowed.");
                }
                Api api = byMethod.get(call.name());
                if (api == null) {
                    throw new Py.Error("name '" + call.name() + "' is not defined");
                }
                return Py.result(api.call(call));
            } catch (Py.Error | ClassCastException | NullPointerException | IndexOutOfBoundsException
                    | IllegalArgumentException e) {
                return "Error during execution: " + (e instanceof Py.Error ? e.getMessage() : String.valueOf(e.getMessage()));
            }
        }

        String run(String source) {
            Call call;
            try {
                call = Call.parse(source);
            } catch (IllegalArgumentException e) {
                return "Error during execution: invalid syntax";
            }
            return run(call);
        }

        /** The first API whose state differs from {@code expected}'s, and how, or null. */
        String differs(Env expected) {
            for (Map.Entry<String, Api> e : expected.apis.entrySet()) {
                Map<String, Object> mine = apis.get(e.getKey()).state();
                for (Map.Entry<String, Object> attr : e.getValue().state().entrySet()) {
                    if (!Py.eq(mine.get(attr.getKey()), attr.getValue())) {
                        return e.getKey() + "." + attr.getKey() + ": model " + abbreviate(mine.get(attr.getKey()))
                                + ", expected " + abbreviate(attr.getValue());
                    }
                }
            }
            return null;
        }
    }

    private static String abbreviate(Object value) {
        String s = Py.repr(value);
        return s.length() > 300 ? s.substring(0, 300) + "..." : s;
    }

    /**
     * Runs a test: the model takes each turn, calling functions until it answers without one
     * (at most {@link #MAX_STEPS} steps), and each turn is checked as BFCL checks it.
     *
     * @param c the test
     * @param model the model's next step, given the conversation and the tools on offer
     * @param stopAtFailure whether to stop at the first turn that fails (the verdict is the
     *     same; BFCL runs them all)
     * @return how it went
     */
    public static Result run(Case c, BiFunction<List<Map<String, Object>>, List<Map<String, Object>>, Step> model,
            boolean stopAtFailure) {
        Env env = new Env(c);
        Env expected = new Env(c);
        List<Map<String, Object>> functions = new ArrayList<>(c.functions());
        List<Map<String, Object>> messages = new ArrayList<>();
        List<String> results = new ArrayList<>();
        String failure = null;
        int steps = 0;
        int turn = 0;
        for (; turn < c.turns().size(); turn++) {
            List<Map<String, Object>> asked = c.turns().get(turn);
            if (c.held().containsKey(turn)) {
                functions.addAll(c.held().get(turn));
                asked = List.of(message("user", MORE_FUNCTIONS));
            }
            messages.addAll(asked);
            List<Map<String, Object>> tools = tools(functions);
            boolean called = false;
            int step = 0;
            boolean forced = false;
            while (true) {
                Step s = model.apply(messages, tools);
                steps++;
                List<Map<String, Object>> calls = s.calls() == null ? List.of() : s.calls();
                Map<String, Object> reply = message("assistant", s.text() == null ? "" : s.text());
                if (calls.isEmpty()) {
                    messages.add(reply);
                    break;
                }
                List<Object> toolCalls = new ArrayList<>();
                for (int i = 0; i < calls.size(); i++) {
                    Map<String, Object> function = new LinkedHashMap<>();
                    function.put("name", calls.get(i).get("name"));
                    function.put("arguments", calls.get(i).get("arguments") instanceof Map<?, ?> m ? m : Map.of());
                    Map<String, Object> tc = new LinkedHashMap<>();
                    tc.put("id", "call_" + turn + "_" + step + "_" + i);
                    tc.put("type", "function");
                    tc.put("function", function);
                    toolCalls.add(tc);
                }
                reply.put("tool_calls", toolCalls);
                messages.add(reply);
                called = true;
                for (int i = 0; i < calls.size(); i++) {
                    @SuppressWarnings("unchecked")
                    Map<String, Object> args = calls.get(i).get("arguments") instanceof Map<?, ?> m
                            ? (Map<String, Object>) m : Map.of();
                    String r = env.run(Call.of(String.valueOf(calls.get(i).get("name")), args));
                    results.add(r);
                    Map<String, Object> tool = message("tool", r);
                    tool.put("tool_call_id", "call_" + turn + "_" + step + "_" + i);
                    tool.put("name", calls.get(i).get("name"));
                    messages.add(tool);
                }
                step++;
                if (step > MAX_STEPS) {
                    forced = true;
                    break;
                }
            }
            if (forced) {
                failure = "turn " + turn + ": forced to stop after " + MAX_STEPS + " steps";
                turn++;
                break;
            }
            List<String> answer = c.answers().get(turn);
            List<String> expectedResults = new ArrayList<>();
            for (String call : answer) {
                expectedResults.add(expected.run(call));
            }
            if (failure == null && !answer.isEmpty()) {
                if (!called) {
                    failure = "turn " + turn + ": no call where " + String.join(", ", answer) + " was expected";
                } else {
                    String diff = env.differs(expected);
                    if (diff != null) {
                        failure = "turn " + turn + ": state " + diff;
                    } else {
                        List<String> left = new ArrayList<>(results);
                        for (String r : expectedResults) {
                            if (!left.remove(r)) {
                                failure = "turn " + turn + ": missing result " + abbreviate(r);
                                break;
                            }
                        }
                    }
                }
            }
            if (failure != null && stopAtFailure) {
                turn++;
                break;
            }
        }
        return new Result(c.id(), failure == null, failure == null ? "" : failure, turn, steps, messages);
    }

    private static Map<String, Object> message(String role, String content) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("role", role);
        m.put("content", content);
        return m;
    }

    /**
     * Runs the expected calls of every turn on fresh APIs, for checking the port against BFCL's
     * own (each call's result as BFCL shows it, and each API's state after each turn).
     *
     * @param c the test
     * @return per turn: the results, then each API's attributes as Python's repr writes them
     */
    public static List<Map<String, Object>> replay(Case c) {
        Env env = new Env(c);
        List<Map<String, Object>> out = new ArrayList<>();
        for (List<String> turn : c.answers()) {
            List<Object> results = new ArrayList<>();
            for (String call : turn) {
                results.add(env.run(call));
            }
            Map<String, Object> states = new LinkedHashMap<>();
            env.apis.forEach((name, api) -> {
                Map<String, Object> attrs = new LinkedHashMap<>();
                api.state().forEach((k, v) -> attrs.put(k, Py.repr(v)));
                states.put(name, attrs);
            });
            Map<String, Object> t = new LinkedHashMap<>();
            t.put("results", results);
            t.put("states", states);
            out.add(t);
        }
        return out;
    }
}
