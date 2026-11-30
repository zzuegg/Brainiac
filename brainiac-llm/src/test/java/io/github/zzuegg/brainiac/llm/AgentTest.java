package io.github.zzuegg.brainiac.llm;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.zzuegg.brainiac.io.Json;
import io.github.zzuegg.brainiac.io.PretrainedTokenizer;
import io.github.zzuegg.brainiac.tensor.Shape;
import io.github.zzuegg.brainiac.tensor.Tensor;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.junit.jupiter.api.Test;

class AgentTest {

    /** Printable ASCII and a newline, then an end token. */
    private static final int VOCAB = 96 + 1;
    static final int END = 96;

    private static int id(char c) {
        return c == '\n' ? 95 : c - 32;
    }

    static PretrainedTokenizer tokenizer() {
        Map<String, Object> vocab = new LinkedHashMap<>();
        for (char c = 32; c < 127; c++) {
            vocab.put(String.valueOf(c), id(c));
        }
        vocab.put("\n", 95);
        Map<String, Object> root = Map.of("model", Map.of("type", "BPE", "vocab", vocab, "merges", List.of()),
                "added_tokens", List.of(Map.of("id", END, "content", "<end>", "special", true)));
        return PretrainedTokenizer.fromJson(Json.write(root), Map.of("eos_token", "<end>", "chat_template",
                "{% if tools %}[{{ tools | length }} tools]{% endif %}{% for m in messages %}{{ m['role'] }}: "
                        + "{{ m['content'] }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"));
    }

    /** Writes scripted turns, one per reading from scratch, and remembers the prompts. */
    static final class Scripted implements LanguageModel {
        final List<String> turns;
        final List<Integer> promptLengths = new ArrayList<>();
        int turn;

        Scripted(List<String> turns) {
            this.turns = turns;
        }

        @Override
        public int vocabSize() {
            return VOCAB;
        }

        @Override
        public State newState(int batch) {
            return new Script(turns.get(turn++));
        }

        @Override
        public Tensor next(State state, int[][] tokens, boolean[][] padding) {
            Script s = (Script) state;
            if (s.length == 0) {
                promptLengths.add(tokens[0].length);
            }
            s.length += tokens[0].length;
            s.at++;
            float[] logits = new float[VOCAB];
            logits[s.at < s.text.length() ? id(s.text.charAt(s.at)) : END] = 60;   // certain at any temperature
            return Tensor.of(Shape.of(1, VOCAB), logits);
        }
    }

    private static final class Script implements LanguageModel.State {
        final String text;
        int at = -1;
        int length;

        Script(String text) {
            this.text = text;
        }

        @Override
        public int length() {
            return length;
        }

        @Override
        public LanguageModel.State select(int[] rows) {
            return this;
        }
    }

    @Test
    void callsToolsUntilTheModelAnswers() {
        PretrainedTokenizer tok = tokenizer();
        Scripted model = new Scripted(List.of(
                "Let me check.<tool_call>{\"name\": \"weather\", \"arguments\": {\"city\": \"Vienna\"}}</tool_call>",
                "{\"name\": \"add\", \"arguments\": \"{\\\"a\\\": 2, \\\"b\\\": 19}\"}",
                "It is 21 C in Vienna."));
        List<String> seen = new ArrayList<>();
        Agent.Tool weather = new Agent.Tool("weather", "temperature", null, args -> {
            seen.add("weather " + args.get("city"));
            return "19 C";
        });
        Agent.Tool add = new Agent.Tool("add", "adds", null, args -> {
            long sum = ((Number) args.get("a")).longValue() + ((Number) args.get("b")).longValue();
            seen.add("add " + sum);
            return String.valueOf(sum);
        });
        Agent agent = new Agent(new Generator(model, tok), tok, List.of(weather, add), Generator.Options.greedy(200));
        Agent.Result r = agent.run(List.of(Map.of("role", "user", "content", "How warm is Vienna?")), 5);
        assertTrue(r.finished());
        assertEquals("It is 21 C in Vienna.", r.answer());
        assertEquals(2, r.toolCalls());
        assertEquals(List.of("weather Vienna", "add 21"), seen);
        assertEquals(List.of("user", "assistant", "tool", "assistant", "tool", "assistant"),
                r.messages().stream().map(m -> m.get("role")).toList());
        assertEquals("Let me check.", r.messages().get(1).get("content"));
        assertEquals("19 C", r.messages().get(2).get("content"));
        assertTrue(model.promptLengths.get(1) > model.promptLengths.get(0));
    }

    @Test
    void stopsAtTheStepLimitAndReportsUnknownTools() {
        PretrainedTokenizer tok = tokenizer();
        Scripted model = new Scripted(List.of("<tool_call>{\"name\": \"nope\", \"arguments\": {}}</tool_call>"));
        Agent agent = new Agent(new Generator(model, tok), tok, List.of(), Generator.Options.greedy(100));
        Agent.Result r = agent.run(List.of(Map.of("role", "user", "content", "x")), 1);
        assertFalse(r.finished());
        assertEquals("error: no tool named nope", r.messages().get(2).get("content"));
    }

    @Test
    void readsTheCallsSmallLocalModelsWrite() {
        Set<String> known = Set.of("list_files", "read_file");
        Map<String, Object> call = Map.of("name", "list_files", "arguments", Map.of("path", "src"));
        // strict forms
        assertEquals(List.of(call), Agent.calls("<tool_call>{\"name\": \"list_files\", \"arguments\": {\"path\": \"src\"}}</tool_call>"));
        assertEquals(List.of(call), Agent.calls("{\"name\": \"list_files\", \"parameters\": {\"path\": \"src\"}}"));
        assertEquals(List.of(), Agent.calls("Here is an example: {\"name\": \"list_files\", \"arguments\": {}} and more"),
                "without the tools' names, JSON inside prose is not a call");
        // a missing end tag, a fence inside the tag
        assertEquals(List.of(call), Agent.calls("<tool_call>\n```json\n{\"name\": \"list_files\", \"arguments\": {\"path\": \"src\"}}\n```"));
        // JSON in a fence, after words
        Agent.Parsed p = Agent.read("I will list the files.\n```json\n{\"name\": \"list_files\", \"parameters\": {\"path\": \"src\"}}\n```", known);
        assertEquals(List.of(call), p.calls());
        assertEquals("I will list the files.", p.content());
        // other keys, wrappers, lists, no arguments, prefixed names
        assertEquals(List.of(call), Agent.read("{\"function\": {\"name\": \"list_files\", \"arguments\": \"{\\\"path\\\": \\\"src\\\"}\"}}", known).calls());
        assertEquals(List.of(call), Agent.read("{\"tool\": \"list_files\", \"args\": {\"path\": \"src\"}}", known).calls());
        assertEquals(List.of(Map.of("name", "read_file", "arguments", Map.of())),
                Agent.read("{\"name\": \"default_api.read_file\"}", known).calls());
        assertEquals(2, Agent.read("[{\"name\": \"list_files\", \"arguments\": {}}, {\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"}}]", known).calls().size());
        assertEquals(List.of(), Agent.read("{\"name\": \"format_disk\", \"arguments\": {}} in a sentence", known).calls(),
                "unknown tools outside the tags are words");
        // Python-style calls, as Gemma writes them
        Agent.Parsed py = Agent.read("```tool_code\nprint(default_api.list_files(path='src'))\n```", known);
        assertEquals(List.of(call), py.calls());
        assertEquals("", py.content());
        assertEquals(List.of(Map.of("name", "read_file", "arguments", Map.of("path", "a.txt", "lines", 5L, "all", true))),
                Agent.read("[read_file(path=\"a.txt\", lines=5, all=True)]", known).calls().stream()
                        .map(c -> Map.of("name", c.get("name"), "arguments", c.get("arguments"))).toList());
        assertEquals(List.of(), Agent.read("You could use list_files(path='src') for that.", known).calls());
        assertEquals("Plain answer.", Agent.read("Plain answer.", known).content());
    }

    @Test
    void readsQwen35XmlCalls() {
        String turn = "Let me check both.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nNew York, NY\n</parameter>\n"
                + "<parameter=days>\n3\n</parameter>\n<parameter=units>\n[\"c\", \"f\"]\n</parameter>\n</function>\n</tool_call>\n"
                + "<tool_call>\n<function=get_time>\n<parameter=zone>\nEST\n</parameter>\n<parameter=exact>\nTrue\n</parameter>\n"
                + "</function>\n</tool_call>";
        Agent.Parsed p = Agent.read(turn, null);
        assertEquals(2, p.calls().size());
        assertEquals("get_weather", p.calls().get(0).get("name"));
        assertEquals(Map.of("city", "New York, NY", "days", 3L, "units", List.of("c", "f")), p.calls().get(0).get("arguments"));
        assertEquals(Map.of("zone", "EST", "exact", true), p.calls().get(1).get("arguments"));
        assertEquals("Let me check both.", p.content());
        // without the end tags, and without the tags around it
        assertEquals(List.of(Map.of("name", "f", "arguments", Map.of("a", "x\ny"))),
                Agent.calls("<tool_call>\n<function=f>\n<parameter=a>\nx\ny\n</parameter>\n"));
        assertEquals(List.of(Map.of("name", "f", "arguments", Map.of())), Agent.calls("<function=f>\n</function>"));
    }
}
