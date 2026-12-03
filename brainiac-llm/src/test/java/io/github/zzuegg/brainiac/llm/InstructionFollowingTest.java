package io.github.zzuegg.brainiac.llm;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class InstructionFollowingTest {

    @TempDir
    Path dir;

    private static boolean f(String id, Map<String, Object> args, String value) {
        return InstructionFollowing.follows(id, args, value, "");
    }

    @Test
    void loadsAndChecksStrictlyAndLoosely() throws IOException {
        Path file = dir.resolve("input_data.jsonl");
        Files.writeString(file, "{\"key\": 7, \"prompt\": \"Write a title.\", \"instruction_id_list\": "
                + "[\"detectable_format:title\", \"punctuation:no_comma\"], \"kwargs\": [{\"num_words\": null}, {}]}\n");
        InstructionFollowing.Prompt p = InstructionFollowing.load(file).getFirst();
        assertEquals(7, p.key());
        assertEquals(Map.of(), p.arguments().getFirst());
        assertArrayEquals(new boolean[] {true, false}, InstructionFollowing.check(p, "<<Rain>>\nIt rains, a lot.", false));
        // loosely the last line may go
        assertArrayEquals(new boolean[] {true, true}, InstructionFollowing.check(p, "<<Rain>>\nIt rains, a lot.", true));
    }

    @Test
    void checksEachKindOfInstruction() {
        assertTrue(f("keywords:existence", Map.of("keywords", List.of("rain", "cloud")), "Rain from a Cloud."));
        assertTrue(f("keywords:frequency", Map.of("keyword", "sun", "frequency", 2L, "relation", "at least"), "sun SUN"));
        assertFalse(f("keywords:frequency", Map.of("keyword", "sun", "frequency", 2L, "relation", "less than"), "sun SUN"));
        assertFalse(f("keywords:forbidden_words", Map.of("forbidden_words", List.of("bad")), "Not Bad."));
        assertTrue(f("keywords:forbidden_words", Map.of("forbidden_words", List.of("bad")), "badge"));
        assertTrue(f("keywords:letter_frequency", Map.of("letter", "z", "let_frequency", 3L, "let_relation", "at least"), "Zzz"));
        assertTrue(f("length_constraints:number_words", Map.of("num_words", 5L, "relation", "less than"), "one two, three-four"));
        assertEquals(3, InstructionFollowing.sentences("Dr. Smith paid 3.5 dollars. Why? Because!"));
        assertTrue(f("length_constraints:number_paragraphs", Map.of("num_paragraphs", 2L), "a\n***\nb"));
        assertFalse(f("length_constraints:number_paragraphs", Map.of("num_paragraphs", 2L), "a\n***\n\n***\nb"));
        assertTrue(f("length_constraints:nth_paragraph_first_word", Map.of("num_paragraphs", 2L, "nth_paragraph", 2L,
                "first_word", "then"), "First.\n\n\"Then, more."));
        assertTrue(f("detectable_content:number_placeholders", Map.of("num_placeholders", 2L), "[name] at [address]"));
        assertTrue(f("detectable_content:postscript", Map.of("postscript_marker", "P.S."), "Hi.\n\nP.S. bye"));
        assertTrue(f("detectable_format:number_bullet_lists", Map.of("num_bullets", 2L), "* a\n- b\n**bold**"));
        assertTrue(f("detectable_format:constrained_response", Map.of(), "My answer is maybe."));
        assertTrue(f("detectable_format:number_highlighted_sections", Map.of("num_highlights", 2L), "*one* and **two**"));
        assertTrue(f("detectable_format:multiple_sections", Map.of("section_spliter", "Section", "num_sections", 2L),
                "Section 1\na\nSection 2\nb"));
        assertTrue(f("detectable_format:json_format", Map.of(), "```json\n{\"a\": 1}\n```"));
        assertFalse(f("detectable_format:json_format", Map.of(), "{a: 1}"));
        assertTrue(f("combination:two_responses", Map.of(), "one\n******\ntwo"));
        assertTrue(f("combination:repeat_prompt", Map.of("prompt_to_repeat", "Say hi"), "say HI. Hi!"));
        assertTrue(f("startend:end_checker", Map.of("end_phrase", "Any questions?"), "Done. Any questions?\""));
        assertTrue(f("startend:quotation", Map.of(), " \"quoted\" "));
        assertTrue(f("change_case:capital_word_frequency", Map.of("capital_frequency", 2L, "capital_relation", "at least"),
                "THE big DOG"));
        assertTrue(f("change_case:english_capital", Map.of(), "THIS IS THE ANSWER AND IT IS LOUD."));
        assertTrue(f("change_case:english_lowercase", Map.of(), "this is the answer and it is quiet."));
        assertFalse(f("punctuation:no_comma", Map.of(), "a, b"));
    }

    @Test
    void tellsLanguages() {
        assertEquals("en", InstructionFollowing.language("The cat is on the mat and it is happy."));
        assertEquals("de", InstructionFollowing.language("Die Katze ist nicht auf der Matte und das ist gut."));
        assertEquals("ko", InstructionFollowing.language("안녕하세요 반갑습니다"));
        assertEquals("ru", InstructionFollowing.language("Это был хороший день."));
        assertEquals("hi", InstructionFollowing.language("यह एक अच्छा दिन है"));
        assertTrue(f("language:response_language", Map.of("language", "it"), "Il gatto è sul tappeto e non della casa."));
    }
}
