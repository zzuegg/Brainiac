package io.github.zzuegg.brainiac.llm;

import io.github.zzuegg.brainiac.io.Json;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Checks verifiable instructions as IFEval (Zhou et al., 2023) does: each prompt carries one
 * or more instructions such as "answer in fewer than 200 words" or "wrap the answer in JSON",
 * and each is checked by a rule, not judged by a model.
 *
 * <pre>{@code
 * for (InstructionFollowing.Prompt p : InstructionFollowing.load(Path.of("ifeval_input_data.jsonl"))) {
 *     String answer = generator.generate(tokenizer.applyChatTemplate(
 *             List.of(Map.of("role", "user", "content", p.prompt())), true), options);
 *     boolean[] strict = InstructionFollowing.check(p, answer, false);
 *     boolean[] loose = InstructionFollowing.check(p, answer, true);
 * }
 * }</pre>
 *
 * <p>The rules are IFEval's, with two approximations: sentences are split by a simpler rule
 * than its splitter, and the language of an answer is told by its script and common words
 * instead of {@code langdetect}. Loose checking also passes an answer that follows an
 * instruction once its first line, last line or both, or its {@code *}s, are left out.
 */
public final class InstructionFollowing {

    private InstructionFollowing() {
    }

    /**
     * One prompt.
     *
     * @param key IFEval's key
     * @param prompt the user's message
     * @param instructions the instructions' ids, such as {@code detectable_format:title}
     * @param arguments each instruction's arguments, without the unset ones
     */
    public record Prompt(long key, String prompt, List<String> instructions, List<Map<String, Object>> arguments) {
    }

    /**
     * Reads IFEval's {@code input_data.jsonl}.
     *
     * @param file the prompts in JSON lines
     * @return the prompts
     * @throws IOException if the file cannot be read
     */
    public static List<Prompt> load(Path file) throws IOException {
        List<Prompt> out = new ArrayList<>();
        for (String line : Files.readAllLines(file, StandardCharsets.UTF_8)) {
            if (line.isBlank()) {
                continue;
            }
            Map<String, Object> o = Json.object(Json.parse(line));
            List<String> ids = new ArrayList<>();
            for (Object id : Json.array(o.get("instruction_id_list"))) {
                ids.add(String.valueOf(id));
            }
            List<Map<String, Object>> args = new ArrayList<>();
            for (Object a : Json.array(o.get("kwargs"))) {
                Map<String, Object> set = new LinkedHashMap<>();
                Json.object(a).forEach((k, v) -> {
                    if (v != null) {
                        set.put(k, v);
                    }
                });
                args.add(set);
            }
            out.add(new Prompt(((Number) o.get("key")).longValue(), String.valueOf(o.get("prompt")), ids, args));
        }
        return out;
    }

    /**
     * Checks an answer.
     *
     * @param p the prompt
     * @param response the model's answer, without its thinking
     * @param loose whether to also try the answer without its first or last line or its
     *     {@code *}s
     * @return whether each instruction was followed
     */
    public static boolean[] check(Prompt p, String response, boolean loose) {
        List<String> variants = new ArrayList<>();
        variants.add(response);
        if (loose) {
            String[] lines = response.split("\n", -1);
            String noFirst = String.join("\n", java.util.Arrays.copyOfRange(lines, Math.min(1, lines.length), lines.length)).strip();
            String noLast = String.join("\n", java.util.Arrays.copyOfRange(lines, 0, Math.max(0, lines.length - 1))).strip();
            String neither = String.join("\n", java.util.Arrays.copyOfRange(lines, Math.min(1, lines.length),
                    Math.max(Math.min(1, lines.length), lines.length - 1))).strip();
            for (String v : List.of(noFirst, noLast, neither)) {
                variants.add(v);
            }
            for (String v : List.copyOf(variants)) {
                variants.add(v.replace("*", ""));
            }
        }
        boolean[] out = new boolean[p.instructions().size()];
        for (int i = 0; i < out.length; i++) {
            for (String v : variants) {
                if (!v.isBlank() && follows(p.instructions().get(i), p.arguments().get(i), v, p.prompt())) {
                    out[i] = true;
                    break;
                }
            }
        }
        return out;
    }

    /**
     * Whether an answer follows one instruction.
     *
     * @param id the instruction's id, such as {@code length_constraints:number_words}
     * @param args its arguments
     * @param value the answer
     * @param prompt the prompt, which {@code combination:repeat_prompt} may need
     * @return whether it is followed; an unknown instruction is not
     */
    public static boolean follows(String id, Map<String, Object> args, String value, String prompt) {
        return switch (id) {
            case "keywords:existence" -> {
                for (Object k : Json.array(args.get("keywords"))) {
                    if (!find(String.valueOf(k), value)) {
                        yield false;
                    }
                }
                yield true;
            }
            case "keywords:frequency" -> relation(count(Pattern.compile(String.valueOf(args.get("keyword")),
                    Pattern.CASE_INSENSITIVE).matcher(value)), num(args, "frequency"), args.get("relation"));
            case "keywords:forbidden_words" -> {
                for (Object w : Json.array(args.get("forbidden_words"))) {
                    if (Pattern.compile("\\b" + w + "\\b", Pattern.CASE_INSENSITIVE).matcher(value).find()) {
                        yield false;
                    }
                }
                yield true;
            }
            case "keywords:letter_frequency" -> {
                char letter = String.valueOf(args.get("letter")).toLowerCase(Locale.ROOT).charAt(0);
                int n = 0;
                for (char c : value.toLowerCase(Locale.ROOT).toCharArray()) {
                    n += c == letter ? 1 : 0;
                }
                yield relation(n, num(args, "let_frequency"), args.get("let_relation"));
            }
            case "language:response_language" -> language(value).equals(args.get("language"));
            case "length_constraints:number_sentences" -> relation(sentences(value), num(args, "num_sentences"),
                    args.get("relation"));
            case "length_constraints:number_paragraphs" -> {
                String[] ps = value.split("\\s?\\*\\*\\*\\s?", -1);
                int n = ps.length;
                for (int i = 0; i < ps.length; i++) {
                    if (ps[i].isBlank()) {
                        if (i == 0 || i == ps.length - 1) {
                            n--;
                        } else {
                            yield false;
                        }
                    }
                }
                yield n == num(args, "num_paragraphs");
            }
            case "length_constraints:number_words" -> relation(words(value), num(args, "num_words"), args.get("relation"));
            case "length_constraints:nth_paragraph_first_word" -> {
                String[] ps = value.split("\n\n", -1);
                int n = ps.length;
                for (String p : ps) {
                    n -= p.isBlank() ? 1 : 0;
                }
                int nth = num(args, "nth_paragraph");
                if (nth > n || nth > ps.length || ps[nth - 1].isBlank()) {
                    yield false;
                }
                String word = ps[nth - 1].strip().split("\\s+")[0].strip().replaceAll("^['\"]+", "");
                StringBuilder first = new StringBuilder();
                for (char c : word.toCharArray()) {
                    if (".,?!'\"".indexOf(c) >= 0) {
                        break;
                    }
                    first.append(Character.toLowerCase(c));
                }
                yield n == num(args, "num_paragraphs")
                        && first.toString().equals(String.valueOf(args.get("first_word")).toLowerCase(Locale.ROOT));
            }
            case "detectable_content:number_placeholders" -> count(Pattern.compile("\\[.*?\\]").matcher(value))
                    >= num(args, "num_placeholders");
            case "detectable_content:postscript" -> {
                String marker = String.valueOf(args.get("postscript_marker")).strip();
                String pattern = switch (marker) {
                    case "P.S." -> "\\s*p\\.\\s?s\\..*$";
                    case "P.P.S" -> "\\s*p\\.\\s?p\\.\\s?s.*$";
                    default -> "\\s*" + Pattern.quote(marker.toLowerCase(Locale.ROOT)) + ".*$";
                };
                yield Pattern.compile(pattern, Pattern.MULTILINE).matcher(value.toLowerCase(Locale.ROOT)).find();
            }
            case "detectable_format:number_bullet_lists" -> count(Pattern.compile("^\\s*\\*[^*].*$", Pattern.MULTILINE)
                    .matcher(value)) + count(Pattern.compile("^\\s*-.*$", Pattern.MULTILINE).matcher(value))
                    == num(args, "num_bullets");
            case "detectable_format:constrained_response" -> {
                String v = value.strip();
                yield v.contains("My answer is yes.") || v.contains("My answer is no.") || v.contains("My answer is maybe.");
            }
            case "detectable_format:number_highlighted_sections" -> {
                int n = 0;
                Matcher m = Pattern.compile("\\*[^\n*]*\\*").matcher(value);
                while (m.find()) {
                    n += m.group().replaceAll("^\\*+|\\*+$", "").isBlank() ? 0 : 1;
                }
                m = Pattern.compile("\\*\\*[^\n*]*\\*\\*").matcher(value);
                while (m.find()) {
                    n += m.group().replaceAll("^\\*+|\\*+$", "").isBlank() ? 0 : 1;
                }
                yield n >= num(args, "num_highlights");
            }
            case "detectable_format:multiple_sections" -> {
                String splitter = String.valueOf(args.get("section_spliter")).strip();
                yield value.split("\\s?" + Pattern.quote(splitter) + "\\s?\\d+\\s?", -1).length - 1
                        >= num(args, "num_sections");
            }
            case "detectable_format:json_format" -> {
                String v = value.strip();
                for (String prefix : List.of("```json", "```Json", "```JSON", "```")) {
                    if (v.startsWith(prefix)) {
                        v = v.substring(prefix.length());
                        break;
                    }
                }
                if (v.endsWith("```")) {
                    v = v.substring(0, v.length() - 3);
                }
                try {
                    Json.parse(v.strip());
                    yield true;
                } catch (RuntimeException e) {
                    yield false;
                }
            }
            case "detectable_format:title" -> {
                Matcher m = Pattern.compile("<<[^\n]+>>").matcher(value);
                while (m.find()) {
                    if (!m.group().replaceAll("[<>]", "").isBlank()) {
                        yield true;
                    }
                }
                yield false;
            }
            case "combination:two_responses" -> {
                String[] rs = value.split(Pattern.quote("******"), -1);
                List<String> valid = new ArrayList<>();
                for (int i = 0; i < rs.length; i++) {
                    if (rs[i].isBlank()) {
                        if (i != 0 && i != rs.length - 1) {
                            yield false;
                        }
                    } else {
                        valid.add(rs[i]);
                    }
                }
                yield valid.size() == 2 && !valid.get(0).strip().equals(valid.get(1).strip());
            }
            case "combination:repeat_prompt" -> value.strip().toLowerCase(Locale.ROOT).startsWith(
                    String.valueOf(args.getOrDefault("prompt_to_repeat", prompt)).strip().toLowerCase(Locale.ROOT));
            case "startend:end_checker" -> value.strip().replaceAll("^\"+|\"+$", "").toLowerCase(Locale.ROOT)
                    .endsWith(String.valueOf(args.get("end_phrase")).strip().toLowerCase(Locale.ROOT));
            case "startend:quotation" -> {
                String v = value.strip();
                yield v.length() > 1 && v.charAt(0) == '"' && v.charAt(v.length() - 1) == '"';
            }
            case "change_case:capital_word_frequency" -> {
                int n = 0;
                Matcher m = Pattern.compile("\\w+", Pattern.UNICODE_CHARACTER_CLASS).matcher(value);
                while (m.find()) {
                    n += upper(m.group()) ? 1 : 0;
                }
                yield relation(n, num(args, "capital_frequency"), args.get("capital_relation"));
            }
            case "change_case:english_capital" -> upper(value) && language(value).equals("en");
            case "change_case:english_lowercase" -> lower(value) && language(value).equals("en");
            case "punctuation:no_comma" -> value.indexOf(',') < 0;
            default -> false;
        };
    }

    private static boolean find(String keyword, String value) {
        return Pattern.compile(keyword, Pattern.CASE_INSENSITIVE).matcher(value).find();
    }

    private static int count(Matcher m) {
        int n = 0;
        while (m.find()) {
            n++;
        }
        return n;
    }

    private static int num(Map<String, Object> args, String key) {
        return ((Number) args.get(key)).intValue();
    }

    private static boolean relation(int actual, int target, Object relation) {
        return "less than".equals(relation) ? actual < target : actual >= target;
    }

    // as Python's str.isupper: a cased letter, and none in lower case
    private static boolean upper(String s) {
        boolean cased = false;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (Character.isLowerCase(c)) {
                return false;
            }
            cased |= Character.isUpperCase(c);
        }
        return cased;
    }

    private static boolean lower(String s) {
        boolean cased = false;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (Character.isUpperCase(c) || Character.isTitleCase(c)) {
                return false;
            }
            cased |= Character.isLowerCase(c);
        }
        return cased;
    }

    /**
     * Words as IFEval counts them: runs of word characters.
     *
     * @param text the text
     * @return how many
     */
    public static int words(String text) {
        return count(Pattern.compile("\\w+", Pattern.UNICODE_CHARACTER_CLASS).matcher(text));
    }

    private static final Pattern ABBREVIATION = Pattern.compile(
            "\\b(Mr|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|Mt|St|Inc|Ltd|Jr|Sr|Co|vs|etc|e\\.g|i\\.e|U\\.S|a\\.m|p\\.m)\\.");

    /**
     * Sentences: ends at {@code .}, {@code !} or {@code ?} followed by space, after common
     * abbreviations and decimal points are set aside.
     *
     * @param text the text
     * @return how many
     */
    public static int sentences(String text) {
        String t = ABBREVIATION.matcher(" " + text + " ").replaceAll("$1<prd>");
        t = t.replaceAll("(\\d)\\.(\\d)", "$1<prd>$2").replaceAll("\\.{3}", "<prd><prd><prd>");
        int n = 0;
        for (String s : t.split("(?<=[.!?][\"')\\]]?)\\s+|\\n+")) {
            n += s.replace("<prd>", ".").strip().replaceAll("[^\\p{L}\\p{N}]", "").isEmpty() ? 0 : 1;
        }
        return n;
    }

    private static final Map<String, List<String>> COMMON = Map.ofEntries(
            Map.entry("en", List.of("the", "and", "is", "of", "to", "in", "that", "it", "you", "for", "with", "are", "this")),
            Map.entry("de", List.of("der", "die", "und", "ist", "nicht", "das", "ich", "sie", "mit", "auf", "ein", "zu", "den")),
            Map.entry("fr", List.of("le", "la", "et", "les", "des", "est", "une", "pour", "que", "dans", "pas", "vous", "du")),
            Map.entry("es", List.of("el", "la", "de", "que", "y", "los", "en", "es", "por", "una", "para", "las", "del")),
            Map.entry("it", List.of("il", "di", "che", "e", "la", "per", "non", "sono", "una", "del", "della", "gli", "è")),
            Map.entry("pt", List.of("de", "que", "não", "uma", "para", "os", "com", "do", "da", "em", "é", "as", "você")),
            Map.entry("nl", List.of("de", "het", "en", "een", "van", "is", "dat", "niet", "ik", "je", "op", "zijn", "voor")),
            Map.entry("fi", List.of("ja", "on", "ei", "se", "että", "hän", "oli", "ovat", "kun", "mutta", "tai", "myös", "joka")),
            Map.entry("sw", List.of("na", "ya", "wa", "kwa", "ni", "za", "la", "katika", "hii", "kuwa", "yake", "cha", "wako")),
            Map.entry("id", List.of("yang", "dan", "di", "ini", "itu", "dengan", "untuk", "tidak", "dari", "dalam", "akan", "ada", "saya")),
            Map.entry("tr", List.of("ve", "bir", "bu", "için", "ile", "da", "de", "çok", "ne", "olarak", "daha", "gibi", "değil")),
            Map.entry("pl", List.of("i", "w", "nie", "się", "na", "jest", "że", "do", "to", "z", "jak", "co", "ale")),
            Map.entry("vi", List.of("và", "của", "là", "có", "không", "được", "một", "những", "cho", "các", "này", "với", "người")));

    /**
     * The language of a text, as an ISO 639-1 code: by its script, and for Latin, Cyrillic,
     * Arabic and Devanagari text by common words and letters.
     *
     * @param text the text
     * @return the code, such as {@code en}
     */
    public static String language(String text) {
        Map<Character.UnicodeScript, Integer> scripts = new java.util.EnumMap<>(Character.UnicodeScript.class);
        text.codePoints().filter(Character::isLetter).forEach(cp -> scripts.merge(Character.UnicodeScript.of(cp), 1, Integer::sum));
        Character.UnicodeScript top = scripts.entrySet().stream().max(Map.Entry.comparingByValue())
                .map(Map.Entry::getKey).orElse(Character.UnicodeScript.LATIN);
        String lower = text.toLowerCase(Locale.ROOT);
        return switch (top) {
            case HANGUL -> "ko";
            case HIRAGANA, KATAKANA -> "ja";
            case HAN -> scripts.getOrDefault(Character.UnicodeScript.HIRAGANA, 0) > 0 ? "ja" : "zh-cn";
            case THAI -> "th";
            case GREEK -> "el";
            case HEBREW -> "he";
            case BENGALI -> "bn";
            case GURMUKHI -> "pa";
            case GUJARATI -> "gu";
            case TAMIL -> "ta";
            case TELUGU -> "te";
            case KANNADA -> "kn";
            case MALAYALAM -> "ml";
            case ARABIC -> lower.matches("(?s).*[ٹڈڑںے].*") ? "ur" : lower.matches("(?s).*[پچژگ].*") ? "fa" : "ar";
            case DEVANAGARI -> lower.contains("आहे") ? "mr" : lower.matches("(?s).*(छ।|छन्|हुन्छ).*") ? "ne" : "hi";
            case CYRILLIC -> lower.matches("(?s).*[іїє].*") ? "uk" : lower.matches("(?s).*[ыэё].*") ? "ru"
                    : lower.matches("(?s).*\\bщ.*|.*ъ.*") ? "bg" : "ru";
            default -> {
                Map<String, Integer> score = new LinkedHashMap<>();
                Matcher m = Pattern.compile("\\p{L}+").matcher(lower);
                List<String> ws = new ArrayList<>();
                while (m.find()) {
                    ws.add(m.group());
                }
                for (Map.Entry<String, List<String>> e : COMMON.entrySet()) {
                    int s = 0;
                    for (String w : ws) {
                        s += e.getValue().contains(w) ? 1 : 0;
                    }
                    score.put(e.getKey(), s);
                }
                if (lower.matches("(?s).*[ạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹđơư].*")) {
                    score.merge("vi", ws.size() / 4 + 1, Integer::sum);
                }
                yield score.entrySet().stream().max(Map.Entry.comparingByValue()).filter(e -> e.getValue() > 0)
                        .map(Map.Entry::getKey).orElse("en");
            }
        };
    }
}
