package io.github.zzuegg.brainiac.llm.bfcl;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * A function call: a name, positional arguments and keyword arguments, read from Python source
 * such as BFCL's expected answers ({@code cd(folder='document')}, {@code sort('a.txt')}) or
 * from a model's call ({@code {"name": ..., "arguments": {...}}}).
 */
record Call(String name, List<Object> positional, Map<String, Object> keywords) {

    static Call of(String name, Map<String, Object> arguments) {
        return new Call(name, List.of(), arguments == null ? Map.of() : arguments);
    }

    /** Python source of the call, as BFCL writes a model's call to run it. */
    String source() {
        StringBuilder out = new StringBuilder(name).append('(');
        boolean first = true;
        for (Object p : positional) {
            out.append(first ? "" : ", ").append(Py.repr(p));
            first = false;
        }
        for (Map.Entry<String, Object> e : keywords.entrySet()) {
            out.append(first ? "" : ", ").append(e.getKey()).append('=').append(Py.repr(e.getValue()));
            first = false;
        }
        return out.append(')').toString();
    }

    /** Reads one call in Python syntax; its arguments are literals. */
    static Call parse(String source) {
        Parser p = new Parser(source);
        Call c = p.call();
        p.space();
        if (p.at < source.length()) {
            throw p.error("trailing text");
        }
        return c;
    }

    /** Reads a Python literal (a function's default value). */
    static Object literal(String source) {
        Parser p = new Parser(source);
        Object v = p.value();
        p.space();
        if (p.at < source.length()) {
            throw p.error("trailing text");
        }
        return v;
    }

    private static final class Parser {
        final String s;
        int at;

        Parser(String s) {
            this.s = s;
        }

        IllegalArgumentException error(String what) {
            return new IllegalArgumentException(what + " at " + at + " in " + s);
        }

        void space() {
            while (at < s.length() && Character.isWhitespace(s.charAt(at))) {
                at++;
            }
        }

        boolean eat(char c) {
            space();
            if (at < s.length() && s.charAt(at) == c) {
                at++;
                return true;
            }
            return false;
        }

        void expect(char c) {
            if (!eat(c)) {
                throw error("expected " + c);
            }
        }

        String identifier() {
            space();
            int start = at;
            while (at < s.length() && (Character.isLetterOrDigit(s.charAt(at)) || s.charAt(at) == '_'
                    || s.charAt(at) == '.')) {
                at++;
            }
            if (start == at) {
                throw error("expected a name");
            }
            return s.substring(start, at);
        }

        Call call() {
            String name = identifier();
            int dot = name.lastIndexOf('.');
            if (dot >= 0) {
                name = name.substring(dot + 1);   // instance.method
            }
            expect('(');
            List<Object> positional = new ArrayList<>();
            Map<String, Object> keywords = new LinkedHashMap<>();
            if (!eat(')')) {
                do {
                    space();
                    if (at < s.length() && s.charAt(at) == ')') {
                        break;   // a trailing comma
                    }
                    int mark = at;
                    String key = null;
                    if (at < s.length() && (Character.isLetter(s.charAt(at)) || s.charAt(at) == '_')) {
                        String id = identifier();
                        space();
                        if (at < s.length() && s.charAt(at) == '=' && (at + 1 >= s.length() || s.charAt(at + 1) != '=')) {
                            at++;
                            key = id;
                        } else {
                            at = mark;
                        }
                    }
                    Object v = value();
                    if (key != null) {
                        keywords.put(key, v);
                    } else {
                        positional.add(v);
                    }
                } while (eat(','));
                expect(')');
            }
            return new Call(name, positional, keywords);
        }

        Object value() {
            space();
            if (at >= s.length()) {
                throw error("expected a value");
            }
            char c = s.charAt(at);
            if (c == '[') {
                at++;
                List<Object> out = new ArrayList<>();
                if (!eat(']')) {
                    do {
                        if (eat(']')) {
                            return out;
                        }
                        out.add(value());
                    } while (eat(','));
                    expect(']');
                }
                return out;
            }
            if (c == '(') {
                at++;
                List<Object> out = new ArrayList<>();
                if (!eat(')')) {
                    Object first = value();
                    if (eat(')')) {
                        return first;   // parentheses, not a tuple
                    }
                    out.add(first);
                    while (eat(',')) {
                        if (eat(')')) {
                            return out;
                        }
                        out.add(value());
                    }
                    expect(')');
                }
                return out;
            }
            if (c == '{') {
                at++;
                if (eat('}')) {
                    return new LinkedHashMap<>();
                }
                Object first = value();
                if (eat(':')) {
                    Map<Object, Object> out = new LinkedHashMap<>();
                    out.put(first, value());
                    while (eat(',')) {
                        if (eat('}')) {
                            return out;
                        }
                        Object k = value();
                        expect(':');
                        out.put(k, value());
                    }
                    expect('}');
                    return out;
                }
                Set<Object> out = new LinkedHashSet<>();
                out.add(first);
                while (eat(',')) {
                    if (eat('}')) {
                        return out;
                    }
                    out.add(value());
                }
                expect('}');
                return out;
            }
            if (c == '\'' || c == '"') {
                return string();
            }
            if ((c == 'r' || c == 'u' || c == 'R' || c == 'U') && at + 1 < s.length()
                    && (s.charAt(at + 1) == '\'' || s.charAt(at + 1) == '"')) {
                boolean raw = c == 'r' || c == 'R';
                at++;
                return raw ? rawString() : string();
            }
            if (c == '-' || c == '+' || c == '.' || Character.isDigit(c)) {
                return number();
            }
            String id = identifier();
            return switch (id) {
                case "True" -> Boolean.TRUE;
                case "False" -> Boolean.FALSE;
                case "None" -> null;
                case "float" -> {   // float('inf') and the like
                    expect('(');
                    Object v = value();
                    expect(')');
                    yield v instanceof String t ? switch (t.strip().toLowerCase()) {
                        case "inf", "infinity", "+inf" -> Double.POSITIVE_INFINITY;
                        case "-inf", "-infinity" -> Double.NEGATIVE_INFINITY;
                        case "nan" -> Double.NaN;
                        default -> Double.parseDouble(t.strip());
                    } : (Object) Py.d(v);
                }
                default -> throw error("unknown name " + id);
            };
        }

        Object number() {
            int start = at;
            if (s.charAt(at) == '-' || s.charAt(at) == '+') {
                at++;
                space();
            }
            boolean whole = true;
            while (at < s.length()) {
                char c = s.charAt(at);
                if (Character.isDigit(c) || c == '_') {
                    at++;
                } else if (c == '.' || c == 'e' || c == 'E') {
                    whole = false;
                    at++;
                    if ((c == 'e' || c == 'E') && at < s.length() && (s.charAt(at) == '-' || s.charAt(at) == '+')) {
                        at++;
                    }
                } else {
                    break;
                }
            }
            String text = s.substring(start, at).replace("_", "").replace(" ", "");
            if (whole) {
                try {
                    return Long.parseLong(text);
                } catch (NumberFormatException e) {
                    return Double.parseDouble(text);
                }
            }
            return Double.parseDouble(text);
        }

        String rawString() {
            char q = s.charAt(at++);
            int start = at;
            while (at < s.length() && s.charAt(at) != q) {
                at += s.charAt(at) == '\\' ? 2 : 1;
            }
            String out = s.substring(start, Math.min(at, s.length()));
            at++;
            return out;
        }

        String string() {
            char q = s.charAt(at);
            boolean triple = s.startsWith(String.valueOf(q).repeat(3), at);
            at += triple ? 3 : 1;
            StringBuilder out = new StringBuilder();
            while (true) {
                if (at >= s.length()) {
                    throw error("unterminated string");
                }
                char c = s.charAt(at);
                if (triple ? s.startsWith(String.valueOf(q).repeat(3), at) : c == q) {
                    at += triple ? 3 : 1;
                    return out.toString();
                }
                if (c == '\\' && at + 1 < s.length()) {
                    char e = s.charAt(at + 1);
                    at += 2;
                    switch (e) {
                        case 'n' -> out.append('\n');
                        case 't' -> out.append('\t');
                        case 'r' -> out.append('\r');
                        case '0' -> out.append('\0');
                        case 'b' -> out.append('\b');
                        case 'f' -> out.append('\f');
                        case '\\', '\'', '"' -> out.append(e);
                        case '\n' -> {
                        }
                        case 'x' -> {
                            out.append((char) Integer.parseInt(s.substring(at, at + 2), 16));
                            at += 2;
                        }
                        case 'u' -> {
                            out.append((char) Integer.parseInt(s.substring(at, at + 4), 16));
                            at += 4;
                        }
                        case 'U' -> {
                            out.appendCodePoint(Integer.parseInt(s.substring(at, at + 8), 16));
                            at += 8;
                        }
                        default -> out.append('\\').append(e);
                    }
                } else {
                    out.append(c);
                    at++;
                }
            }
        }
    }
}
