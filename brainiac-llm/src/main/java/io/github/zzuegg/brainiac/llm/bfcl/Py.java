package io.github.zzuegg.brainiac.llm.bfcl;

import java.math.BigDecimal;
import java.math.BigInteger;
import java.math.MathContext;
import java.math.RoundingMode;
import java.util.ArrayList;
import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Python's semantics, as far as BFCL's simulated APIs lean on them: values are {@code null}
 * (None), {@link Boolean}, {@link Long} (int), {@link Double} (float), {@link String},
 * {@link List}, {@link Map} (dict, in insertion order), {@link Set} and a few objects; {@code
 * repr} and {@code json.dumps} write them as Python does, {@code ==} compares them as Python
 * does, and {@link Random} draws what Python's {@code random.Random} draws for the same seed
 * (the expected answers hold the ids it makes).
 */
final class Py {

    private Py() {
    }

    /** A Python exception: the message an API call's result shows. */
    static final class Error extends RuntimeException {
        private static final long serialVersionUID = 1L;

        Error(String message) {
            super(message, null, false, false);
        }
    }

    static Error typeError(String message) {
        return new Error(message);
    }

    // ------------------------------------------------------------------ values

    static boolean isNumber(Object o) {
        return o instanceof Long || o instanceof Double || o instanceof Boolean;
    }

    /** A number as a double; bools count as 0 and 1, as in Python. */
    static double d(Object o) {
        return switch (o) {
            case Long l -> l;
            case Double x -> x;
            case Boolean b -> b ? 1 : 0;
            case null -> throw typeError("unsupported operand type(s): 'NoneType'");
            default -> throw typeError("unsupported operand type(s): '" + typeName(o) + "'");
        };
    }

    static long l(Object o) {
        return switch (o) {
            case Long l -> l;
            case Boolean b -> b ? 1 : 0;
            case Double x -> {
                if (x != Math.floor(x) || Double.isInfinite(x)) {
                    throw typeError("'float' object cannot be interpreted as an integer");
                }
                yield x.longValue();
            }
            default -> throw typeError("'" + typeName(o) + "' object cannot be interpreted as an integer");
        };
    }

    private static boolean integral(Object o) {
        return o instanceof Long || o instanceof Boolean;
    }

    static Object add(Object a, Object b) {
        if (a instanceof String x && b instanceof String y) {
            return x + y;
        }
        operands(a, b, "+");
        return integral(a) && integral(b) ? (Object) (l(a) + l(b)) : (Object) (d(a) + d(b));
    }

    static Object sub(Object a, Object b) {
        operands(a, b, "-");
        return integral(a) && integral(b) ? (Object) (l(a) - l(b)) : (Object) (d(a) - d(b));
    }

    static Object mul(Object a, Object b) {
        operands(a, b, "*");
        return integral(a) && integral(b) ? (Object) (l(a) * l(b)) : (Object) (d(a) * d(b));
    }

    static Object div(Object a, Object b) {
        operands(a, b, "/");
        if (d(b) == 0) {
            throw new Error(integral(b) && integral(a) ? "division by zero" : "float division by zero");
        }
        return d(a) / d(b);
    }

    static Object pow(Object a, Object b) {
        operands(a, b, "** or pow()");
        if (integral(a) && integral(b) && l(b) >= 0) {
            BigInteger r = BigInteger.valueOf(l(a)).pow((int) Math.min(l(b), 100_000));
            return r.bitLength() < 64 ? (Object) r.longValue() : (Object) r.doubleValue();
        }
        if (d(a) == 0 && d(b) < 0) {
            throw new Error("0.0 cannot be raised to a negative power");
        }
        return Math.pow(d(a), d(b));
    }

    static Object neg(Object a) {
        return integral(a) ? (Object) (-l(a)) : (Object) (-d(a));
    }

    static Object abs(Object a) {
        if (!isNumber(a)) {
            throw typeError("bad operand type for abs(): '" + typeName(a) + "'");
        }
        return integral(a) ? (Object) Math.abs(l(a)) : (Object) Math.abs(d(a));
    }

    private static void operands(Object a, Object b, String op) {
        if (!isNumber(a) || !isNumber(b)) {
            throw typeError("unsupported operand type(s) for " + op + ": '" + typeName(a) + "' and '" + typeName(b)
                    + "'");
        }
    }

    /** Python's ordering ({@code <}): numbers by value, strings by code point. */
    static int compare(Object a, Object b) {
        if (isNumber(a) && isNumber(b)) {
            if (integral(a) && integral(b)) {
                return Long.compare(l(a), l(b));
            }
            return Double.compare(d(a), d(b)) == 0 ? 0 : d(a) < d(b) ? -1 : d(a) > d(b) ? 1 : 0;
        }
        if (a instanceof String x && b instanceof String y) {
            return codePoints(x, y);
        }
        throw typeError("'<' not supported between instances of '" + typeName(a) + "' and '" + typeName(b) + "'");
    }

    static int codePoints(String x, String y) {
        int i = 0;
        int j = 0;
        while (i < x.length() && j < y.length()) {
            int a = x.codePointAt(i);
            int b = y.codePointAt(j);
            if (a != b) {
                return Integer.compare(a, b);
            }
            i += Character.charCount(a);
            j += Character.charCount(b);
        }
        return Integer.compare(x.length() - i, y.length() - j);
    }

    static boolean truthy(Object o) {
        return switch (o) {
            case null -> false;
            case Boolean b -> b;
            case Long l -> l != 0;
            case Double x -> x != 0;
            case String s -> !s.isEmpty();
            case Collection<?> c -> !c.isEmpty();
            case Map<?, ?> m -> !m.isEmpty();
            default -> true;
        };
    }

    static String typeName(Object o) {
        return switch (o) {
            case null -> "NoneType";
            case Boolean b -> "bool";
            case Long l -> "int";
            case Double x -> "float";
            case String s -> "str";
            case List<?> l -> "list";
            case Map<?, ?> m -> "dict";
            case Set<?> s -> "set";
            default -> o.getClass().getSimpleName();
        };
    }

    /** Python's {@code ==}. */
    static boolean eq(Object a, Object b) {
        if (a == b) {
            return true;
        }
        if (a == null || b == null) {
            return false;
        }
        if (isNumber(a) && isNumber(b)) {
            return integral(a) && integral(b) ? l(a) == l(b) : d(a) == d(b);
        }
        if (a instanceof List<?> x && b instanceof List<?> y) {
            if (x.size() != y.size()) {
                return false;
            }
            for (int i = 0; i < x.size(); i++) {
                if (!eq(x.get(i), y.get(i))) {
                    return false;
                }
            }
            return true;
        }
        if (a instanceof Map<?, ?> x && b instanceof Map<?, ?> y) {
            if (x.size() != y.size()) {
                return false;
            }
            for (Map.Entry<?, ?> e : x.entrySet()) {
                Object k = findKey(y, e.getKey());
                if (k == MISSING || !eq(e.getValue(), y.get(k))) {
                    return false;
                }
            }
            return true;
        }
        if (a instanceof Set<?> x && b instanceof Set<?> y) {
            return x.size() == y.size() && x.stream().allMatch(v -> y.stream().anyMatch(w -> eq(v, w)));
        }
        return a.equals(b);
    }

    private static final Object MISSING = new Object();

    /** The key of {@code m} that equals {@code key} as Python's dicts match keys (1 == 1.0 == True). */
    static Object findKey(Map<?, ?> m, Object key) {
        if (m.containsKey(key)) {
            return key;
        }
        if (isNumber(key)) {
            for (Object k : m.keySet()) {
                if (isNumber(k) && eq(k, key)) {
                    return k;
                }
            }
        }
        return MISSING;
    }

    static boolean has(Map<?, ?> m, Object key) {
        return findKey(m, key) != MISSING;
    }

    static Object get(Map<?, ?> m, Object key) {
        Object k = findKey(m, key);
        return k == MISSING ? null : m.get(k);
    }

    @SuppressWarnings("unchecked")
    static <V> V remove(Map<?, V> m, Object key) {
        Object k = findKey(m, key);
        return k == MISSING ? null : ((Map<Object, V>) m).remove(k);
    }

    static boolean contains(Collection<?> c, Object x) {
        for (Object o : c) {
            if (eq(o, x)) {
                return true;
            }
        }
        return false;
    }

    static void removeFirst(List<?> list, Object x) {
        for (int i = 0; i < list.size(); i++) {
            if (eq(list.get(i), x)) {
                list.remove(i);
                return;
            }
        }
        throw new Error("list.remove(x): x not in list");
    }

    /** A deep copy of parsed JSON (dicts, lists and scalars). */
    @SuppressWarnings("unchecked")
    static <T> T copy(T value) {
        return (T) switch (value) {
            case Map<?, ?> m -> {
                Map<Object, Object> out = new LinkedHashMap<>();
                m.forEach((k, v) -> out.put(k, copy(v)));
                yield out;
            }
            case List<?> l -> {
                List<Object> out = new ArrayList<>();
                l.forEach(v -> out.add(copy(v)));
                yield out;
            }
            case Set<?> s -> new LinkedHashSet<>(s);
            case null -> null;
            default -> value;
        };
    }

    static String str(Object o) {
        return o instanceof String s ? s : repr(o);
    }

    // ------------------------------------------------------------------ repr

    /** A value of arbitrary precision, written as mpmath or decimal write theirs. */
    record Exact(String kind, String digits) {
        @Override
        public String toString() {
            return kind + "('" + digits + "')";
        }
    }

    static String repr(Object o) {
        StringBuilder out = new StringBuilder();
        repr(o, out);
        return out.toString();
    }

    private static void repr(Object o, StringBuilder out) {
        switch (o) {
            case null -> out.append("None");
            case Boolean b -> out.append(b ? "True" : "False");
            case Long l -> out.append(l);
            case Double x -> out.append(floatRepr(x));
            case String s -> stringRepr(s, out);
            case List<?> l -> {
                out.append('[');
                for (int i = 0; i < l.size(); i++) {
                    out.append(i == 0 ? "" : ", ");
                    repr(l.get(i), out);
                }
                out.append(']');
            }
            case Map<?, ?> m -> {
                out.append('{');
                boolean first = true;
                for (Map.Entry<?, ?> e : m.entrySet()) {
                    out.append(first ? "" : ", ");
                    first = false;
                    repr(e.getKey(), out);
                    out.append(": ");
                    repr(e.getValue(), out);
                }
                out.append('}');
            }
            case Set<?> s -> {
                if (s.isEmpty()) {
                    out.append("set()");
                } else {
                    out.append('{');
                    boolean first = true;
                    for (Object v : s) {
                        out.append(first ? "" : ", ");
                        first = false;
                        repr(v, out);
                    }
                    out.append('}');
                }
            }
            default -> out.append(o);
        }
    }

    private static void stringRepr(String s, StringBuilder out) {
        char quote = s.indexOf('\'') >= 0 && s.indexOf('"') < 0 ? '"' : '\'';
        out.append(quote);
        for (int i = 0; i < s.length(); ) {
            int c = s.codePointAt(i);
            i += Character.charCount(c);
            if (c == quote || c == '\\') {
                out.append('\\').appendCodePoint(c);
            } else if (c == '\n') {
                out.append("\\n");
            } else if (c == '\r') {
                out.append("\\r");
            } else if (c == '\t') {
                out.append("\\t");
            } else if (c < 0x20 || c == 0x7f) {
                out.append(String.format("\\x%02x", c));
            } else if (c >= 0x80 && !printable(c)) {
                out.append(c <= 0xff ? String.format("\\x%02x", c)
                        : c <= 0xffff ? String.format("\\u%04x", c) : String.format("\\U%08x", c));
            } else {
                out.appendCodePoint(c);
            }
        }
        out.append(quote);
    }

    private static boolean printable(int c) {
        int t = Character.getType(c);
        return !(t == Character.CONTROL || t == Character.FORMAT || t == Character.SURROGATE
                || t == Character.PRIVATE_USE || t == Character.UNASSIGNED || t == Character.LINE_SEPARATOR
                || t == Character.PARAGRAPH_SEPARATOR || (t == Character.SPACE_SEPARATOR && c != ' '));
    }

    /** Python's {@code repr(float)}: the shortest digits that read back, fixed between 1e-4 and 1e16. */
    static String floatRepr(double x) {
        if (Double.isNaN(x)) {
            return "nan";
        }
        if (Double.isInfinite(x)) {
            return x > 0 ? "inf" : "-inf";
        }
        if (x == 0) {
            return 1 / x < 0 ? "-0.0" : "0.0";
        }
        BigDecimal b = new BigDecimal(Double.toString(Math.abs(x))).stripTrailingZeros();
        String digits = b.unscaledValue().toString();
        int exp = digits.length() - 1 - b.scale();   // x = d.ddd * 10^exp
        String sign = x < 0 ? "-" : "";
        if (exp >= -4 && exp < 16) {
            String plain = b.toPlainString();
            return sign + (plain.indexOf('.') < 0 ? plain + ".0" : plain);
        }
        String mantissa = digits.length() == 1 ? digits : digits.charAt(0) + "." + digits.substring(1);
        return sign + mantissa + "e" + (exp < 0 ? "-" : "+") + (Math.abs(exp) < 10 ? "0" : "") + Math.abs(exp);
    }

    // ------------------------------------------------------------------ json.dumps

    /** Python's {@code json.dumps(value)}, or null where it raises (a value JSON cannot hold). */
    static String dumps(Object value) {
        StringBuilder out = new StringBuilder();
        return dumps(value, out) ? out.toString() : null;
    }

    private static boolean dumps(Object o, StringBuilder out) {
        switch (o) {
            case null -> out.append("null");
            case Boolean b -> out.append(b);
            case Long l -> out.append(l);
            case Double x -> out.append(Double.isNaN(x) ? "NaN" : Double.isInfinite(x) ? (x > 0 ? "Infinity" : "-Infinity")
                    : floatRepr(x));
            case String s -> jsonString(s, out);
            case List<?> l -> {
                out.append('[');
                for (int i = 0; i < l.size(); i++) {
                    out.append(i == 0 ? "" : ", ");
                    if (!dumps(l.get(i), out)) {
                        return false;
                    }
                }
                out.append(']');
            }
            case Map<?, ?> m -> {
                out.append('{');
                boolean first = true;
                for (Map.Entry<?, ?> e : m.entrySet()) {
                    out.append(first ? "" : ", ");
                    first = false;
                    Object k = e.getKey();
                    String key = switch (k) {
                        case String s -> s;
                        case Boolean b -> b.toString();
                        case Long l -> l.toString();
                        case Double x -> floatRepr(x);
                        case null -> "null";
                        default -> null;
                    };
                    if (key == null) {
                        return false;
                    }
                    jsonString(key, out);
                    out.append(": ");
                    if (!dumps(e.getValue(), out)) {
                        return false;
                    }
                }
                out.append('}');
            }
            default -> {
                return false;
            }
        }
        return true;
    }

    private static void jsonString(String s, StringBuilder out) {
        out.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"' -> out.append("\\\"");
                case '\\' -> out.append("\\\\");
                case '\n' -> out.append("\\n");
                case '\r' -> out.append("\\r");
                case '\t' -> out.append("\\t");
                case '\b' -> out.append("\\b");
                case '\f' -> out.append("\\f");
                default -> {
                    if (c < 0x20 || c > 0x7e) {
                        out.append(String.format("\\u%04x", (int) c));
                    } else {
                        out.append(c);
                    }
                }
            }
        }
        out.append('"');
    }

    /** How BFCL shows a call's result: strings as they are, dicts as JSON (else repr), the rest as {@code str}. */
    static String result(Object r) {
        if (r instanceof String s) {
            return s;
        }
        if (r instanceof Map<?, ?>) {
            String json = dumps(r);
            return json != null ? json : repr(r);
        }
        return repr(r);
    }

    // ------------------------------------------------------------------ strings

    /** Python's {@code str.splitlines()}. */
    static List<String> splitlines(String s) {
        List<String> out = new ArrayList<>();
        int start = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\n' || c == '\r' || c == '\u000b' || c == '\u000c' || c == '\u001c' || c == '\u001d'
                    || c == '\u001e' || c == '\u0085' || c == ' ' || c == ' ') {
                out.add(s.substring(start, i));
                if (c == '\r' && i + 1 < s.length() && s.charAt(i + 1) == '\n') {
                    i++;
                }
                start = i + 1;
            }
        }
        if (start < s.length()) {
            out.add(s.substring(start));
        }
        return out;
    }

    /** Python's {@code str.split()}: runs of whitespace. */
    static List<String> split(String s) {
        List<String> out = new ArrayList<>();
        int i = 0;
        while (i < s.length()) {
            while (i < s.length() && space(s.charAt(i))) {
                i++;
            }
            int start = i;
            while (i < s.length() && !space(s.charAt(i))) {
                i++;
            }
            if (i > start) {
                out.add(s.substring(start, i));
            }
        }
        return out;
    }

    private static boolean space(char c) {
        return Character.isWhitespace(c) || Character.isSpaceChar(c) || c == '\u0085';
    }

    static String rstrip(String s, char c) {
        int end = s.length();
        while (end > 0 && s.charAt(end - 1) == c) {
            end--;
        }
        return s.substring(0, end);
    }

    static String strip(String s, char c) {
        int start = 0;
        while (start < s.length() && s.charAt(start) == c) {
            start++;
        }
        return rstrip(s.substring(start), c);
    }

    /** {@code f"{x:.2f}"}: rounded from the double's exact value, half to even. */
    static String fixed(double x, int places) {
        if (!Double.isFinite(x)) {
            return floatRepr(x);
        }
        return new BigDecimal(x).setScale(places, RoundingMode.HALF_EVEN).toPlainString();
    }

    /** Python's {@code round(x, n)}. */
    static Object round(Object x, long places) {
        if (integral(x)) {
            if (places >= 0) {
                return l(x);
            }
            return new BigDecimal(l(x)).setScale((int) places, RoundingMode.HALF_EVEN).longValue();
        }
        double v = d(x);
        if (!Double.isFinite(v)) {
            return v;
        }
        return new BigDecimal(v).setScale((int) Math.max(-308, Math.min(places, 400)), RoundingMode.HALF_EVEN)
                .doubleValue();
    }

    /** Digits of {@code x} to {@code precision} significant ones, as mpmath and decimal show them. */
    static String significant(BigDecimal x, int precision, boolean strip) {
        BigDecimal r = x.round(new MathContext(Math.max(1, precision), RoundingMode.HALF_EVEN));
        if (strip) {
            r = r.stripTrailingZeros();
            String s = r.toPlainString();
            return s.indexOf('.') < 0 ? s + ".0" : s;
        }
        return r.toString();
    }

    // ------------------------------------------------------------------ random

    /** Python's {@code random.Random}: Mersenne Twister seeded from an int as CPython seeds it. */
    static final class Random {
        private final int[] mt = new int[624];
        private int index;

        Random(long seed) {
            BigInteger s = BigInteger.valueOf(seed).abs();
            int words = Math.max(1, (s.bitLength() + 31) / 32);
            int[] key = new int[words];
            for (int i = 0; i < words; i++) {
                key[i] = s.shiftRight(32 * i).intValue();
            }
            initByArray(key);
        }

        private void initGenrand(int s) {
            mt[0] = s;
            for (int i = 1; i < 624; i++) {
                mt[i] = 1812433253 * (mt[i - 1] ^ (mt[i - 1] >>> 30)) + i;
            }
            index = 624;
        }

        private void initByArray(int[] key) {
            initGenrand(19650218);
            int i = 1;
            int j = 0;
            for (int k = Math.max(624, key.length); k > 0; k--) {
                mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >>> 30)) * 1664525)) + key[j] + j;
                i++;
                j++;
                if (i >= 624) {
                    mt[0] = mt[623];
                    i = 1;
                }
                if (j >= key.length) {
                    j = 0;
                }
            }
            for (int k = 623; k > 0; k--) {
                mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >>> 30)) * 1566083941)) - i;
                i++;
                if (i >= 624) {
                    mt[0] = mt[623];
                    i = 1;
                }
            }
            mt[0] = 0x80000000;
        }

        private int next32() {
            if (index >= 624) {
                for (int k = 0; k < 624; k++) {
                    int y = (mt[k] & 0x80000000) | (mt[(k + 1) % 624] & 0x7fffffff);
                    mt[k] = mt[(k + 397) % 624] ^ (y >>> 1) ^ ((y & 1) != 0 ? 0x9908b0df : 0);
                }
                index = 0;
            }
            int y = mt[index++];
            y ^= y >>> 11;
            y ^= (y << 7) & 0x9d2c5680;
            y ^= (y << 15) & 0xefc60000;
            y ^= y >>> 18;
            return y;
        }

        /** {@code random()}: 53 random bits in [0, 1). */
        double random() {
            long a = (next32() & 0xffffffffL) >>> 5;
            long b = (next32() & 0xffffffffL) >>> 6;
            return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
        }

        private BigInteger bits(int k) {
            if (k <= 32) {
                return BigInteger.valueOf((next32() & 0xffffffffL) >>> (32 - k));
            }
            BigInteger r = BigInteger.ZERO;
            int shift = 0;
            while (k > 0) {
                long w = next32() & 0xffffffffL;
                if (k < 32) {
                    w >>>= 32 - k;
                }
                r = r.or(BigInteger.valueOf(w).shiftLeft(shift));
                shift += 32;
                k -= 32;
            }
            return r;
        }

        /** {@code randint(a, b)}: both ends included. */
        long randint(long a, long b) {
            BigInteger n = BigInteger.valueOf(b).subtract(BigInteger.valueOf(a)).add(BigInteger.ONE);
            int k = n.bitLength();
            BigInteger r = bits(k);
            while (r.compareTo(n) >= 0) {
                r = bits(k);
            }
            return a + r.longValue();
        }

        double uniform(double a, double b) {
            return a + (b - a) * random();
        }
    }
}
