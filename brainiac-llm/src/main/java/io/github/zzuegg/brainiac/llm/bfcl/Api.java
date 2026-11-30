package io.github.zzuegg.brainiac.llm.bfcl;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * One of BFCL's simulated APIs (a Python class in BFCL's sources): its methods, called by name
 * with arguments bound to their Python signatures, and its state, the public attributes the
 * checker compares with the expected answer's.
 */
abstract class Api {

    /** A method's parameters in order, with their defaults (absent when required). */
    record Signature(String method, List<String> names, Map<String, String> defaults) {

        /** Reads {@code name(a, b=1, c=None)}. */
        static Signature of(String text) {
            int open = text.indexOf('(');
            String method = text.substring(0, open).strip();
            String inner = text.substring(open + 1, text.lastIndexOf(')'));
            List<String> names = new ArrayList<>();
            Map<String, String> defaults = new LinkedHashMap<>();
            int depth = 0;
            int start = 0;
            for (int i = 0; i <= inner.length(); i++) {
                char c = i < inner.length() ? inner.charAt(i) : ',';
                if (c == '[' || c == '(' || c == '{') {
                    depth++;
                } else if (c == ']' || c == ')' || c == '}') {
                    depth--;
                } else if (c == ',' && depth == 0) {
                    String p = inner.substring(start, i).strip();
                    start = i + 1;
                    if (p.isEmpty()) {
                        continue;
                    }
                    int eq = p.indexOf('=');
                    String name = (eq < 0 ? p : p.substring(0, eq)).strip();
                    names.add(name);
                    if (eq >= 0) {
                        defaults.put(name, p.substring(eq + 1).strip());
                    }
                }
            }
            return new Signature(method, names, defaults);
        }
    }

    /** Arguments bound to a signature, as Python binds them. */
    static final class Args {
        final String owner;
        final Map<String, Object> values = new LinkedHashMap<>();
        final Signature signature;

        Args(String owner, Signature signature, Call call) {
            this.owner = owner;
            this.signature = signature;
            String where = owner + "." + signature.method() + "()";
            if (call.positional().size() > signature.names().size()) {
                throw Py.typeError(where + " takes " + (signature.names().size() + 1) + " positional arguments but "
                        + (call.positional().size() + 1) + " were given");
            }
            for (int i = 0; i < call.positional().size(); i++) {
                values.put(signature.names().get(i), call.positional().get(i));
            }
            for (Map.Entry<String, Object> e : call.keywords().entrySet()) {
                if (!signature.names().contains(e.getKey())) {
                    throw Py.typeError(where + " got an unexpected keyword argument '" + e.getKey() + "'");
                }
                if (values.containsKey(e.getKey())) {
                    throw Py.typeError(where + " got multiple values for argument '" + e.getKey() + "'");
                }
                values.put(e.getKey(), e.getValue());
            }
            List<String> missing = new ArrayList<>();
            for (String n : signature.names()) {
                if (!values.containsKey(n)) {
                    String d = signature.defaults().get(n);
                    if (d == null) {
                        missing.add(n);
                    } else {
                        values.put(n, Call.literal(d));   // a fresh default each call
                    }
                }
            }
            if (!missing.isEmpty()) {
                StringBuilder names = new StringBuilder();
                for (int i = 0; i < missing.size(); i++) {
                    names.append(i == 0 ? "" : i == missing.size() - 1 ? (missing.size() > 2 ? ", and " : " and ")
                            : ", ").append('\'').append(missing.get(i)).append('\'');
                }
                throw Py.typeError(where + " missing " + missing.size() + " required positional argument"
                        + (missing.size() > 1 ? "s" : "") + ": " + names);
            }
        }

        Object get(String name) {
            return values.get(name);
        }

        String str(String name) {
            Object v = values.get(name);
            if (v == null || v instanceof String) {
                return (String) v;
            }
            return Py.str(v);
        }

        /** A string argument used as text (a method of str would fail on anything else). */
        String text(String name) {
            Object v = values.get(name);
            if (v instanceof String s) {
                return s;
            }
            throw Py.typeError("'" + Py.typeName(v) + "' object has no attribute 'lower'");
        }

        @SuppressWarnings("unchecked")
        List<Object> list(String name) {
            Object v = values.get(name);
            if (v instanceof List<?> l) {
                return (List<Object>) l;
            }
            if (v instanceof String s) {   // iterating a string goes by characters
                List<Object> chars = new ArrayList<>();
                s.codePoints().forEach(c -> chars.add(new String(Character.toChars(c))));
                return chars;
            }
            throw Py.typeError("'" + Py.typeName(v) + "' object is not iterable");
        }
    }

    private final Map<String, Signature> signatures = new LinkedHashMap<>();

    Api(String... signatures) {
        for (String s : signatures) {
            Signature sig = Signature.of(s);
            this.signatures.put(sig.method(), sig);
        }
    }

    /** The class's name in BFCL ({@code GorillaFileSystem}, ...). */
    abstract String name();

    /** Sets the state from a test's {@code initial_config} entry (a copy the API may keep). */
    abstract void load(Map<String, Object> scenario, boolean longContext);

    /** Runs a method with bound arguments; a Python exception is a {@link Py.Error}. */
    abstract Object run(String method, Args a);

    /** The public attributes, as the checker compares them. */
    abstract Map<String, Object> state();

    /** The methods a call can reach. */
    final java.util.Set<String> methods() {
        return signatures.keySet();
    }

    final Signature signature(String method) {
        return signatures.get(method);
    }

    final Object call(Call call) {
        Signature s = signatures.get(call.name());
        if (s == null) {
            throw new Py.Error("name '" + call.name() + "' is not defined");
        }
        return run(call.name(), new Args(name(), s, call));
    }

    static Object scenario(Map<String, Object> scenario, String key, Object otherwise) {
        return scenario.containsKey(key) ? scenario.get(key) : Py.copy(otherwise);
    }

    static <K, V> Map<K, V> dict(Object... kv) {
        Map<K, V> out = new LinkedHashMap<>();
        for (int i = 0; i < kv.length; i += 2) {
            @SuppressWarnings("unchecked")
            K k = (K) kv[i];
            @SuppressWarnings("unchecked")
            V v = (V) kv[i + 1];
            out.put(k, v);
        }
        return out;
    }
}
