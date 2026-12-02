package io.github.zzuegg.brainiac.llm.bfcl;

import io.github.zzuegg.brainiac.io.Json;
import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The filler BFCL's long-context category adds to the APIs' state and results (its {@code
 * long_context.py}, Apache License 2.0, as JSON; Python's {@code ...} is {@link #ELLIPSIS}).
 */
final class LongContext {

    /** Python's {@code Ellipsis}. */
    static final Object ELLIPSIS = new Object() {
        @Override
        public String toString() {
            return "Ellipsis";
        }
    };

    private static Map<String, Object> constants;

    private LongContext() {
    }

    /** A fresh copy of one of the constants. */
    static synchronized Object get(String name) {
        if (constants == null) {
            try (InputStream in = LongContext.class.getResourceAsStream("long_context.json")) {
                if (in == null) {
                    throw new IllegalStateException("long_context.json is missing");
                }
                constants = Json.object(Json.parse(new String(in.readAllBytes(), StandardCharsets.UTF_8)));
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        }
        return python(constants.get(name));
    }

    private static Object python(Object v) {
        if (v instanceof Map<?, ?> m) {
            if (m.size() == 1 && "Ellipsis".equals(m.get("__python__"))) {
                return ELLIPSIS;
            }
            Map<Object, Object> out = new LinkedHashMap<>();
            m.forEach((k, x) -> out.put(k, python(x)));
            return out;
        }
        if (v instanceof List<?> l) {
            List<Object> out = new ArrayList<>();
            l.forEach(x -> out.add(python(x)));
            return out;
        }
        return v;
    }

    static String text(String name) {
        return (String) get(name);
    }

    @SuppressWarnings("unchecked")
    static List<Object> list(String name) {
        return (List<Object>) get(name);
    }

    @SuppressWarnings("unchecked")
    static Map<Object, Object> map(String name) {
        return (Map<Object, Object>) get(name);
    }
}
