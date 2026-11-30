package io.github.zzuegg.brainiac.llm.bfcl;

import java.math.BigDecimal;
import java.math.MathContext;
import java.math.RoundingMode;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * BFCL's {@code MathAPI}: arithmetic without state. The logarithm (mpmath there) and square
 * root (decimal there) answer with a value of the requested precision, written as those
 * libraries write theirs.
 */
final class MathApi extends Api {

    MathApi() {
        super("logarithm(value, base, precision)", "mean(numbers)", "standard_deviation(numbers)",
                "si_unit_conversion(value, unit_in, unit_out)", "imperial_si_conversion(value, unit_in, unit_out)",
                "add(a, b)", "subtract(a, b)", "multiply(a, b)", "divide(a, b)", "power(base, exponent)",
                "square_root(number, precision)", "absolute_value(number)", "round_number(number, decimal_places=0)",
                "percentage(part, whole)", "min_value(numbers)", "max_value(numbers)", "sum_values(numbers)");
    }

    @Override
    String name() {
        return "MathAPI";
    }

    @Override
    void load(Map<String, Object> scenario, boolean longContext) {
        // stateless: BFCL never loads a scenario into it
    }

    @Override
    Map<String, Object> state() {
        return Map.of();
    }

    private static Map<String, Object> result(Object value) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("result", value);
        return m;
    }

    private static Map<String, Object> error(String message) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("error", message);
        return m;
    }

    private static Object sum(List<Object> numbers) {
        Object total = 0L;
        for (Object n : numbers) {
            total = Py.add(total, n);
        }
        return total;
    }

    @Override
    Object run(String method, Args a) {
        try {
            return switch (method) {
                case "logarithm" -> {
                    int precision = (int) Py.l(a.get("precision"));
                    double v = Math.log(Py.d(a.get("value"))) / Math.log(Py.d(a.get("base")));
                    if (Double.isNaN(v) || Double.isInfinite(v)) {
                        yield error("math domain error");
                    }
                    yield result(new Py.Exact("mpf", Py.significant(new BigDecimal(v), precision, true)));
                }
                case "mean" -> {
                    List<Object> n = a.list("numbers");
                    yield n.isEmpty() ? error("Cannot calculate mean of an empty list")
                            : result(Py.div(sum(n), (long) n.size()));
                }
                case "standard_deviation" -> {
                    List<Object> n = a.list("numbers");
                    if (n.isEmpty()) {
                        yield error("Cannot calculate standard deviation of an empty list");
                    }
                    Object mean = Py.div(sum(n), (long) n.size());
                    Object squares = 0L;
                    for (Object x : n) {
                        squares = Py.add(squares, Py.pow(Py.sub(x, mean), 2L));
                    }
                    yield result(Math.sqrt(Py.d(Py.div(squares, (long) n.size()))));
                }
                case "si_unit_conversion" -> {
                    Map<String, Object> toMeters = dict("km", 1000L, "m", 1L, "cm", 0.01, "mm", 0.001, "um", 1e-06,
                            "nm", 1e-09);
                    Object value = a.get("value");
                    if (!(value instanceof Long || value instanceof Double || value instanceof Boolean)) {
                        yield error("Value must be a number");
                    }
                    Object in = a.get("unit_in");
                    Object out = a.get("unit_out");
                    if (!Py.has(toMeters, in) || !Py.has(toMeters, out)) {
                        yield error("Conversion from '" + Py.str(in) + "' to '" + Py.str(out) + "' is not supported");
                    }
                    Object meters = Py.mul(value, Py.get(toMeters, in));
                    yield result(Py.mul(meters, Py.div(1L, Py.get(toMeters, out))));
                }
                case "imperial_si_conversion" -> {
                    Map<String, Object> conversion = dict("cm_to_in", 0.393701, "in_to_cm", 2.54, "m_to_ft", 3.28084,
                            "ft_to_m", 0.3048, "m_to_yd", 1.09361, "yd_to_m", 0.9144, "km_to_miles", 0.621371,
                            "miles_to_km", 1.60934, "kg_to_lb", 2.20462, "lb_to_kg", 0.453592, "celsius_to_fahrenheit",
                            1.8, "fahrenheit_to_celsius", 5.0 / 9);
                    Object value = a.get("value");
                    if (!(value instanceof Long || value instanceof Double || value instanceof Boolean)) {
                        yield error("Value must be a number");
                    }
                    Object in = a.get("unit_in");
                    Object out = a.get("unit_out");
                    if (Py.eq(in, out)) {
                        yield result(value);
                    }
                    String key = Py.str(in) + "_to_" + Py.str(out);
                    if (!conversion.containsKey(key)) {
                        yield error("Conversion from '" + Py.str(in) + "' to '" + Py.str(out) + "' is not supported");
                    }
                    Object factor = conversion.get(key);
                    if ("celsius".equals(in) && "fahrenheit".equals(out)) {
                        yield result(Py.add(Py.mul(value, factor), 32L));
                    }
                    if ("fahrenheit".equals(in) && "celsius".equals(out)) {
                        yield result(Py.mul(Py.sub(value, 32L), factor));
                    }
                    yield result(Py.mul(value, factor));
                }
                case "add" -> result(Py.add(a.get("a"), a.get("b")));
                case "subtract" -> result(Py.sub(a.get("a"), a.get("b")));
                case "multiply" -> {
                    if (!(a.get("a") instanceof Long || a.get("a") instanceof Double)
                            || !(a.get("b") instanceof Long || a.get("b") instanceof Double)) {
                        yield error("Both inputs must be numbers");
                    }
                    yield result(Py.mul(a.get("a"), a.get("b")));
                }
                case "divide" -> {
                    if (Py.isNumber(a.get("b")) && Py.d(a.get("b")) == 0) {
                        yield error("Cannot divide by zero");
                    }
                    yield result(Py.div(a.get("a"), a.get("b")));
                }
                case "power" -> result(Py.pow(a.get("base"), a.get("exponent")));
                case "square_root" -> {
                    Object number = a.get("number");
                    if (Py.compare(number, 0L) < 0) {
                        yield error("Cannot calculate square root of a negative number");
                    }
                    int precision = (int) Py.l(a.get("precision"));
                    if (precision < 1) {
                        yield error("Input must be a number or computation resulted in an invalid operation");
                    }
                    BigDecimal exact = number instanceof Double x ? new BigDecimal(x) : BigDecimal.valueOf(Py.l(number));
                    BigDecimal root = exact.sqrt(new MathContext(precision, RoundingMode.HALF_EVEN));
                    yield result(new Py.Exact("Decimal", root.toString()));
                }
                case "absolute_value" -> result(Py.abs(a.get("number")));
                case "round_number" -> result(Py.round(a.get("number"), Py.l(a.get("decimal_places"))));
                case "percentage" -> {
                    if (Py.isNumber(a.get("whole")) && Py.d(a.get("whole")) == 0) {
                        yield error("Whole value cannot be zero");
                    }
                    yield result(Py.mul(Py.div(a.get("part"), a.get("whole")), 100L));
                }
                case "min_value", "max_value" -> {
                    List<Object> n = a.list("numbers");
                    if (n.isEmpty()) {
                        yield error("Cannot find " + (method.equals("min_value") ? "minimum" : "maximum")
                                + " of an empty list");
                    }
                    Object best = n.getFirst();
                    for (Object x : n.subList(1, n.size())) {
                        int c = Py.compare(x, best);
                        if (method.equals("min_value") ? c < 0 : c > 0) {
                            best = x;
                        }
                    }
                    yield result(best);
                }
                case "sum_values" -> {
                    List<Object> n = a.list("numbers");
                    yield n.isEmpty() ? error("Cannot calculate sum of an empty list") : result(sum(n));
                }
                default -> throw new IllegalStateException(method);
            };
        } catch (Py.Error e) {
            // the methods catch TypeError (and the logarithm everything) into their own messages
            return switch (method) {
                case "logarithm" -> error(e.getMessage());
                case "mean", "standard_deviation", "min_value", "max_value", "sum_values" ->
                        error("All elements in the list must be numbers");
                case "add", "subtract", "multiply", "divide", "power", "percentage" -> {
                    if (e.getMessage().contains("division by zero")) {
                        throw e;
                    }
                    yield error("Both inputs must be numbers");
                }
                case "absolute_value" -> error("Input must be a number");
                case "round_number" -> error("First input must be a number, second input must be an integer");
                case "square_root" -> error("Input must be a number or computation resulted in an invalid operation");
                default -> throw e;
            };
        }
    }
}
