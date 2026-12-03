package io.github.zzuegg.brainiac.llm.bfcl;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/** BFCL's {@code TicketAPI}: support tickets created, edited, resolved and closed. */
final class TicketApi extends Api {

    private List<Object> queue;
    private Object counter;
    private Object currentUser;

    TicketApi() {
        super("create_ticket(title, description='', priority=1)", "get_ticket(ticket_id)", "close_ticket(ticket_id)",
                "resolve_ticket(ticket_id, resolution)", "edit_ticket(ticket_id, updates)",
                "ticket_login(username, password)", "ticket_get_login_status()", "logout()",
                "get_user_tickets(status=None)");
    }

    @Override
    String name() {
        return "TicketAPI";
    }

    @Override
    @SuppressWarnings("unchecked")
    void load(Map<String, Object> scenario, boolean longContext) {
        queue = (List<Object>) scenario(scenario, "ticket_queue", new ArrayList<>());
        counter = scenario(scenario, "ticket_counter", 1L);
        currentUser = scenario(scenario, "current_user", null);
    }

    @Override
    Map<String, Object> state() {
        Map<String, Object> s = new LinkedHashMap<>();
        s.put("ticket_queue", queue);
        s.put("ticket_counter", counter);
        s.put("current_user", currentUser);
        return s;
    }

    @SuppressWarnings("unchecked")
    private Map<Object, Object> find(Object id) {
        for (Object t : queue) {
            if (Py.eq(((Map<Object, Object>) t).get("id"), id)) {
                return (Map<Object, Object>) t;
            }
        }
        return null;
    }

    private static Map<String, Object> error(String message) {
        return dict("error", message);
    }

    @Override
    @SuppressWarnings("unchecked")
    Object run(String method, Args a) {
        return switch (method) {
            case "create_ticket" -> {
                if (!Py.truthy(currentUser)) {
                    yield error("User not authenticated. Please log in to create a ticket.");
                }
                Object priority = a.get("priority");
                if (Py.compare(priority, 1L) < 0 || Py.compare(priority, 5L) > 0) {
                    yield error("Invalid priority. Priority must be between 1 and 5.");
                }
                Map<Object, Object> ticket = dict("id", counter, "title", a.get("title"), "description",
                        a.get("description"), "status", "Open", "priority", priority, "created_by", currentUser);
                queue.add(ticket);
                counter = Py.add(counter, 1L);
                yield ticket;
            }
            case "get_ticket" -> {
                Map<Object, Object> t = find(a.get("ticket_id"));
                yield t != null && !t.isEmpty() ? t : error("Ticket with ID " + Py.str(a.get("ticket_id")) + " not found.");
            }
            case "close_ticket", "resolve_ticket" -> {
                Object id = a.get("ticket_id");
                Map<Object, Object> t = find(id);
                if (t == null || t.isEmpty()) {
                    yield error("Ticket with ID " + Py.str(id) + " not found.");
                }
                String status = method.equals("close_ticket") ? "Closed" : "Resolved";
                if (Py.eq(t.get("status"), status)) {
                    yield error("Ticket with ID " + Py.str(id) + " is already " + status.toLowerCase(Locale.ROOT) + ".");
                }
                t.put("status", status);
                if (method.equals("resolve_ticket")) {
                    t.put("resolution", a.get("resolution"));
                }
                yield dict("status", "Ticket " + Py.str(id) + " has been " + status.toLowerCase(Locale.ROOT)
                        + " successfully.");
            }
            case "edit_ticket" -> {
                Object id = a.get("ticket_id");
                Map<Object, Object> t = find(id);
                if (t == null || t.isEmpty()) {
                    yield error("Ticket with ID " + Py.str(id) + " not found.");
                }
                if (!(a.get("updates") instanceof Map<?, ?> updates)) {
                    throw new Py.Error("'" + Py.typeName(a.get("updates")) + "' object has no attribute 'keys'");
                }
                Set<Object> invalid = new LinkedHashSet<>();
                for (Object k : updates.keySet()) {
                    if (!Set.of("title", "description", "status", "priority").contains(k)) {
                        invalid.add(k);
                    }
                }
                if (!invalid.isEmpty()) {
                    List<String> names = new ArrayList<>();
                    invalid.forEach(k -> names.add(Py.str(k)));
                    yield error("Invalid fields for update: " + String.join(", ", names));
                }
                updates.forEach((k, v) -> {
                    if (v != null) {
                        t.put(k, v);
                    }
                });
                yield dict("status", "Ticket " + Py.str(id) + " has been updated successfully.");
            }
            case "ticket_login" -> {
                if (Py.truthy(a.get("username")) && Py.truthy(a.get("password"))) {
                    currentUser = a.get("username");
                    yield dict("success", true);
                }
                yield dict("success", false);
            }
            case "ticket_get_login_status" -> dict("login_status", Py.truthy(currentUser));
            case "logout" -> {
                if (Py.truthy(currentUser)) {
                    currentUser = null;
                    yield dict("success", true);
                }
                yield dict("success", false);
            }
            case "get_user_tickets" -> {
                if (!Py.truthy(currentUser)) {
                    yield new ArrayList<>(List.of(error("User not authenticated. Please log in to view tickets.")));
                }
                List<Object> mine = new ArrayList<>();
                for (Object t : queue) {
                    if (Py.eq(((Map<Object, Object>) t).get("created_by"), currentUser)) {
                        mine.add(t);
                    }
                }
                Object status = a.get("status");
                if (Py.truthy(status)) {
                    String want = Py.str(status).toLowerCase(Locale.ROOT);
                    mine.removeIf(t -> !String.valueOf(((Map<Object, Object>) t).get("status")).toLowerCase(Locale.ROOT)
                            .equals(want));
                }
                yield mine;
            }
            default -> throw new IllegalStateException(method);
        };
    }
}
