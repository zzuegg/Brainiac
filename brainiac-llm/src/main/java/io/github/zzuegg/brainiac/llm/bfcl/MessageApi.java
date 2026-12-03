package io.github.zzuegg.brainiac.llm.bfcl;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** BFCL's {@code MessageAPI}: users of a workspace sending each other messages. */
final class MessageApi extends Api {

    private Py.Random random;
    private Set<Object> generatedIds;
    private Object userCount;
    private Map<Object, Object> userMap;
    private List<Object> inbox;
    private Object messageCount;
    private Object currentUser;

    MessageApi() {
        super("list_users()", "get_user_id(user)", "message_login(user_id)", "message_get_login_status()",
                "send_message(receiver_id, message)", "delete_message(receiver_id)", "view_messages_sent()",
                "add_contact(user_name)", "search_messages(keyword)", "get_message_stats()");
    }

    @Override
    String name() {
        return "MessageAPI";
    }

    @Override
    @SuppressWarnings("unchecked")
    void load(Map<String, Object> scenario, boolean longContext) {
        random = new Py.Random(Py.l(scenario.getOrDefault("random_seed", 200191L)));
        Object ids = scenario("generated_ids", scenario, new LinkedHashSet<>());
        generatedIds = ids instanceof Set<?> s ? (Set<Object>) s : new LinkedHashSet<>((List<Object>) ids);
        userCount = scenario(scenario, "user_count", 4L);
        userMap = (Map<Object, Object>) scenario(scenario, "user_map",
                dict("Alice", "USR001", "Bob", "USR002", "Catherine", "USR003", "Daniel", "USR004"));
        inbox = (List<Object>) scenario(scenario, "inbox", List.of(dict("USR002", "My name is Alice. I want to connect."),
                dict("USR003", "Could you upload the file?"), dict("USR004", "Could you upload the file?")));
        messageCount = scenario(scenario, "message_count", 3L);
        currentUser = scenario(scenario, "current_user", null);
    }

    private static Object scenario(String key, Map<String, Object> scenario, Object otherwise) {
        return scenario(scenario, key, otherwise);
    }

    @Override
    Map<String, Object> state() {
        Map<String, Object> s = new LinkedHashMap<>();
        s.put("generated_ids", generatedIds);
        s.put("user_count", userCount);
        s.put("user_map", userMap);
        s.put("inbox", inbox);
        s.put("message_count", messageCount);
        s.put("current_user", currentUser);
        return s;
    }

    private static Map<String, Object> error(String message) {
        return dict("error", message);
    }

    private static Map.Entry<?, ?> first(Object message) {
        Map<?, ?> m = (Map<?, ?>) message;
        if (m.isEmpty()) {
            throw new Py.Error("list index out of range");
        }
        return m.entrySet().iterator().next();
    }

    @Override
    Object run(String method, Args a) {
        return switch (method) {
            case "list_users" -> dict("user_list", new ArrayList<>(userMap.keySet()));
            case "get_user_id" -> {
                Object user = a.get("user");
                yield Py.has(userMap, user) ? dict("user_id", Py.get(userMap, user))
                        : error("User '" + Py.str(user) + "' not found in the workspace.");
            }
            case "message_login" -> {
                Object id = a.get("user_id");
                if (!Py.contains(userMap.values(), id)) {
                    yield dict("login_status", false, "message", "User ID '" + Py.str(id) + "' not found.");
                }
                currentUser = id;
                yield dict("login_status", true, "message", "User '" + Py.str(id) + "' logged in successfully.");
            }
            case "message_get_login_status" -> dict("login_status", Py.truthy(currentUser));
            case "send_message" -> {
                if (!Py.truthy(currentUser)) {
                    yield error("No user is currently logged in.");
                }
                Object receiver = a.get("receiver_id");
                if (!Py.contains(userMap.values(), receiver)) {
                    yield error("Receiver ID '" + Py.str(receiver) + "' not found.");
                }
                long id = random.randint(10000, 99999);
                while (Py.contains(generatedIds, id)) {
                    id = random.randint(10000, 99999);
                }
                generatedIds.add(id);
                Map<Object, Object> message = new LinkedHashMap<>();
                message.put(receiver, a.get("message"));
                inbox.add(message);
                messageCount = Py.add(messageCount, 1L);
                yield dict("sent_status", true, "message_id", dict("new_id", id), "message",
                        "Message sent to '" + Py.str(receiver) + "' successfully.");
            }
            case "delete_message" -> {
                if (!Py.truthy(currentUser)) {
                    yield error("No user is currently logged in.");
                }
                Object receiver = a.get("receiver_id");
                for (int i = inbox.size() - 1; i >= 0; i--) {
                    Map.Entry<?, ?> e = first(inbox.get(i));
                    if (Py.eq(e.getKey(), receiver)) {
                        Py.removeFirst(inbox, inbox.get(i));   // list.remove: the first equal message
                        yield dict("deleted_status", true, "receiver_id", e.getKey(), "message",
                                "Receiver " + Py.str(receiver) + "'s latest message deleted successfully.");
                    }
                }
                yield error("Receiver ID " + Py.str(receiver) + " not found.");
            }
            case "view_messages_sent" -> {
                if (!Py.truthy(currentUser)) {
                    yield error("No user is currently logged in.");
                }
                Map<Object, Object> sent = new LinkedHashMap<>();
                for (Object m : inbox) {
                    Map.Entry<?, ?> e = first(m);
                    @SuppressWarnings("unchecked")
                    List<Object> list = (List<Object>) sent.computeIfAbsent(e.getKey(), k -> new ArrayList<>());
                    list.add(e.getValue());
                }
                yield dict("messages", sent);
            }
            case "add_contact" -> {
                Object user = a.get("user_name");
                if (Py.has(userMap, user)) {
                    yield error("User name '" + Py.str(user) + "' already exists.");
                }
                userCount = Py.add(userCount, 1L);
                String digits = Py.str(userCount);
                String id = "USR" + "0".repeat(Math.max(0, 3 - digits.length())) + digits;
                if (Py.contains(userMap.values(), id)) {
                    yield error("User ID '" + id + "' already exists.");
                }
                userMap.put(user, id);
                yield dict("added_status", true, "user_id", id, "message",
                        "Contact '" + Py.str(user) + "' added successfully.");
            }
            case "search_messages" -> {
                if (!Py.truthy(currentUser)) {
                    yield error("No user is currently logged in.");
                }
                String keyword = a.text("keyword").toLowerCase(java.util.Locale.ROOT);
                List<Object> results = new ArrayList<>();
                for (Object m : inbox) {
                    Map.Entry<?, ?> e = first(m);
                    if (e.getValue() instanceof String content && content.toLowerCase(java.util.Locale.ROOT).contains(keyword)) {
                        results.add(dict("receiver_id", e.getKey(), "message", content));
                    }
                }
                yield dict("results", results);
            }
            case "get_message_stats" -> {
                if (!Py.truthy(currentUser)) {
                    yield error("No user is currently logged in.");
                }
                Set<Object> contacts = new LinkedHashSet<>();
                long received = 0;
                for (Object m : inbox) {
                    received++;
                    contacts.add(first(m).getKey());
                }
                yield dict("stats", dict("received_count", received, "total_contacts", (long) contacts.size()));
            }
            default -> throw new IllegalStateException(method);
        };
    }
}
