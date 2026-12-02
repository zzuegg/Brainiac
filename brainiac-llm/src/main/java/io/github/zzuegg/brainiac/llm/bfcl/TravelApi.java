package io.github.zzuegg.brainiac.llm.bfcl;

import java.time.LocalDate;
import java.time.format.DateTimeFormatter;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** BFCL's {@code TravelAPI} (travel_booking): flights, credit cards, invoices and insurance. */
final class TravelApi extends Api {

    private static final String[] AIRPORTS = {"RMS", "SBK", "MPC", "SVP", "SHD", "CDG", "LHR", "SSV", "OKD", "WLB", "PEK",
        "HND", "HKG", "CIA", "CRH", "ATV", "PHV", "GFD", "SFO", "LAX", "JFK", "ORD", "BOS"};

    // BFCL's base_costs, in its order: from, to, cost
    private static final String COSTS = "SFO LAX 200,SFO JFK 500,SFO ORD 400,SFO BOS 450,SFO RMS 300,SFO SBK 350,SFO MPC 370,"
            + "SFO SVP 320,SFO SHD 330,SFO SSV 340,SFO OKD 360,SFO WLB 310,SFO CRH 380,SFO ATV 390,SFO PHV 420,SFO GFD 430,"
            + "SFO CIA 700,LAX SFO 100,LAX JFK 600,LAX ORD 500,LAX BOS 550,LAX RMS 310,LAX SBK 320,LAX MPC 330,LAX SVP 340,"
            + "LAX SHD 350,LAX SSV 360,LAX OKD 370,LAX WLB 380,LAX CRH 390,LAX ATV 400,LAX PHV 410,LAX GFD 420,LAX HND 430,"
            + "JFK ORD 300,JFK BOS 250,JFK RMS 450,JFK SBK 460,JFK MPC 470,JFK SVP 480,JFK SHD 490,JFK SSV 500,JFK OKD 510,"
            + "JFK WLB 520,JFK CRH 530,JFK ATV 540,JFK PHV 550,JFK GFD 560,JFK LAX 570,JFK HND 800,JFK PVG 950,JFK PEK 1000,"
            + "ORD LAX 180,ORD BOS 200,ORD RMS 350,ORD SBK 360,ORD MPC 370,ORD SVP 380,ORD SHD 390,ORD SSV 400,ORD OKD 410,"
            + "ORD WLB 420,ORD CRH 430,ORD ATV 440,ORD PHV 450,ORD GFD 460,BOS RMS 400,BOS SBK 410,BOS MPC 420,BOS SVP 430,"
            + "BOS SHD 440,BOS SSV 450,BOS OKD 460,BOS WLB 470,BOS CRH 480,BOS ATV 490,BOS PHV 500,BOS GFD 510,RMS BOS 200,"
            + "RMS JFK 210,RMS SBK 220,RMS MPC 230,RMS SVP 240,RMS SHD 250,RMS SSV 260,RMS OKD 270,RMS WLB 280,RMS CRH 290,"
            + "RMS ATV 300,RMS PHV 310,RMS GFD 320,RMS LAX 330,SBK MPC 200,SBK SVP 210,SBK SHD 220,SBK SSV 230,SBK OKD 240,"
            + "SBK WLB 250,SBK CRH 260,SBK ATV 270,SBK PHV 280,SBK GFD 290,MPC SVP 210,MPC SHD 220,MPC SSV 230,MPC OKD 240,"
            + "MPC WLB 250,MPC CRH 260,MPC ATV 270,MPC PHV 280,MPC GFD 290,SVP SHD 230,SVP SSV 240,SVP OKD 250,SVP WLB 260,"
            + "SVP CRH 270,SVP ATV 280,SVP PHV 290,SVP GFD 300,SHD SSV 220,SHD OKD 230,SHD WLB 240,SHD CRH 250,SHD ATV 260,"
            + "SHD PHV 270,SHD GFD 280,SSV OKD 240,SSV WLB 250,SSV CRH 260,SSV ATV 270,SSV PHV 280,SSV GFD 290,OKD WLB 230,"
            + "OKD CRH 240,OKD ATV 250,OKD PHV 260,OKD GFD 270,WLB CRH 250,WLB ATV 260,WLB PHV 270,WLB GFD 280,CRH ATV 240,"
            + "CRH PHV 250,CRH GFD 260,CRH SFO 270,CRH RMS 280,CRH HKG 290,CRH JFK 300,ATV PHV 230,ATV GFD 240,PHV GFD 220,"
            + "LHR CDG 100,OKD LAX 220";

    private static final Map<String, Long> BASE_COSTS = new LinkedHashMap<>();

    static {
        for (String route : COSTS.split(",")) {
            String[] p = route.split(" ");
            BASE_COSTS.put(p[0] + "|" + p[1], Long.parseLong(p[2]));
        }
    }

    private Py.Random random;
    private Map<Object, Object> creditCards;
    private Map<Object, Object> bookings;
    private Object accessToken;
    private Object tokenType;
    private Object tokenExpiresIn;
    private Object tokenScope;
    private Object firstName;
    private Object lastName;
    private Object budgetLimit;
    private boolean longContext;
    private Map<String, Object> costLookup = new LinkedHashMap<>();

    TravelApi() {
        super("authenticate_travel(client_id, client_secret, refresh_token, grant_type, user_first_name, user_last_name)",
                "travel_get_login_status()", "get_budget_fiscal_year(lastModifiedAfter=None, includeRemoved=None)",
                "register_credit_card(access_token, card_number, expiration_date, cardholder_name, card_verification_number)",
                "get_flight_cost(travel_from, travel_to, travel_date, travel_class)",
                "get_credit_card_balance(access_token, card_id)",
                "book_flight(access_token, card_id, travel_date, travel_from, travel_to, travel_class)",
                "retrieve_invoice(access_token, booking_id=None, insurance_id=None)", "get_booking_history(access_token)",
                "list_all_airports()", "cancel_booking(access_token, booking_id)",
                "compute_exchange_rate(base_currency, target_currency, value)",
                "verify_traveler_information(first_name, last_name, date_of_birth, passport_number)",
                "set_budget_limit(access_token, budget_limit)", "get_nearest_airport_by_city(location)",
                "purchase_insurance(access_token, insurance_type, booking_id, insurance_cost, card_id)",
                "contact_customer_support(booking_id, message)", "get_all_credit_cards()");
    }

    @Override
    String name() {
        return "TravelAPI";
    }

    @Override
    @SuppressWarnings("unchecked")
    void load(Map<String, Object> scenario, boolean longContext) {
        random = new Py.Random(Py.l(scenario.getOrDefault("random_seed", 141053L)));
        creditCards = (Map<Object, Object>) scenario(scenario, "credit_card_list", new LinkedHashMap<>());
        bookings = (Map<Object, Object>) scenario(scenario, "booking_record", new LinkedHashMap<>());
        accessToken = scenario(scenario, "access_token", null);
        tokenType = scenario(scenario, "token_type", null);
        tokenExpiresIn = scenario(scenario, "token_expires_in", null);
        tokenScope = scenario(scenario, "token_scope", null);
        firstName = scenario(scenario, "user_first_name", null);
        lastName = scenario(scenario, "user_last_name", null);
        budgetLimit = scenario(scenario, "budget_limit", null);
        this.longContext = longContext;
        if (longContext) {
            LongContext.map("CREDIT_CARD_EXTENSION").forEach(creditCards::putIfAbsent);
            LongContext.map("BOOKING_RECORD_EXTENSION").forEach(bookings::putIfAbsent);
        }
    }

    @Override
    Map<String, Object> state() {
        Map<String, Object> s = new LinkedHashMap<>();
        s.put("credit_card_list", creditCards);
        s.put("booking_record", bookings);
        s.put("access_token", accessToken);
        s.put("token_type", tokenType);
        s.put("token_expires_in", tokenExpiresIn);
        s.put("token_scope", tokenScope);
        s.put("user_first_name", firstName);
        s.put("user_last_name", lastName);
        s.put("budget_limit", budgetLimit);
        s.put("long_context", longContext);
        return s;
    }

    private static Map<String, Object> error(String message) {
        return dict("error", message);
    }

    @SuppressWarnings("unchecked")
    private static Map<Object, Object> map(Object o) {
        return (Map<Object, Object>) o;
    }

    private boolean expired() {
        return Py.eq(tokenExpiresIn, 0L);
    }

    /** Python's {@code float(x)}: numbers, and strings that spell one. */
    private static double toFloat(Object x) {
        if (x instanceof String s) {
            try {
                return Double.parseDouble(s.strip());
            } catch (NumberFormatException e) {
                throw new Py.Error("could not convert string to float: " + Py.repr(s));
            }
        }
        if (!Py.isNumber(x)) {
            throw Py.typeError("float() argument must be a string or a real number, not '" + Py.typeName(x) + "'");
        }
        return Py.d(x);
    }

    private Map<String, Object> flightCost(Object from, Object to, Object date, Object travelClass) {
        String route = Py.str(from) + "|" + Py.str(to);
        if (!(from instanceof String) || !(to instanceof String) || !BASE_COSTS.containsKey(route)) {
            throw new Py.Error("No available route for the given airports.");
        }
        long factor = switch (travelClass instanceof String s ? s : "") {
            case "economy" -> 1;
            case "business" -> 2;
            case "first" -> 5;
            default -> throw new Py.Error("Invalid travel class. Options are: economy, business, first.");
        };
        if (!(date instanceof String d)) {
            throw Py.typeError("'" + Py.typeName(date) + "' object is not iterable");
        }
        int digits = 0;
        for (char c : d.toCharArray()) {
            if (Character.isDigit(c)) {
                digits += Character.digit(c, 10);
            }
        }
        long multiplier = digits % 2 == 0 ? 2 : 1;
        List<Object> costs = new ArrayList<>();
        if (longContext) {
            costLookup = new LinkedHashMap<>();
            for (Map.Entry<String, Long> e : BASE_COSTS.entrySet()) {
                double cost = (double) (e.getValue() * factor * multiplier);
                String[] p = e.getKey().split("\\|");
                costLookup.put(p[0] + "|" + p[1] + "|" + travelClass + "|" + d, cost);
                costs.add(cost);
            }
        } else {
            double cost = (double) (BASE_COSTS.get(route) * factor * multiplier);
            costs.add(cost);
            costLookup = new LinkedHashMap<>();
            costLookup.put(route + "|" + travelClass + "|" + d, cost);
        }
        return dict("travel_cost_list", costs);
    }

    @Override
    Object run(String method, Args a) {
        return switch (method) {
            case "authenticate_travel" -> {
                tokenExpiresIn = 2L;
                accessToken = Long.toString(random.randint(100000, 999999));
                tokenType = "Bearer";
                tokenScope = a.get("grant_type");
                firstName = a.get("user_first_name");
                lastName = a.get("user_last_name");
                yield dict("expires_in", 2L, "access_token", accessToken, "token_type", "Bearer", "scope", tokenScope);
            }
            case "travel_get_login_status" -> dict("status", !(tokenExpiresIn == null || Py.eq(tokenExpiresIn, 0L)));
            case "get_budget_fiscal_year" -> dict("budget_fiscal_year", "2018");
            case "register_credit_card" -> {
                if (tokenExpiresIn == null) {
                    yield error("Token not initialized");
                }
                if (expired()) {
                    yield error("Token expired");
                }
                if (!Py.eq(a.get("access_token"), accessToken)) {
                    yield error("Invalid access token");
                }
                if (Py.has(creditCards, a.get("card_number"))) {
                    yield error("Card already registered");
                }
                String id = Long.toString(random.randint(100000000000L, 999999999999L));
                creditCards.put(id, dict("card_number", a.get("card_number"), "expiration_date", a.get("expiration_date"),
                        "cardholder_name", a.get("cardholder_name"), "card_verification_number",
                        a.get("card_verification_number"), "balance", random.randint(10000, 99999)));
                yield dict("card_id", id);
            }
            case "get_flight_cost" -> flightCost(a.get("travel_from"), a.get("travel_to"), a.get("travel_date"),
                    a.get("travel_class"));
            case "get_credit_card_balance" -> {
                if (expired()) {
                    yield error("Token expired");
                }
                if (!Py.eq(a.get("access_token"), accessToken)) {
                    yield error("Invalid access token");
                }
                Object card = a.get("card_id");
                if (!Py.has(creditCards, card)) {
                    yield error("Card not registered. Here are a list of card_id's: "
                            + Py.repr(new ArrayList<>(creditCards.keySet())));
                }
                yield dict("card_balance", map(Py.get(creditCards, card)).get("balance"));
            }
            case "book_flight" -> {
                if (expired()) {
                    yield dict("booking_status", false, "error", "Token expired");
                }
                if (!Py.eq(a.get("access_token"), accessToken)) {
                    yield dict("booking_status", false, "error", "Invalid access token");
                }
                Object card = a.get("card_id");
                if (!Py.has(creditCards, card)) {
                    yield dict("booking_status", false, "error", "Card not registered");
                }
                Map<Object, Object> cardInfo = map(Py.get(creditCards, card));
                if (!cardInfo.containsKey("balance")) {
                    yield dict("booking_status", false, "error", "Balance not found");
                }
                Object from = a.get("travel_from");
                Object to = a.get("travel_to");
                List<Object> airports = List.of((Object[]) AIRPORTS);
                if (!Py.contains(airports, from)) {
                    yield dict("booking_status", false, "error", "Invalid departure airport code: " + Py.str(from));
                }
                if (!Py.contains(airports, to)) {
                    yield dict("booking_status", false, "error", "Invalid destination airport code: " + Py.str(to));
                }
                Object date = a.get("travel_date");
                try {
                    LocalDate.parse(Py.str(date), DateTimeFormatter.ofPattern("uuuu-M-d"));
                } catch (DateTimeParseException e) {
                    yield dict("booking_status", false, "error", "Invalid date format. Use YYYY-MM-DD.");
                }
                Object travelClass = a.get("travel_class");
                if (!List.of("economy", "business", "first").contains(travelClass)) {
                    yield dict("booking_status", false, "error",
                            "Invalid travel class. Must be one of {'economy', 'business', 'first'}");
                }
                Object cost;
                try {
                    flightCost(from, to, date, travelClass);
                    cost = costLookup.get(Py.str(from) + "|" + Py.str(to) + "|" + travelClass + "|" + date);
                    if (cost == null) {
                        yield dict("booking_status", false, "error", "No available route for the given parameters");
                    }
                } catch (Py.Error e) {
                    yield dict("booking_status", false, "error", e.getMessage());
                }
                if (Py.compare(cardInfo.get("balance"), cost) < 0) {
                    yield dict("booking_status", false, "error", "Insufficient funds");
                }
                if (budgetLimit != null && Py.compare(cardInfo.get("balance"), budgetLimit) < 0) {
                    yield dict("booking_status", false, "error", "Balance is less than budget limit");
                }
                cardInfo.put("balance", Py.sub(cardInfo.get("balance"), cost));
                String bookingId = Long.toString(random.randint(1000000, 9999999));
                String transactionId = Long.toString(random.randint(10000000, 99999999));
                bookings.put(bookingId, dict("card_id", card, "travel_date", date, "travel_from", from, "travel_to", to,
                        "travel_class", travelClass, "travel_cost", cost, "transaction_id", transactionId));
                yield dict("booking_id", bookingId, "transaction_id", transactionId, "booking_status", true,
                        "booking_history", longContext ? bookings : new LinkedHashMap<>());
            }
            case "retrieve_invoice" -> {
                if (expired()) {
                    yield error("Token expired");
                }
                if (!Py.eq(a.get("access_token"), accessToken)) {
                    yield error("Invalid access token");
                }
                Object id = a.get("booking_id");
                if (!Py.has(bookings, id)) {
                    yield error("Booking not found");
                }
                Map<Object, Object> b = map(Py.get(bookings, id));
                yield dict("invoice", dict("booking_id", id, "travel_date", b.get("travel_date"), "travel_from",
                        b.get("travel_from"), "travel_to", b.get("travel_to"), "travel_class", b.get("travel_class"),
                        "travel_cost", b.get("travel_cost"), "transaction_id", b.get("transaction_id")));
            }
            case "get_booking_history" -> {
                if (expired()) {
                    yield error("Token expired");
                }
                if (!Py.eq(a.get("access_token"), accessToken)) {
                    yield error("Invalid access token");
                }
                yield dict("booking_history", Py.copy(bookings));
            }
            case "list_all_airports" -> new ArrayList<>(List.of((Object[]) AIRPORTS));
            case "cancel_booking" -> {
                if (expired()) {
                    yield dict("cancel_status", false, "error", "Token expired");
                }
                if (!Py.eq(a.get("access_token"), accessToken)) {
                    yield dict("cancel_status", false, "error", "Invalid access token");
                }
                Object id = a.get("booking_id");
                if (!Py.has(bookings, id)) {
                    yield dict("cancel_status", false, "error", "Booking not found");
                }
                Map<Object, Object> b = map(Py.get(bookings, id));
                Object card = b.get("card_id");
                Map<Object, Object> cardInfo = map(Py.get(creditCards, card));
                if (cardInfo == null) {
                    throw new Py.Error(Py.repr(card));   // KeyError
                }
                cardInfo.put("balance", Py.add(cardInfo.get("balance"), b.get("travel_cost")));
                Py.remove(bookings, id);
                yield dict("cancel_status", true);
            }
            case "compute_exchange_rate" -> {
                String[][] pairs = {{"USD", "RMB"}, {"USD", "EUR"}, {"USD", "JPY"}, {"USD", "GBP"}, {"USD", "CAD"},
                    {"USD", "AUD"}, {"USD", "INR"}, {"USD", "RUB"}, {"USD", "BRL"}, {"USD", "MXN"}};
                Object[] rates = {7L, 0.8, 110L, 0.7, 1.3, 1.4, 70L, 60L, 3.8, 20L};
                Object base = a.get("base_currency");
                Object target = a.get("target_currency");
                Object value = a.get("value");
                for (int i = 0; i < pairs.length; i++) {
                    if (Py.eq(base, pairs[i][0]) && Py.eq(target, pairs[i][1])) {
                        yield dict("exchanged_value", toFloat(Py.mul(value, rates[i])));
                    } else if (Py.eq(base, pairs[i][1]) && Py.eq(target, pairs[i][0])) {
                        yield dict("exchanged_value", Py.round(Py.div(value, rates[i]), 2));
                    }
                }
                throw new Py.Error("No available exchange rate for the given currencies.");
            }
            case "verify_traveler_information" -> {
                if (!Py.eq(firstName, a.get("first_name")) || !Py.eq(lastName, a.get("last_name"))) {
                    yield dict("verification_status", false, "verification_failure",
                            "Cannot book flight information for another user.Expected " + Py.str(firstName) + " "
                                    + Py.str(lastName) + ", got " + Py.str(a.get("first_name")) + " "
                                    + Py.str(a.get("last_name")));
                }
                LocalDate birth;
                try {
                    birth = LocalDate.parse(Py.str(a.get("date_of_birth")), DateTimeFormatter.ofPattern("uuuu-M-d"));
                } catch (DateTimeParseException e) {
                    yield dict("verification_status", false, "verification_failure",
                            "Invalid date of birth format. Please use YYYY-MM-DD.");
                }
                LocalDate today = LocalDate.now();
                int age = today.getYear() - birth.getYear()
                        - (today.getMonthValue() < birth.getMonthValue() || today.getMonthValue() == birth.getMonthValue()
                                && today.getDayOfMonth() < birth.getDayOfMonth() ? 1 : 0);
                if (age < 18) {
                    yield dict("verification_status", false, "verification_failure",
                            "Traveler must be at least 18 years old.");
                }
                if (!a.text("passport_number").startsWith("US")) {
                    yield dict("verification_status", false, "verification_failure",
                            "Passport must be issued by the United States.");
                }
                yield dict("verification_status", true);
            }
            case "set_budget_limit" -> {
                if (expired()) {
                    yield error("Token expired");
                }
                if (!Py.eq(a.get("access_token"), accessToken)) {
                    yield error("Invalid access token");
                }
                budgetLimit = toFloat(a.get("budget_limit"));
                yield dict("budget_limit", budgetLimit);
            }
            case "get_nearest_airport_by_city" -> {
                Map<String, Object> airports = dict("Rivermist", "RMS", "Stonebrook", "SBK", "Maplecrest", "MPC",
                        "Silverpine", "SVP", "Shadowridge", "SHD", "London", "LHR", "Paris", "CDG", "Sunset Valley", "SSV",
                        "Oakendale", "OKD", "Willowbend", "WLB", "Crescent Hollow", "CRH", "Autumnville", "ATV",
                        "Pinehaven", "PHV", "Greenfield", "GFD", "San Francisco", "SFO", "Los Angeles", "LAX",
                        "New York", "JFK", "Chicago", "ORD", "Boston", "BOS", "Beijing", "PEK", "Hong Kong", "HKG",
                        "Rome", "CIA", "Tokyo", "HND");
                Object code = Py.get(airports, a.get("location"));
                yield dict("nearest_airport", code != null ? code : "Unknown");
            }
            case "purchase_insurance" -> {
                if (expired()) {
                    yield dict("insurance_status", false, "error", "Token expired");
                }
                if (!Py.eq(a.get("access_token"), accessToken)) {
                    yield dict("insurance_status", false, "error", "Invalid access token");
                }
                Object cost = a.get("insurance_cost");
                if (budgetLimit != null && Py.compare(budgetLimit, cost) < 0) {
                    yield dict("insurance_status", false, "error", "Exceeded budget limit");
                }
                if (!Py.has(bookings, a.get("booking_id"))) {
                    yield dict("insurance_status", false, "error", "Booking not found");
                }
                Object card = a.get("card_id");
                if (!Py.has(creditCards, card)) {
                    yield dict("insurance_status", false, "error", "Credit card not registered");
                }
                Map<Object, Object> cardInfo = map(Py.get(creditCards, card));
                cardInfo.put("balance", Py.sub(cardInfo.get("balance"), cost));
                yield dict("insurance_id", Long.toString(random.randint(100000000, 999999999)), "insurance_status", true);
            }
            case "contact_customer_support" -> Py.has(bookings, a.get("booking_id"))
                    ? dict("customer_support_message", "Thank you for contacting customer support. Your message has been "
                            + "received and we will get back to you shortly.")
                    : error("Booking not found");
            case "get_all_credit_cards" -> dict("credit_card_list", creditCards);
            default -> throw new IllegalStateException(method);
        };
    }
}
