package io.github.zzuegg.brainiac.llm.bfcl;

import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** BFCL's {@code TradingBot}: an account, orders, a watch list and stock quotes. */
final class TradingApi extends Api {

    private static final LocalDateTime NOW = LocalDateTime.of(2024, 9, 1, 10, 30);
    private static final DateTimeFormatter STAMP = DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss");

    private Map<Object, Object> orders;
    private Map<Object, Object> accountInfo;
    private Object authenticated;
    private Object marketStatus;
    private Object orderCounter;
    private Map<Object, Object> stocks;
    private List<Object> watchList;
    private List<Object> transactionHistory;
    private boolean longContext;
    private Py.Random random;

    TradingApi() {
        super("get_current_time()", "get_symbol_by_name(name)",
                "get_stock_info(symbol)", "get_order_details(order_id)", "cancel_order(order_id)",
                "place_order(order_type, symbol, price, amount)",
                "withdraw_funds(amount)", "get_account_info()", "trading_login(username, password)",
                "trading_get_login_status()", "trading_logout()", "fund_account(amount)",
                "remove_stock_from_watchlist(symbol)", "get_watchlist()", "get_order_history()",
                "get_transaction_history(start_date=None, end_date=None)",
                "get_available_stocks(sector)", "filter_stocks_by_price(stocks, min_price, max_price)",
                "add_to_watchlist(stock)", "notify_price_change(stocks, threshold)");
    }

    @Override
    String name() {
        return "TradingBot";
    }

    private static Map<Object, Object> stock(double price, double change, double volume, double ma5, double ma20) {
        return dict("price", price, "percent_change", change, "volume", volume, "MA(5)", ma5, "MA(20)", ma20);
    }

    @Override
    @SuppressWarnings("unchecked")
    void load(Map<String, Object> scenario, boolean longContext) {
        Map<Object, Object> defaultOrders = dict(
                12345L, dict("id", 12345L, "order_type", "Buy", "symbol", "AAPL", "price", 210.65, "amount", 10L,
                        "status", "Completed"),
                12446L, dict("id", 12446L, "order_type", "Sell", "symbol", "GOOG", "price", 2840.56, "amount", 5L,
                        "status", "Pending"));
        Map<Object, Object> o = (Map<Object, Object>) scenario(scenario, "orders", defaultOrders);
        orders = new LinkedHashMap<>();
        o.forEach((k, v) -> orders.put(k instanceof String s && !s.isEmpty() && s.chars().allMatch(Character::isDigit)
                ? (Object) Long.parseLong(s) : k, v));
        accountInfo = (Map<Object, Object>) scenario(scenario, "account_info",
                dict("account_id", 12345L, "balance", 10000.0, "binding_card", 1974202140965533L));
        authenticated = scenario(scenario, "authenticated", false);
        marketStatus = scenario(scenario, "market_status", "Closed");
        orderCounter = scenario(scenario, "order_counter", 12446L);
        stocks = (Map<Object, Object>) scenario(scenario, "stocks", dict(
                "AAPL", stock(227.16, 0.17, 2.552, 227.11, 227.09), "GOOG", stock(2840.34, 0.24, 1.123, 2835.67, 2842.15),
                "TSLA", stock(667.92, -0.12, 1.654, 671.15, 668.2), "MSFT", stock(310.23, 0.09, 3.234, 309.88, 310.11),
                "NVDA", stock(220.34, 0.34, 1.234, 220.45, 220.67), "ALPH", stock(1320.45, -0.08, 1.567, 1321.12, 1325.78),
                "OMEG", stock(457.23, 0.12, 2.345, 456.78, 458.12), "QUAS", stock(725.89, -0.03, 1.789, 726.45, 728.0),
                "NEPT", stock(88.34, 0.19, 0.654, 88.21, 88.67), "SYNX", stock(345.67, 0.11, 2.112, 345.34, 346.12),
                "ZETA", stock(22.09, -0.05, 0.789, 22.12, 22.34)));
        watchList = (List<Object>) scenario(scenario, "watch_list", List.of("NVDA"));
        watchList = new ArrayList<>(watchList);
        transactionHistory = (List<Object>) scenario(scenario, "transaction_history", new ArrayList<>());
        this.longContext = longContext;
        random = new Py.Random(Py.l(scenario.getOrDefault("random_seed", 1053520L)));
    }

    @Override
    Map<String, Object> state() {
        Map<String, Object> s = new LinkedHashMap<>();
        s.put("orders", orders);
        s.put("account_info", accountInfo);
        s.put("authenticated", authenticated);
        s.put("market_status", marketStatus);
        s.put("order_counter", orderCounter);
        s.put("stocks", stocks);
        s.put("watch_list", watchList);
        s.put("transaction_history", transactionHistory);
        s.put("long_context", longContext);
        return s;
    }

    private String timestamp() {
        return NOW.plusSeconds(random.randint(0, 86400)).format(STAMP);
    }

    private static Map<String, Object> error(String message) {
        return dict("error", message);
    }

    @SuppressWarnings("unchecked")
    private static Map<Object, Object> map(Object o) {
        return (Map<Object, Object>) o;
    }

    @Override
    Object run(String method, Args a) {
        return switch (method) {
            case "get_current_time" -> dict("current_time", "10:30 AM");
            case "get_symbol_by_name" -> {
                Map<String, Object> symbols = dict("Apple", "AAPL", "Google", "GOOG", "Tesla", "TSLA", "Microsoft", "MSFT",
                        "Nvidia", "NVDA", "Zeta Corp", "ZETA", "Alpha Tech", "ALPH", "Omega Industries", "OMEG",
                        "Quasar Ltd.", "QUAS", "Neptune Systems", "NEPT", "Synex Solutions", "SYNX", "Amazon", "AMZN",
                        "Gorilla", "GORI");
                Object s = Py.get(symbols, a.get("name"));
                yield dict("symbol", s != null ? s : "Stock not found");
            }
            case "get_stock_info" -> {
                Object symbol = a.get("symbol");
                if (!Py.has(stocks, symbol)) {
                    yield error("Stock with symbol '" + Py.str(symbol) + "' not found.");
                }
                if (longContext) {
                    Map<Object, Object> s = new LinkedHashMap<>(map(Py.get(stocks, symbol)));
                    s.put("MA(5)", LongContext.get("MA_5_EXTENSION"));
                    s.put("MA(20)", LongContext.get("MA_20_EXTENSION"));
                    yield s;
                }
                yield Py.get(stocks, symbol);
            }
            case "get_order_details" -> {
                Object id = a.get("order_id");
                if (!Py.has(orders, id)) {
                    List<Object> ids = new ArrayList<>(orders.keySet());
                    yield error("Order with ID " + Py.str(id) + " not found.Here is the list of orders_id: "
                            + Py.repr(ids));
                }
                if (longContext) {
                    Map<Object, Object> order = new LinkedHashMap<>(map(Py.get(orders, id)));
                    Object symbol = order.get("symbol");
                    Map<Object, Object> extension = new LinkedHashMap<>();
                    LongContext.map("ORDER_DETAIL_EXTENSION").forEach((k, v) -> extension.put(k,
                            String.valueOf(v).replace("{symbol}", Py.str(symbol))));
                    order.put("metadata", extension);
                    yield order;
                }
                yield Py.get(orders, id);
            }
            case "cancel_order" -> {
                Object id = a.get("order_id");
                if (!Py.has(orders, id)) {
                    yield error("Order with ID " + Py.str(id) + " not found.");
                }
                Map<Object, Object> order = map(Py.get(orders, id));
                if (Py.eq(order.get("status"), "Completed")) {
                    yield error("Can't cancel order " + Py.str(id) + ". Order is already completed.");
                }
                order.put("status", "Cancelled");
                yield dict("order_id", id, "status", "Cancelled");
            }
            case "place_order" -> {
                if (!Py.truthy(authenticated)) {
                    yield error("User not authenticated. Please log in to place an order.");
                }
                Object symbol = a.get("symbol");
                if (!Py.has(stocks, symbol)) {
                    yield error("Invalid stock symbol: " + Py.str(symbol));
                }
                Object price = a.get("price");
                Object amount = a.get("amount");
                if (Py.compare(price, 0L) <= 0 || Py.compare(amount, 0L) <= 0) {
                    yield error("Price and amount must be positive values.");
                }
                Object type = a.get("order_type");
                if (a.text("order_type").toLowerCase(Locale.ROOT).equals("buy")) {
                    double cost = Py.d(price) * (double) (long) Py.d(amount);
                    Object balance = accountInfo.containsKey("balance") ? accountInfo.get("balance") : 0L;
                    if (cost > Py.d(balance)) {
                        yield error("Insufficient funds: required $" + Py.fixed(cost, 2) + " but only $"
                                + Py.fixed(Py.d(balance), 2) + " available.");
                    }
                }
                double p = Py.d(price);
                Object id = orderCounter;
                orders.put(id, dict("id", id, "order_type", type, "symbol", symbol, "price", p, "amount", amount,
                        "status", "Open"));
                orderCounter = Py.add(orderCounter, 1L);
                yield dict("order_id", id, "order_type", type, "status", "Pending", "price", p, "amount", amount);
            }
            case "withdraw_funds" -> {
                if (!Py.truthy(authenticated)) {
                    yield error("User not authenticated. Please log in to make a transaction.");
                }
                if (!Py.eq(marketStatus, "Open")) {
                    yield error("Market is closed. Transactions are not allowed.");
                }
                Object amount = a.get("amount");
                if (Py.compare(amount, 0L) <= 0) {
                    yield error("Transaction amount must be positive.");
                }
                if (Py.compare(amount, accountInfo.get("balance")) > 0) {
                    yield error("Insufficient funds for withdrawal.");
                }
                accountInfo.put("balance", Py.sub(accountInfo.get("balance"), amount));
                transactionHistory.add(dict("type", "withdrawal", "amount", amount, "timestamp", timestamp()));
                yield dict("status", "Withdrawal successful", "new_balance", accountInfo.get("balance"));
            }
            case "get_account_info" -> Py.truthy(authenticated) ? accountInfo
                    : error("User not authenticated. Please log in to view account information.");
            case "trading_login" -> {
                if (Py.truthy(authenticated)) {
                    yield dict("status", "Already logged in");
                }
                authenticated = true;
                yield dict("status", "Logged in successfully");
            }
            case "trading_get_login_status" -> dict("status", Py.truthy(authenticated));
            case "trading_logout" -> {
                if (!Py.truthy(authenticated)) {
                    yield dict("status", "No user is currently logged in");
                }
                authenticated = false;
                yield dict("status", "Logged out successfully");
            }
            case "fund_account" -> {
                if (!Py.truthy(authenticated)) {
                    yield error("User not authenticated. Please log in to fund the account.");
                }
                Object amount = a.get("amount");
                if (Py.compare(amount, 0L) <= 0) {
                    yield error("Funding amount must be positive.");
                }
                accountInfo.put("balance", Py.add(accountInfo.get("balance"), amount));
                transactionHistory.add(dict("type", "deposit", "amount", amount, "timestamp", timestamp()));
                yield dict("status", "Account funded successfully", "new_balance", accountInfo.get("balance"));
            }
            case "remove_stock_from_watchlist" -> {
                if (!Py.truthy(authenticated)) {
                    yield error("User not authenticated. Please log in to modify the watchlist.");
                }
                Object symbol = a.get("symbol");
                if (!Py.contains(watchList, symbol)) {
                    yield error("Stock " + Py.str(symbol) + " not found in watchlist.");
                }
                Py.removeFirst(watchList, symbol);
                yield dict("status", "Stock " + Py.str(symbol) + " removed from watchlist successfully.");
            }
            case "get_watchlist" -> {
                if (!Py.truthy(authenticated)) {
                    yield new ArrayList<>(List.of("Error: User not authenticated. Please log in to view the watchlist."));
                }
                if (longContext) {
                    List<Object> list = new ArrayList<>(watchList);
                    list.addAll(LongContext.list("WATCH_LIST_EXTENSION"));
                    yield list;
                }
                yield dict("watchlist", watchList);
            }
            case "get_order_history" -> {
                if (!Py.truthy(authenticated)) {
                    yield new ArrayList<>(List.of(error("User not authenticated. Please log in to view order history.")));
                }
                yield dict("history", new ArrayList<>(orders.keySet()));
            }
            case "get_transaction_history" -> {
                if (!Py.truthy(authenticated)) {
                    yield new ArrayList<>(List.of(error("User not authenticated. Please log in to view transaction history.")));
                }
                LocalDateTime start = Py.truthy(a.get("start_date")) ? date(a.get("start_date")) : LocalDateTime.MIN;
                LocalDateTime end = Py.truthy(a.get("end_date")) ? date(a.get("end_date")) : LocalDateTime.MAX;
                List<Object> filtered = new ArrayList<>();
                for (Object t : transactionHistory) {
                    LocalDateTime at = LocalDateTime.parse(String.valueOf(map(t).get("timestamp")), STAMP);
                    if (!at.isBefore(start) && !at.isAfter(end)) {
                        filtered.add(t);
                    }
                }
                if (longContext) {
                    filtered.addAll(LongContext.list("TRANSACTION_HISTORY_EXTENSION"));
                }
                yield dict("transaction_history", filtered);
            }
            case "get_available_stocks" -> {
                Map<String, List<Object>> sectors = new LinkedHashMap<>();
                sectors.put("Technology", new ArrayList<>(List.of("AAPL", "GOOG", "MSFT", "NVDA")));
                sectors.put("Automobile", new ArrayList<>(List.of("TSLA", "F", "GM")));
                if (longContext) {
                    sectors.get("Technology").addAll(LongContext.list("TECHNOLOGY_EXTENSION"));
                    sectors.get("Automobile").addAll(LongContext.list("AUTOMOBILE_EXTENSION"));
                }
                List<Object> list = sectors.get(a.get("sector") instanceof String s ? s : "");
                yield dict("stock_list", list != null ? list : new ArrayList<>());
            }
            case "filter_stocks_by_price" -> {
                List<Object> filtered = new ArrayList<>();
                for (Object symbol : a.list("stocks")) {
                    Object s = Py.get(stocks, symbol);
                    Object price = s instanceof Map<?, ?> m && m.containsKey("price") ? m.get("price") : 0L;
                    if (Py.compare(price, a.get("min_price")) >= 0 && Py.compare(price, a.get("max_price")) <= 0) {
                        filtered.add(symbol);
                    }
                }
                yield dict("filtered_stocks", filtered);
            }
            case "add_to_watchlist" -> {
                Object s = a.get("stock");
                if (!Py.contains(watchList, s) && Py.has(stocks, s)) {
                    watchList.add(s);
                }
                yield dict("watchlist", watchList);
            }
            case "notify_price_change" -> {
                List<String> changed = new ArrayList<>();
                for (Object symbol : a.list("stocks")) {
                    if (Py.has(stocks, symbol) && Py.compare(Py.abs(map(Py.get(stocks, symbol)).get("percent_change")),
                            a.get("threshold")) >= 0) {
                        changed.add(Py.str(symbol));
                    }
                }
                yield dict("notification", changed.isEmpty() ? "No significant price changes in the selected stocks."
                        : "Stocks " + String.join(", ", changed) + " have significant price changes.");
            }
            default -> throw new IllegalStateException(method);
        };
    }

    private static LocalDateTime date(Object text) {
        try {
            return LocalDate.parse(Py.str(text), DateTimeFormatter.ofPattern("yyyy-MM-dd")).atStartOfDay();
        } catch (DateTimeParseException e) {
            throw new Py.Error("time data '" + Py.str(text) + "' does not match format '%Y-%m-%d'");
        }
    }
}
