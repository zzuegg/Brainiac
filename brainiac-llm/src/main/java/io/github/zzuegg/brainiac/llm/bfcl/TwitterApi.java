package io.github.zzuegg.brainiac.llm.bfcl;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** BFCL's {@code TwitterAPI} (posting_api): tweets, retweets, comments and follows. */
final class TwitterApi extends Api {

    private Object username;
    private Object password;
    private Object authenticated;
    private Map<Object, Object> tweets;
    private Map<Object, Object> comments;
    private Map<Object, Object> retweets;
    private List<Object> followingList;
    private Object tweetCounter;

    TwitterApi() {
        super("authenticate_twitter(username, password)", "posting_get_login_status()",
                "post_tweet(content, tags=[], mentions=[])", "retweet(tweet_id)", "comment(tweet_id, comment_content)",
                "mention(tweet_id, mentioned_usernames)", "follow_user(username_to_follow)", "list_all_following()",
                "unfollow_user(username_to_unfollow)", "get_tweet(tweet_id)", "get_user_tweets(username)",
                "search_tweets(keyword)", "get_tweet_comments(tweet_id)", "get_user_stats(username)");
    }

    @Override
    String name() {
        return "TwitterAPI";
    }

    @Override
    @SuppressWarnings("unchecked")
    void load(Map<String, Object> scenario, boolean longContext) {
        username = scenario(scenario, "username", "john");
        password = scenario(scenario, "password", "john123");
        authenticated = scenario(scenario, "authenticated", false);
        tweets = new LinkedHashMap<>();
        ((Map<Object, Object>) scenario(scenario, "tweets", new LinkedHashMap<>()))
                .forEach((k, v) -> tweets.put(Long.parseLong(String.valueOf(k)), v));
        comments = (Map<Object, Object>) scenario(scenario, "comments", new LinkedHashMap<>());
        retweets = (Map<Object, Object>) scenario(scenario, "retweets", new LinkedHashMap<>());
        followingList = (List<Object>) scenario(scenario, "following_list", List.of("alice", "bob"));
        tweetCounter = scenario(scenario, "tweet_counter", 0L);
    }

    @Override
    Map<String, Object> state() {
        Map<String, Object> s = new LinkedHashMap<>();
        s.put("username", username);
        s.put("password", password);
        s.put("authenticated", authenticated);
        s.put("tweets", tweets);
        s.put("comments", comments);
        s.put("retweets", retweets);
        s.put("following_list", followingList);
        s.put("tweet_counter", tweetCounter);
        return s;
    }

    private static Map<String, Object> error(String message) {
        return dict("error", message);
    }

    private Map<String, Object> notAuthenticated(String what) {
        return error("User not authenticated. Please authenticate before " + what + ".");
    }

    @SuppressWarnings("unchecked")
    private static Object field(Object tweet, String key) {
        return ((Map<Object, Object>) tweet).get(key);
    }

    @Override
    @SuppressWarnings("unchecked")
    Object run(String method, Args a) {
        return switch (method) {
            case "authenticate_twitter" -> {
                if (Py.eq(a.get("username"), username) && Py.eq(a.get("password"), password)) {
                    authenticated = true;
                    yield dict("authentication_status", true);
                }
                yield dict("authentication_status", false);
            }
            case "posting_get_login_status" -> dict("login_status", Py.truthy(authenticated));
            case "post_tweet" -> {
                if (!Py.truthy(authenticated)) {
                    yield notAuthenticated("posting");
                }
                Map<Object, Object> tweet = dict("id", tweetCounter, "username", username, "content", a.get("content"),
                        "tags", a.get("tags"), "mentions", a.get("mentions"));
                tweets.put(tweetCounter, tweet);
                tweetCounter = Py.add(tweetCounter, 1L);
                yield tweet;
            }
            case "retweet" -> {
                if (!Py.truthy(authenticated)) {
                    yield notAuthenticated("retweeting");
                }
                Object id = a.get("tweet_id");
                if (!Py.has(tweets, id)) {
                    yield error("Tweet with ID " + Py.str(id) + " not found.");
                }
                if (!Py.has(retweets, username)) {
                    retweets.put(username, new ArrayList<>());
                }
                List<Object> mine = (List<Object>) Py.get(retweets, username);
                if (Py.contains(mine, id)) {
                    yield dict("retweet_status", "Already retweeted");
                }
                mine.add(id);
                yield dict("retweet_status", "Successfully retweeted");
            }
            case "comment" -> {
                if (!Py.truthy(authenticated)) {
                    yield notAuthenticated("commenting");
                }
                Object id = a.get("tweet_id");
                if (!Py.has(tweets, id)) {
                    yield error("Tweet with ID " + Py.str(id) + " not found.");
                }
                if (!Py.has(comments, id)) {
                    comments.put(id, new ArrayList<>());
                }
                ((List<Object>) Py.get(comments, id)).add(dict("username", username, "content",
                        a.get("comment_content")));
                yield dict("comment_status", "Comment added successfully");
            }
            case "mention" -> {
                Object id = a.get("tweet_id");
                if (!Py.has(tweets, id)) {
                    yield error("Tweet with ID " + Py.str(id) + " not found.");
                }
                List<Object> mentions = (List<Object>) field(Py.get(tweets, id), "mentions");
                mentions.addAll(a.list("mentioned_usernames"));
                yield dict("mention_status", "Users mentioned successfully");
            }
            case "follow_user" -> {
                if (!Py.truthy(authenticated)) {
                    yield notAuthenticated("following");
                }
                Object user = a.get("username_to_follow");
                if (Py.contains(followingList, user)) {
                    yield dict("follow_status", false);
                }
                followingList.add(user);
                yield dict("follow_status", true);
            }
            case "list_all_following" -> Py.truthy(authenticated) ? dict("following_list", followingList)
                    : notAuthenticated("listing following");
            case "unfollow_user" -> {
                if (!Py.truthy(authenticated)) {
                    yield notAuthenticated("unfollowing");
                }
                Object user = a.get("username_to_unfollow");
                if (!Py.contains(followingList, user)) {
                    yield dict("unfollow_status", false);
                }
                Py.removeFirst(followingList, user);
                yield dict("unfollow_status", true);
            }
            case "get_tweet" -> {
                Object id = a.get("tweet_id");
                yield Py.has(tweets, id) ? Py.get(tweets, id) : error("Tweet with ID " + Py.str(id) + " not found.");
            }
            case "get_user_tweets" -> {
                List<Object> out = new ArrayList<>();
                for (Object t : tweets.values()) {
                    if (Py.eq(field(t, "username"), a.get("username"))) {
                        out.add(t);
                    }
                }
                yield out;
            }
            case "search_tweets" -> {
                String keyword = a.text("keyword").toLowerCase(Locale.ROOT);
                List<Object> out = new ArrayList<>();
                for (Object t : tweets.values()) {
                    boolean hit = String.valueOf(field(t, "content")).toLowerCase(Locale.ROOT).contains(keyword);
                    for (Object tag : (List<Object>) field(t, "tags")) {
                        hit |= String.valueOf(tag).toLowerCase(Locale.ROOT).equals(keyword);
                    }
                    if (hit) {
                        out.add(t);
                    }
                }
                yield out;
            }
            case "get_tweet_comments" -> {
                Object id = a.get("tweet_id");
                if (!Py.has(tweets, id)) {
                    yield error("Tweet with ID " + Py.str(id) + " not found.");
                }
                Object c = Py.get(comments, id);
                yield c != null ? c : new ArrayList<>();
            }
            case "get_user_stats" -> {
                Object user = a.get("username");
                long count = 0;
                for (Object t : tweets.values()) {
                    if (Py.eq(field(t, "username"), user)) {
                        count++;
                    }
                }
                long following = Py.eq(user, username) ? followingList.size() : 0;
                Object mine = Py.get(retweets, user);
                long retweetCount = mine instanceof List<?> l ? l.size() : 0;
                yield dict("tweet_count", count, "following_count", following, "retweet_count", retweetCount);
            }
            default -> throw new IllegalStateException(method);
        };
    }
}
