package io.github.zzuegg.brainiac.llm;

import io.github.zzuegg.brainiac.tensor.Tensor;

import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.Deque;
import java.util.HashMap;
import java.util.Map;
import java.util.Objects;

/**
 * Reuses the key/value cache of prompt prefixes across requests, as SGLang's RadixAttention
 * and vLLM's automatic prefix caching do: requests that share a system prompt, few-shot
 * examples or an earlier chat turn read only the part that is new. Cached states hang on the
 * nodes of a radix tree over token ids; a lookup walks the tree as far as the prompt matches,
 * copies a state from below that point and {@linkplain LanguageModel.State#truncate cuts} it
 * back to the match. At most {@code capacity} states are kept, and at most {@code maxBytes}
 * of them as their states {@linkplain LanguageModel.State#bytes count} it, the least recently
 * used going first.
 *
 * <p>It works with any {@link LanguageModel} whose states can be
 * {@linkplain LanguageModel.State#fork copied} and {@linkplain LanguageModel.State#truncate
 * truncated}, as {@link Llama}'s can (not windowed caches). Each kept state holds its own
 * key/value cache, so {@code capacity} bounds the memory used. Thread-safe.
 *
 * <p>Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs"
 * (2024), <a href="https://arxiv.org/abs/2312.07104">arXiv:2312.07104</a>.
 */
public final class PrefixCache {

    /**
     * The result of {@link #prefill}.
     *
     * @param state the state after the whole prompt, owned by the caller
     * @param logits the next-token logits {@code [1, vocab]}
     * @param reused the prompt tokens taken from the cache
     */
    public record Prefill(LanguageModel.State state, Tensor logits, int reused) {
    }

    private static final class Node {
        int[] edge;
        Node parent;
        final Map<Integer, Node> children = new HashMap<>();
        LanguageModel.State state;
        long used;

        Node(int[] edge, Node parent) {
            this.edge = edge;
            this.parent = parent;
        }
    }

    private final LanguageModel model;
    private final int capacity;
    private final long maxBytes;
    private long bytes;
    private final Node root = new Node(new int[0], null);
    private int entries;
    private long clock;
    private long reusedTokens;
    private long computedTokens;

    /**
     * @param model the model
     * @param capacity the most states kept
     */
    public PrefixCache(LanguageModel model, int capacity) {
        this(model, capacity, Long.MAX_VALUE);
    }

    /**
     * @param model the model
     * @param capacity the most states kept
     * @param maxBytes the most bytes of states kept: on a GPU, what the cache may take of the
     *     device's memory beside the model and the states in use
     */
    public PrefixCache(LanguageModel model, int capacity, long maxBytes) {
        if (capacity < 1) {
            throw new IllegalArgumentException("capacity must be positive, got " + capacity);
        }
        if (maxBytes < 1) {
            throw new IllegalArgumentException("maxBytes must be positive, got " + maxBytes);
        }
        this.model = Objects.requireNonNull(model, "model");
        this.capacity = capacity;
        this.maxBytes = maxBytes;
    }

    /** @return the bytes of the states held */
    public synchronized long bytes() {
        return bytes;
    }

    /** @return the states held */
    public synchronized int size() {
        return entries;
    }

    /** @return the prompt tokens served from the cache so far */
    public synchronized long reusedTokens() {
        return reusedTokens;
    }

    /** @return the prompt tokens the model had to read so far */
    public synchronized long computedTokens() {
        return computedTokens;
    }

    /** Whether a copied state failed to go back: from then on a longer state is not tried. */
    private boolean cannotGoBack;

    /**
     * Reads a prompt, reusing the longest cached prefix, and caches the state after it.
     *
     * @param prompt the prompt, at least one token
     * @return the state and next-token logits
     */
    public synchronized Prefill prefill(int[] prompt) {
        if (prompt.length == 0) {
            throw new IllegalArgumentException("empty prompt");
        }
        LanguageModel.State state = null;
        int matched = 0;
        Node[] found = new Node[1];
        int m = match(prompt, found);
        int keep = Math.min(m, prompt.length - 1);   // the last token is read again to get its logits
        Node source = keep > 0 ? stateBelow(found[0]) : null;
        if (source != null && source.state.length() > keep && cannotGoBack) {
            source = within(prompt, keep);   // not copied only to fail going back again
        }
        if (source != null) {
            state = source.state.fork();
            if (state.length() > keep) {
                try {
                    state = state.truncate(keep);
                } catch (UnsupportedOperationException e) {
                    // a recurrent state goes back only a little way (Qwen3.5's delta nets): start
                    // instead from the longest state the prompt holds whole
                    cannotGoBack = true;
                    state.close();
                    state = null;
                    source = within(prompt, keep);
                    if (source != null) {
                        state = source.state.fork();
                    }
                }
            }
            if (source != null) {
                source.used = ++clock;
                matched = state.length();
            }
        }
        if (state == null) {
            state = model.newState(1);
        }
        try {
            int[][] rest = {Arrays.copyOfRange(prompt, matched, prompt.length)};
            Tensor logits = model.next(state, rest, null);
            reusedTokens += matched;
            computedTokens += rest[0].length;
            insert(prompt, state);
            return new Prefill(state, logits, matched);
        } catch (RuntimeException | Error e) {
            state.close();
            throw e;
        }
    }

    /**
     * Caches a copy of a state that has read exactly {@code tokens}.
     *
     * @param tokens what the state has read
     * @param state the state; the caller keeps it
     */
    public synchronized void insert(int[] tokens, LanguageModel.State state) {
        long incoming = state.bytes();
        if (incoming > maxBytes) {
            return;
        }
        Node node = root;
        int i = 0;
        while (i < tokens.length) {
            Node child = node.children.get(tokens[i]);
            if (child == null) {
                child = new Node(Arrays.copyOfRange(tokens, i, tokens.length), node);
                node.children.put(tokens[i], child);
                node = child;
                i = tokens.length;
                break;
            }
            int common = 0;
            while (common < child.edge.length && i + common < tokens.length
                    && child.edge[common] == tokens[i + common]) {
                common++;
            }
            if (common < child.edge.length) {   // split the edge where the token ids part
                Node mid = new Node(Arrays.copyOf(child.edge, common), node);
                child.edge = Arrays.copyOfRange(child.edge, common, child.edge.length);
                child.parent = mid;
                mid.children.put(child.edge[0], child);
                node.children.put(mid.edge[0], mid);
                child = mid;
            }
            node = child;
            i += common;
        }
        if (node.state != null) {
            bytes -= node.state.bytes();
            node.state.close();
            node.state = null;
            entries--;
        }
        // make room BEFORE forking so peak device memory never exceeds the budget by an extra copy
        while (entries >= capacity || entries > 0 && bytes + incoming > maxBytes) {
            evictOldest(node);
        }
        try {
            node.state = state.fork();
        } catch (RuntimeException | Error e) {
            prune(node, null);
            throw e;
        }
        node.used = ++clock;
        entries++;
        bytes += node.state.bytes();
        while (entries > capacity || entries > 0 && bytes > maxBytes) {
            evictOldest(null);
        }
    }

    /** The tokens of the prompt the tree holds; {@code found[0]} the node at or below that point. */
    private int match(int[] prompt, Node[] found) {
        Node node = root;
        int i = 0;
        found[0] = root;
        while (i < prompt.length) {
            Node child = node.children.get(prompt[i]);
            if (child == null) {
                break;
            }
            int common = 0;
            while (common < child.edge.length && i + common < prompt.length
                    && child.edge[common] == prompt[i + common]) {
                common++;
            }
            i += common;
            found[0] = child;   // everything below it shares the matched tokens
            if (common < child.edge.length) {
                break;
            }
            node = child;
        }
        return i;
    }

    /** The deepest node with a state that has read only the first {@code keep} tokens of the prompt or fewer, or null. */
    private Node within(int[] prompt, int keep) {
        Node node = root;
        Node best = null;
        int i = 0;
        while (i < keep) {
            Node child = node.children.get(prompt[i]);
            if (child == null || i + child.edge.length > keep) {
                break;
            }
            for (int k = 0; k < child.edge.length; k++) {
                if (child.edge[k] != prompt[i + k]) {
                    return best;
                }
            }
            i += child.edge.length;
            node = child;
            if (node.state != null) {
                best = node;
            }
        }
        return best;
    }

    /** The most recently used state at or below a node, or null. */
    private static Node stateBelow(Node from) {
        Node best = null;
        Deque<Node> todo = new ArrayDeque<>();
        todo.push(from);
        while (!todo.isEmpty()) {
            Node n = todo.pop();
            if (n.state != null && (best == null || n.used > best.used)) {
                best = n;
            }
            n.children.values().forEach(todo::push);
        }
        return best;
    }

    private void evictOldest(Node keep) {
        Node oldest = null;
        Deque<Node> todo = new ArrayDeque<>();
        todo.push(root);
        while (!todo.isEmpty()) {
            Node n = todo.pop();
            if (n.state != null && (oldest == null || n.used < oldest.used)) {
                oldest = n;
            }
            n.children.values().forEach(todo::push);
        }
        if (oldest != null) {
            bytes -= oldest.state.bytes();
            oldest.state.close();
            oldest.state = null;
            entries--;
            prune(oldest, keep);
        }
    }

    /** Removes empty leaf nodes up toward the root so dead branches never shadow live prefixes. */
    private void prune(Node cur, Node keep) {
        while (cur != root && cur != keep && cur.state == null && cur.children.isEmpty()) {
            Node parent = cur.parent;
            if (parent == null) {
                break;
            }
            parent.children.remove(cur.edge[0]);
            cur.parent = null;
            cur = parent;
        }
    }

    /** Frees every kept state. */
    public synchronized void clear() {
        Deque<Node> todo = new ArrayDeque<>();
        todo.push(root);
        while (!todo.isEmpty()) {
            Node n = todo.pop();
            if (n.state != null) {
                n.state.close();
                n.state = null;
            }
            n.children.values().forEach(todo::push);
        }
        root.children.clear();
        entries = 0;
        bytes = 0;
    }

    @Override
    public synchronized String toString() {
        return "PrefixCache[" + entries + "/" + capacity + " states, " + (bytes >> 20) + " MB, " + reusedTokens + " reused, " + computedTokens
                + " computed]";
    }
}
