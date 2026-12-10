package io.github.zzuegg.brainiac.llm;

import io.github.zzuegg.brainiac.nn.HotCache;
import io.github.zzuegg.brainiac.tensor.Device;
import io.github.zzuegg.brainiac.tensor.Shape;
import io.github.zzuegg.brainiac.tensor.Tensor;
import io.github.zzuegg.brainiac.tensor.spi.ActivationOp;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * {@link Qwen4}'s blocks on a GPU: everything between two products is recorded for the device
 * instead of being computed on the host. A block whose routed experts fit the GPU runs without
 * waiting for it; the others wait once, to hand their expert input to the experts on the CPU.
 * A long pass goes through the blocks in two pieces, one half a block behind the other, so that
 * the CPU runs one piece's experts while the GPU works on the other. The n-gram embeddings are
 * computed on the host.
 */
final class Qwen4OnDevice {

    private static final int FIRST_REFRESH = 8;
    private static final int REFRESH_EVERY = 64;

    /**
     * Passes of up to this many tokens run a block's cached experts in one product over their
     * {@link Qwen4.CopyStacks}; longer ones one expert after another, where the tokens of an
     * expert share its weights' decoding.
     */
    private static final int TOGETHER = 8;

    /** Runs a piece's CPU experts while the device works on the other piece. */
    private static final ExecutorService EXPERTS = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "brainiac-qwen4-experts");
        t.setDaemon(true);
        return t;
    });

    /** A delta net's states on the device: the convolution's last inputs and the delta rule's state. */
    static final class Recurrent {
        Tensor conv;
        /** The state at the front; the buffer may hold the last pass's reads after it. */
        Tensor ssm;

        /** The last pass's way back, or null. */
        private Past past;

        private Recurrent(Tensor conv, Tensor ssm) {
            this.conv = conv;
            this.ssm = ssm;
        }

        Recurrent(Qwen4.Config c, Device device) {
            this(Tensor.zeros(Shape.of((c.convKernel() - 1) * c.convDim()), device),
                    Tensor.zeros(Shape.of(states(c)), device));
        }

        Recurrent copy(Qwen4.Config c) {
            Tensor kept = conv.slice(0, 0, (c.convKernel() - 1) * c.convDim());
            Tensor state = ssm.slice(0, 0, states(c));
            Recurrent r = new Recurrent(kept.copy(), state.copy());
            Tensor.evaluate(List.of(r.conv, r.ssm));
            return r;
        }

        private static int states(Qwen4.Config c) {
            return c.valueHeads() * c.valueDim() * c.keyDim();
        }

        /** Adds what the next pass, or going back, reads. */
        void tensors(List<Tensor> into) {
            into.add(conv);
            into.add(ssm);
            if (past != null) {
                into.add(past.window);
                into.add(past.ssm);
                into.add(past.beta);
                into.add(past.alpha);
            }
        }

        /** Gives the way back up: what it holds goes with the pass's other dead tensors. */
        private void forget(List<Tensor> dead) {
            if (past == null) {
                return;
            }
            dead.add(past.window);
            dead.add(past.ssm);
            dead.add(past.beta);
            if (past.alpha != past.beta) {
                dead.add(past.alpha);
            }
            past = null;
        }
    }

    /**
     * A pass's convolution inputs, the delta state before it and what the delta rule read; the
     * convolution's outputs are the front of the state's own tensor.
     */
    private record Past(Tensor window, Tensor ssm, Tensor beta, int stride, Tensor alpha, int alphaAt, int n) {
    }

    /** One block's vectors on the device. */
    private record Weights(Tensor attnGain, Tensor ffnGain, Tensor qNorm, Tensor kNorm, Tensor conv, Tensor dtBias,
            Tensor a, Tensor norm, Tensor shared) {
    }

    private final Qwen4.Config c;
    private final Device device;
    private final Weights[] weights;
    private final Tensor headGain;
    private final Tensor ones;
    /** The draft block and its vectors, or nulls. */
    private final Qwen4Draft draft;
    private final Weights draftWeights;
    private final Tensor draftNorm;
    private final Tensor draftGain;

    /** The most used experts of the blocks whose experts are not all on the device; null without. */
    private final HotCache<Integer, Qwen4.ExpertCopy> cache;
    /** The cached blocks' picks of the pass, per expert, counted when the device has finished it. */
    private final Map<Integer, Integer> used = new LinkedHashMap<>();
    /** Tokens until the cache ranks the experts again: soon at first. */
    private final Qwen4.CopyStacks stacks;
    private int untilRefresh = FIRST_REFRESH;
    /**
     * The least tokens of a pass that goes through the blocks in two pieces,
     * {@code -Dbrainiac.llm.pipelineFrom}.
     */
    private final int pipelineFrom = Math.max(2, Integer.getInteger("brainiac.llm.pipelineFrom", 128));

    Qwen4OnDevice(Qwen4.Config c, Device device, Qwen4.Block[] blocks, Qwen4.Mixer head,
            HotCache<Integer, Qwen4.ExpertCopy> cache, Qwen4.CopyStacks stacks, Qwen4Draft draft) {
        this.cache = cache;
        this.stacks = stacks;
        this.c = c;
        this.device = device;
        this.weights = new Weights[blocks.length];
        for (int i = 0; i < blocks.length; i++) {
            weights[i] = weights(blocks[i]);
        }
        this.draft = draft;
        this.draftWeights = draft == null ? null : weights(draft.block());
        this.draftNorm = draft == null ? null : vector(draft.hnorm());
        this.draftGain = draft == null ? null : row(draft.head().norm());
        this.headGain = row(head.norm());
        float[] one = new float[c.embd()];
        Arrays.fill(one, 1);
        this.ones = vector(one);
    }

    HotCache<Integer, Qwen4.ExpertCopy> cache() {
        return cache;
    }

    private Weights weights(Qwen4.Block b) {
        Qwen4.Attention att = b.attention();
        Qwen4.DeltaNet delta = b.delta();
        Qwen4.Experts ffn = b.ffn();
        return new Weights(row(b.attnMix().norm()), row(b.ffnMix().norm()),
                att == null ? null : vector(att.qNorm()), att == null ? null : vector(att.kNorm()),
                delta == null ? null : vector(delta.conv()), delta == null ? null : vector(delta.dtBias()),
                delta == null ? null : vector(delta.a()), delta == null ? null : vector(delta.norm()),
                ffn.sharedWeight() == null ? null : Tensor.of(Shape.of(c.embd(), 1), ffn.sharedWeight(), device));
    }

    /** A vector as one row, to scale rows by. */
    private Tensor row(float[] v) {
        return Tensor.of(Shape.of(1, v.length), v, device);
    }

    private Tensor vector(float[] v) {
        return Tensor.of(Shape.of(v.length), v, device);
    }

    /** {@code t}, noted as one to release. */
    private static Tensor dead(List<Tensor> dead, Tensor t) {
        dead.add(t);
        return t;
    }

    /** One piece of a pass on its way through the blocks. */
    private static final class Piece {
        final int[] ids;
        /** The position of its first token. */
        final int position;
        /** What the part of a block being recorded made. */
        final List<Tensor> dead = new ArrayList<>();
        /** The streams {@code [n, streams * embd]}. */
        Tensor x;
        Tensor[] rope;
        // between a block's two parts: the experts' weights per stream, their input beside the
        // router's logits for the CPU, or what the device already computes of their output
        Tensor inject;
        Tensor handOff;
        Tensor out;
        Future<float[]> experts;

        Piece(int[] ids, int position, Tensor x) {
            this.ids = ids;
            this.position = position;
            this.x = x;
        }

        int n() {
            return ids.length;
        }

        /** Adds what the piece still reads. */
        void tensors(List<Tensor> into) {
            for (Tensor t : new Tensor[] {x, inject, handOff, out}) {
                if (t != null) {
                    into.add(t);
                }
            }
        }
    }

    /**
     * Reads {@code embedded}, the streams {@code [n, streams * embd]} of {@code ids}, and returns
     * the logits after the last token, or after each.
     */
    float[] forward(Qwen4 model, Qwen4.Row row, float[] embedded, int[] ids, boolean each) {
        int n = ids.length;
        int wide = c.wide();
        Qwen4.Block[] blocks = model.blocks();
        boolean two = n >= pipelineFrom && !row.keeps(n);
        List<Piece> pieces = new ArrayList<>(2);
        int half = two ? (n + 1) / 2 : n;
        for (int from = 0; from < n; from += half) {
            int to = Math.min(n, from + half);
            float[] part = from == 0 && to == n ? embedded : Arrays.copyOfRange(embedded, from * wide, to * wide);
            pieces.add(new Piece(from == 0 && to == n ? ids : Arrays.copyOfRange(ids, from, to), row.position + from,
                    Tensor.of(Shape.of(to - from, wide), part, device)));
        }
        int[] history = row.recent;
        Piece first = pieces.getFirst();
        Piece second = two ? pieces.get(1) : null;
        for (int i = 0; i < blocks.length; i++) {
            begin(model, row, first, i, pieces);
            handOff(blocks[i].ffn(), first, i, two);
            if (two) {
                // the second piece runs half a block behind the first
                if (i > 0) {
                    end(row, second, pieces);
                }
                begin(model, row, second, i, pieces);
                handOff(blocks[i].ffn(), second, i, true);
            }
            end(row, first, pieces);
        }
        if (two) {
            end(row, second, pieces);
        }
        row.recent = history;   // the caller notes the whole pass

        int v = c.vocab();
        float[] result = new float[(each ? n : 1) * v];
        int at = 0;
        List<Tensor> dead = new ArrayList<>();
        for (Piece p : pieces) {
            if (row.draft != null) {
                row.hidden.add(p.x);   // for the draft block; row.deviceTensors() keeps it
            }
            dead.add(p.x);
            if (p.rope != null) {
                dead.addAll(Arrays.asList(p.rope));
            }
            if (!each && p != pieces.getLast()) {
                continue;
            }
            int rows = each ? p.n() : 1;
            Tensor last = rows == p.n() ? p.x : dead(dead, p.x.slice(0, p.n() - rows, p.n()));
            Tensor[] h = mix(model.head(), last, headGain, rows, dead);
            Tensor logits = dead(dead, h[0].matmul(model.output().w()));
            float[] mine = logits.toArray();
            System.arraycopy(mine, 0, result, at, mine.length);
            at += mine.length;
        }
        Tensor.release(dead, row.deviceTensors());
        // counted and re-ranked only now: a refresh frees copies, which nothing recorded may
        // still read, and sees every block's picks of the same passes
        if (cache != null) {
            used.forEach(cache::use);
            used.clear();
            untilRefresh -= n;
            if (untilRefresh <= 0) {
                cache.refresh();
                untilRefresh = REFRESH_EVERY;
            }
        }
        return result;
    }

    /** Evaluates what is recorded and releases what the piece no longer needs. */
    private void settle(Qwen4.Row row, Piece p, List<Piece> pieces) {
        List<Tensor> kept = new ArrayList<>(row.deviceTensors());
        for (Piece other : pieces) {
            other.tensors(kept);
        }
        Tensor.evaluate(kept);
        Tensor.release(p.dead, kept);
        p.dead.clear();
    }

    /** Records block {@code i} up to its experts' input. */
    private void begin(Qwen4 model, Qwen4.Row row, Piece p, int i, List<Piece> pieces) {
        int n = p.n();
        List<Tensor> dead = p.dead;
        if (i == c.pleLayer()) {
            float[] res = p.x.toArray();
            p.x.release();
            model.addNgrams(res, p.ids, row);
            if (pieces.size() > 1) {
                row.remember(p.ids, c);   // the next piece's n-grams look back into this one
            }
            p.x = Tensor.of(Shape.of(n, c.wide()), res, device);
        }
        Qwen4.Block b = model.blocks()[i];
        Weights w = weights[i];

        Tensor[] mixed = mix(b.attnMix(), p.x, w.attnGain(), n, dead);
        Tensor y;
        if (b.delta() != null) {
            y = delta(b.delta(), mixed[0], n, row.deltaOnDevice(i, c, device), row.keeps(n), w, dead);
        } else {
            if (p.rope == null) {
                p.rope = rope(p.position, n);
            }
            y = attention(b.attention(), mixed[0], n, row.attentionOnDevice(i), p.rope, w, dead);
        }
        dead.add(p.x);
        p.x = combine(p.x, y, mixed[1], n, dead);

        Tensor[] f = mix(b.ffnMix(), p.x, w.ffnGain(), n, dead);
        p.inject = f[1];
        experts(b.ffn(), p, f[0], w);
        settle(row, p, pieces);
    }

    /** Records the rest of the block whose experts' output the piece waits for. */
    private void end(Qwen4.Row row, Piece p, List<Piece> pieces) {
        List<Tensor> dead = p.dead;
        Tensor out = p.out;
        if (p.experts != null) {
            Tensor rest = dead(dead, Tensor.of(Shape.of(p.n(), c.embd()), join(p.experts), device));
            if (out != null) {
                dead.add(out);
            }
            out = out == null ? rest : dead(dead, rest.add(out));
            p.experts = null;
        } else {
            dead.add(out);
        }
        dead.add(p.x);
        dead.add(p.inject);
        p.x = combine(p.x, out, p.inject, p.n(), dead);
        p.inject = null;
        p.out = null;
        settle(row, p, pieces);
    }

    private static float[] join(Future<float[]> experts) {
        try {
            return experts.get();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException(e);
        } catch (ExecutionException e) {
            throw new IllegalStateException("the CPU experts failed", e.getCause());
        }
    }

    /**
     * The draft block over {@code n} pairs from the draft memory's position: the streams {@code h}
     * and the tokens' normalized embeddings {@code e}, once per stream. See {@link Qwen4Draft}.
     */
    float[] draft(Qwen4 model, Qwen4.Row row, Tensor h, float[] e, int n, boolean best, boolean want) {
        int d = c.embd();
        int s = c.streams();
        Qwen4.Row memory = row.draft;
        Qwen4.Block b = draft.block();
        Weights w = draftWeights;
        List<Tensor> dead = new ArrayList<>();
        Tensor own = dead(dead, Tensor.of(Shape.of(n * s, d), e, device));
        Tensor normed = dead(dead, Qwen35.rmsNorm(h, draftNorm, c.eps()));
        Tensor streams = dead(dead, normed.reshape(n * s, d));
        Tensor joined = dead(dead, Tensor.concat(1, own, streams));
        Tensor each = dead(dead, joined.matmul(draft.eh().w()));
        Tensor x = dead(dead, each.reshape(n, c.wide()));
        Tensor[] rope = rope(memory.position, n);
        dead.addAll(Arrays.asList(rope));

        Tensor[] mixed = mix(b.attnMix(), x, w.attnGain(), n, dead);
        Tensor y = attention(b.attention(), mixed[0], n, memory.attentionOnDevice(0), rope, w, dead);
        x = dead(dead, combine(x, y, mixed[1], n, dead));
        Tensor[] f = mix(b.ffnMix(), x, w.ffnGain(), n, dead);
        Piece piece = new Piece(new int[n], memory.position, null);
        experts(b.ffn(), piece, f[0], w);
        dead.addAll(piece.dead);
        x = dead(dead, combine(x, dead(dead, piece.out), f[1], n, dead));

        float[] result = null;
        Tensor next = null;
        if (want) {
            next = dead(dead, x.slice(0, n - 1, n)).copy();
            Tensor[] head = mix(draft.head(), next, draftGain, 1, dead);
            Tensor logits = dead(dead, head[0].matmul(model.output().w()));
            result = best ? dead(dead, logits.argmax(-1)).toArray() : logits.toArray();
        }
        List<Tensor> kept = new ArrayList<>(memory.deviceTensors());
        kept.add(want ? next : x);
        Tensor.evaluate(kept);
        if (want) {
            if (row.draftHidden != null) {
                row.draftHidden.release();
            }
            row.draftHidden = next;
        } else {
            kept.removeLast();   // only evaluated to run the cache's writes; nothing reads it
        }
        Tensor.release(dead, kept);
        return result;
    }

    /** Keeps the first {@code j} tokens of the last pass of block {@code block}'s delta net. */
    void rewind(int block, Recurrent state, int j) {
        Past past = state.past;
        if (j == past.n) {
            return;
        }
        int cd = c.convDim();
        int kernel = c.convKernel();
        Weights w = weights[block];
        Tensor window = past.window.slice(0, j, j + kernel - 1);
        Tensor flat = window.reshape((kernel - 1) * cd);
        Tensor conv = flat.copy();
        Tensor ssm = j == 0 ? past.ssm : Qwen35Kernels.delta(state.conv, (kernel - 1) * cd, past.ssm, 0, false,
                past.beta, past.alpha, past.stride, past.alphaAt, w.dtBias(), w.a(), j, c.keyHeads(), c.valueHeads(),
                c.keyDim(), c.valueDim(), c.eps());
        Tensor.evaluate(List.of(conv, ssm));
        List<Tensor> dead = new ArrayList<>(List.of(window, flat, state.conv, state.ssm));
        if (j > 0) {
            state.forget(dead);
        } else {
            dead.add(past.window);
            dead.add(past.beta);
            if (past.alpha != past.beta) {
                dead.add(past.alpha);
            }
            state.past = null;
        }
        state.conv = conv;
        state.ssm = ssm;
        Tensor.release(dead, List.of(conv, ssm));
    }

    /** A mixer: the block's input {@code [n, embd]} and each stream's injection {@code [n, streams]}. */
    private Tensor[] mix(Qwen4.Mixer m, Tensor res, Tensor gain, int n, List<Tensor> dead) {
        int d = c.embd();
        int s = c.streams();
        float scale = 1f / s;
        Tensor flat = dead(dead, res.reshape(n * s, d));
        Tensor unit = dead(dead, Qwen35.rmsNorm(flat, ones, c.eps()));
        Tensor wide = dead(dead, unit.reshape(n, c.wide()));
        Tensor xn = dead(dead, wide.mul(gain));
        Tensor lo = dead(dead, xn.matmul(m.down().w()));
        Tensor inject = null;
        int lw = m.down().out();
        if (lw > m.rank()) {
            inject = dead(dead, dead(dead, lo.slice(1, m.rank(), m.rank() + s)).mul(scale));
        } else if (m.inject() != null) {
            inject = dead(dead, dead(dead, xn.matmul(m.inject().w())).mul(scale));
        }
        Tensor low = lw == m.rank() ? lo : dead(dead, lo.slice(1, 0, m.rank()));
        Tensor act = dead(dead, dead(dead, low.mul(scale)).activation(ActivationOp.SILU, 0));
        Tensor gate = dead(dead, dead(dead, act.matmul(m.up().w())).sigmoid());
        Tensor gated = dead(dead, xn.mul(gate));
        Tensor streams = dead(dead, gated.reshape(n, s, d));
        Tensor mixed = dead(dead, dead(dead, streams.sum(1)).mul(scale));
        return new Tensor[] {mixed, inject};
    }

    /** Adds a block's output to every stream, each with weight {@code 2 sigmoid(inject)}. */
    private Tensor combine(Tensor res, Tensor out, Tensor inject, int n, List<Tensor> dead) {
        int s = c.streams();
        Tensor w = dead(dead, dead(dead, inject.sigmoid()).mul(2f));
        Tensor each = dead(dead, w.reshape(n, s, 1));
        Tensor one = dead(dead, out.reshape(n, 1, c.embd()));
        Tensor added = dead(dead, one.mul(each));
        return res.add(dead(dead, added.reshape(n, c.wide())));
    }

    /** The cosines and sines of {@code n} positions' rotations, each {@code [n * half]}. */
    private Tensor[] rope(int position, int n) {
        int half = c.ropeDim() / 2;
        float[] cos = new float[n * half];
        float[] sin = new float[n * half];
        for (int i = 0; i < half; i++) {
            double inv = Math.pow(c.ropeBase(), -2.0 * i / c.ropeDim());
            for (int t = 0; t < n; t++) {
                double theta = (position + t) * inv;
                cos[t * half + i] = (float) Math.cos(theta);
                sin[t * half + i] = (float) Math.sin(theta);
            }
        }
        return new Tensor[] {Tensor.of(Shape.of(n * half), cos, device), Tensor.of(Shape.of(n * half), sin, device)};
    }

    private Tensor attention(Qwen4.Attention att, Tensor h, int n, Qwen35.KvOnDevice cache, Tensor[] rope, Weights w,
            List<Tensor> dead) {
        int hd = c.headDim();
        int heads = c.heads();
        int kvHeads = c.kvHeads();
        int qw = 2 * heads * hd;
        int kw = kvHeads * hd;
        int half = c.ropeDim() / 2;
        Tensor qs = dead(dead, h.matmul(att.q().w()));
        Tensor ks = dead(dead, h.matmul(att.k().w()));
        Tensor vs = dead(dead, h.matmul(att.v().w()));
        Tensor qh = dead(dead, Qwen35Kernels.heads(qs, qw, 0, 2 * hd, w.qNorm(), rope[0], rope[1], n, heads, hd, half,
                c.eps(), false));
        Tensor kh = Qwen35Kernels.heads(ks, kw, 0, hd, w.kNorm(), rope[0], rope[1], n, kvHeads, hd, half, c.eps(),
                false);
        Tensor vh = Qwen35Kernels.heads(vs, kw, 0, hd, w.kNorm(), rope[0], rope[1], n, kvHeads, hd, half, c.eps(),
                true);
        cache.append(kh, vh, false, dead);
        Tensor[] out = Tensor.attention(qh, cache.keys, cache.values, (float) (1 / Math.sqrt(hd)), true,
                cache.length());
        dead.addAll(Arrays.asList(out));
        Tensor gated = dead(dead, Qwen35Kernels.gate(out[0], qs, qw, 0, n, heads, hd));
        return dead(dead, gated.matmul(att.o().w()));
    }

    private Tensor delta(Qwen4.DeltaNet net, Tensor h, int n, Recurrent state, boolean keep, Weights w,
            List<Tensor> dead) {
        int nk = c.keyHeads();
        int dk = c.keyDim();
        int nv = c.valueHeads();
        int dv = c.valueDim();
        int cd = c.convDim();
        int vd = nv * dv;
        int kernel = c.convKernel();
        int states = nv * dv * dk;
        Tensor mixed;
        Tensor gate;
        int mixedStride;
        int gateAt;
        if (net.qkvz() != null) {
            mixed = gate = dead(dead, h.matmul(net.qkvz().w()));
            mixedStride = cd + vd;
            gateAt = cd;
        } else {
            mixed = dead(dead, h.matmul(net.qkv().w()));
            gate = dead(dead, h.matmul(net.z().w()));
            mixedStride = cd;
            gateAt = 0;
        }
        Tensor bs;
        Tensor as;
        int baStride;
        int alphaAt;
        if (net.betaAlpha() != null) {
            bs = as = dead(dead, h.matmul(net.betaAlpha().w()));
            baStride = 2 * nv;
            alphaAt = nv;
        } else {
            bs = dead(dead, h.matmul(net.beta().w()));
            as = dead(dead, h.matmul(net.alpha().w()));
            baStride = nv;
            alphaAt = 0;
        }
        state.forget(dead);
        Tensor window = null;
        if (keep) {
            Tensor before = dead(dead, dead(dead, state.conv.slice(0, 0, (kernel - 1) * cd)).reshape(kernel - 1, cd));
            Tensor raw = mixedStride == cd ? mixed : dead(dead, mixed.slice(1, 0, cd));
            window = Tensor.concat(0, before, dead(dead, raw.reshape(n, cd)));
        }
        Tensor xs = Qwen35Kernels.conv(state.conv, mixed, mixedStride, w.conv(), n, cd, kernel);
        Tensor out = Qwen35Kernels.delta(xs, (kernel - 1) * cd, state.ssm, 0, false, bs, as, baStride, alphaAt,
                w.dtBias(), w.a(), n, nk, nv, dk, dv, c.eps());
        dead.add(state.conv);
        if (keep) {
            state.past = new Past(window, state.ssm, bs, baStride, as, alphaAt, n);
        } else {
            dead.add(state.ssm);
        }
        state.conv = xs;
        state.ssm = out;
        Tensor reads = dead(dead, out.slice(0, states, states + n * vd));
        Tensor perHead = dead(dead, reads.reshape(n * nv, dv));
        Tensor normed = dead(dead, Qwen35.rmsNorm(perHead, w.norm(), c.eps()));
        Tensor rows = dead(dead, normed.reshape(n, vd));
        Tensor z = gate.shape().dim(1) == vd ? gate : dead(dead, gate.slice(1, gateAt, gateAt + vd));
        Tensor gated = dead(dead, rows.mul(dead(dead, z.sigmoid())));
        return dead(dead, gated.matmul(net.out().w()));
    }

    /**
     * Records the experts of {@code h}. With the routed ones on the device too, that is all of
     * them; else the shared expert, and the experts' input beside the router's logits for
     * {@link #handOff}.
     */
    private void experts(Qwen4.Experts ffn, Piece p, Tensor h, Weights w) {
        int n = p.n();
        int d = c.embd();
        int e = c.experts();
        int k = c.expertsUsed();
        List<Tensor> dead = p.dead;
        Tensor logits = dead(dead, h.matmul(ffn.router().w()));
        if (ffn.stackedGateUp() != null) {
            Tensor routed = dead(dead, Qwen35Kernels.moeRoute(logits, n, e, k, c.expertScale()));
            Tensor shared = shared(ffn, h, w, dead);
            int ff = ffn.down()[0].in();
            Tensor gateUp = dead(dead, h.matmulPackedIndexed(ffn.stackedGateUp(), routed, n * k, d));
            Tensor act = dead(dead, Qwen35Kernels.swiglu(gateUp, ff));
            Tensor each = dead(dead, act.matmulPackedIndexed(ffn.stackedDown(), routed, n * k, ff));
            p.out = Qwen35Kernels.moeCombine(each, routed, shared, n, k, d);
            return;
        }
        p.handOff = Tensor.concat(1, h, logits);
        // the input itself is read again by the cached experts
        p.out = shared(ffn, h, w, dead);
        dead.add(h);
    }

    /**
     * Waits for the experts' input of block {@code block}, records the experts the device holds
     * and runs the others on the CPU: here, or beside the caller with {@code aside}.
     */
    private void handOff(Qwen4.Experts ffn, Piece p, int block, boolean aside) {
        if (p.handOff == null) {
            return;
        }
        int n = p.n();
        int d = c.embd();
        int e = c.experts();
        List<Tensor> dead = p.dead;
        float[] host = p.handOff.toArray();
        p.handOff.release();
        p.handOff = null;
        float[] input = new float[n * d];
        float[] scores = new float[n * e];
        for (int t = 0; t < n; t++) {
            System.arraycopy(host, t * (d + e), input, t * d, d);
            System.arraycopy(host, t * (d + e) + d, scores, t * e, e);
        }
        Qwen4.Picks picks = Qwen4.Experts.route(scores, n, c);
        boolean[] cached = new boolean[e];
        List<Together> together = new ArrayList<>();
        Tensor near = p.out;
        Tensor h = null;
        int missed = 0;
        for (int x = 0; x < e; x++) {
            List<Integer> tokens = picks.tokens().get(x);
            if (tokens.isEmpty()) {
                continue;
            }
            Qwen4.ExpertCopy copy = null;
            if (cache != null) {
                int key = block * e + x;
                used.merge(key, tokens.size(), Integer::sum);
                copy = cache.peek(key);
            }
            if (copy == null) {
                missed++;
                continue;
            }
            cached[x] = true;
            if (n <= TOGETHER && copy.slot() >= 0) {
                together.add(new Together(copy.slot(), tokens, picks.weights().get(x)));
                continue;
            }
            if (h == null) {
                h = dead(dead, Tensor.of(Shape.of(n, d), input, device));
            }
            Tensor y = onCopy(copy, ffn.down()[x].in(), h, n, tokens, picks.weights().get(x), dead);
            if (near != null) {
                dead.add(near);
            }
            near = near == null ? y : near.add(y);
        }
        if (!together.isEmpty()) {
            if (h == null) {
                h = dead(dead, Tensor.of(Shape.of(n, d), input, device));
            }
            Tensor sum = together(together, ffn.down()[0].in(), h, n, dead);
            if (near != null) {
                dead.add(near);
            }
            near = near == null ? sum : near.add(sum);
        }
        p.out = near;
        if (near != null && missed > 0) {
            Tensor.evaluate(List.of(near));
            device.flush();   // the device works on it while the CPU runs the other experts
        }
        if (missed == 0) {
            return;
        }
        if (aside) {
            p.experts = EXPERTS.submit(() -> ffn.run(input, n, picks, cached, c));
        } else {
            p.experts = CompletableFuture.completedFuture(ffn.run(input, n, picks, cached, c));
        }
    }

    /** A cached expert's weighted output for its tokens, added into rows of zeros {@code [n, embd]}. */
    private Tensor onCopy(Qwen4.ExpertCopy copy, int ff, Tensor h, int n, List<Integer> tokens, List<Float> weights,
            List<Tensor> dead) {
        int m = tokens.size();
        float[] at = new float[m];
        float[] by = new float[m];
        for (int r = 0; r < m; r++) {
            at[r] = tokens.get(r);
            by[r] = weights.get(r);
        }
        Tensor index = n == 1 ? null : dead(dead, Tensor.of(Shape.of(m), at, device));
        Tensor rows = n == 1 ? h : dead(dead, h.gather(0, index));
        Tensor gateUp = dead(dead, rows.matmul(copy.gateUp()));
        Tensor act = dead(dead, Qwen35Kernels.swiglu(gateUp, ff));
        Tensor out = dead(dead, act.matmul(copy.down()));
        Tensor weighted = dead(dead, out.mul(dead(dead, Tensor.of(Shape.of(m, 1), by, device))));
        return n == 1 ? weighted : dead(dead, weighted.scatterAdd(0, index, n));
    }
    /** A cached expert in the stacks: its place, and its tokens with their weights. */
    private record Together(int slot, List<Integer> tokens, List<Float> weights) {
    }

    /**
     * The sum of those experts' weighted outputs {@code [n, embd]}, from one product over the
     * stacked gate and up weights and one over the down weights.
     */
    private Tensor together(List<Together> experts, int ff, Tensor h, int n, List<Tensor> dead) {
        int count = 0;
        for (Together e : experts) {
            count += e.tokens().size();
        }
        float[] slot = new float[count];
        float[] token = new float[count];
        float[] weight = new float[count];
        int at = 0;
        for (Together e : experts) {
            for (int r = 0; r < e.tokens().size(); r++, at++) {
                slot[at] = e.slot();
                token[at] = e.tokens().get(r);
                weight[at] = e.weights().get(r);
            }
        }
        Tensor which = dead(dead, Tensor.of(Shape.of(count), slot, device));
        Tensor by = dead(dead, Tensor.of(Shape.of(count, 1), weight, device));
        // one token's experts read the same row; with more, each reads its token's
        Tensor index = n == 1 ? null : dead(dead, Tensor.of(Shape.of(count), token, device));
        Tensor rows = n == 1 ? h : dead(dead, h.gather(0, index));
        Tensor gateUp = dead(dead, rows.matmulPackedIndexed(stacks.gateUp(), which, count, c.embd()));
        Tensor act = dead(dead, Qwen35Kernels.swiglu(gateUp, ff));
        Tensor each = dead(dead, act.matmulPackedIndexed(stacks.down(), which, count, ff));
        Tensor weighted = dead(dead, each.mul(by));
        if (n > 1) {
            return dead(dead, weighted.scatterAdd(0, index, n));
        }
        return dead(dead, dead(dead, weighted.sum(0)).reshape(1, c.embd()));
    }

    /** The shared expert's gated output, or {@code null} without one. */
    private Tensor shared(Qwen4.Experts ffn, Tensor h, Weights w, List<Tensor> dead) {
        if (ffn.sharedUp() == null) {
            return null;
        }
        Tensor gate = dead(dead, h.matmul(ffn.sharedGate().w()));
        Tensor up = dead(dead, h.matmul(ffn.sharedUp().w()));
        Tensor silu = dead(dead, gate.activation(ActivationOp.SILU, 0));
        Tensor act = dead(dead, silu.mul(up));
        Tensor down = dead(dead, act.matmul(ffn.sharedDown().w()));
        Tensor scale = dead(dead, dead(dead, h.matmul(w.shared())).sigmoid());
        return dead(dead, down.mul(scale));
    }
}