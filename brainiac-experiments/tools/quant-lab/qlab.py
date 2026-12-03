"""Quantizer lab: bits per weight vs error for several schemes.
All schemes work on rows of a weight matrix (rows = outputs). Error metric:
  proxy = sum_j h_j (W - Q)_ij^2 / sum_j h_j W_ij^2   (h = input second moments, 1 if unknown)
measured in the original basis (rotations are undone before comparing).
"""
import numpy as np, itertools, math, time

# ---------------------------------------------------------------- rotations
def hadamard(n):
    assert n & (n - 1) == 0
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(n)

def rand_hadamard(n, seed=0):
    """Randomized Hadamard (sign flips then Hadamard), blockwise if n not a power of 2."""
    rng = np.random.default_rng(seed)
    b = n & -n  # largest power of two dividing n
    b = min(b, 4096)
    s = rng.choice([-1.0, 1.0], size=n)
    H = hadamard(b)
    def fwd(W):   # W (rows, n): rotate inputs
        X = (W * s).reshape(W.shape[0], n // b, b)
        return (X @ H.T).reshape(W.shape)
    def inv(W):
        X = W.reshape(W.shape[0], n // b, b) @ H
        return X.reshape(W.shape) * s
    return fwd, inv

# ---------------------------------------------------------------- scalar
def rtn(W, bits, group=64):
    """Round to nearest, symmetric-ish affine per group with fp16 scale+min. bpw = bits + 32/group."""
    r, c = W.shape
    X = W.reshape(r, c // group, group)
    lo = X.min(-1, keepdims=True); hi = X.max(-1, keepdims=True)
    L = 2 ** bits - 1
    s = (hi - lo) / L; s[s == 0] = 1
    q = np.clip(np.round((X - lo) / s), 0, L)
    return (q * s + lo).reshape(r, c), bits + 32 / group

_LL = {}
def lloyd_levels(bits, iters=200):
    """Lloyd-Max levels for a unit Gaussian (cached)."""
    if bits in _LL:
        return _LL[bits]
    _LL[bits] = _lloyd(bits, iters)
    return _LL[bits]

def _lloyd(bits, iters):
    rng = np.random.default_rng(1)
    x = np.sort(rng.standard_normal(400000))
    lv = np.quantile(x, (np.arange(2 ** bits) + 0.5) / 2 ** bits)
    for _ in range(iters):
        edges = (lv[1:] + lv[:-1]) / 2
        idx = np.searchsorted(edges, x)
        lv = np.array([x[idx == k].mean() for k in range(len(lv))])
    return lv

def scalar_gauss(W, bits, group=256):
    """Lloyd-Max Gaussian codebook, one fp16 scale per group (for rotated, ~Gaussian weights)."""
    lv = lloyd_levels(bits)
    r, c = W.shape
    X = W.reshape(r, c // group, group)
    s = np.sqrt((X ** 2).mean(-1, keepdims=True)) + 1e-12
    Z = X / s
    edges = (lv[1:] + lv[:-1]) / 2
    q = lv[np.searchsorted(edges, Z)]
    return (q * s).reshape(r, c), bits + 16 / group

# ---------------------------------------------------------------- E8 lattice codebook
def e8_points(radius2_max):
    """All points of E8 = D8 u (D8 + 1/2) with squared norm <= radius2_max (vectorized)."""
    m = int(math.isqrt(int(radius2_max)))
    out = []
    for vals in (np.arange(-m, m + 1, dtype=np.float32), np.arange(-m - 0.5, m + 1, 1.0, dtype=np.float32)):
        # build coordinate by coordinate, pruning on partial norm
        P = vals[:, None]
        for _ in range(7):
            n = (P ** 2).sum(1)
            P = np.concatenate([np.repeat(P, len(vals), 0), np.tile(vals, len(P))[:, None]], 1)
            P = P[(P ** 2).sum(1) <= radius2_max]
        P = P[np.mod(np.round(P.sum(1)), 2) == 0]
        out.append(P)
    return np.concatenate(out).astype(np.float64)

_CB = {}
def e8_codebook(size):
    """The `size` lowest-norm points of E8 shifted by 1/4 (as QuIP#'s E8P), ties broken arbitrarily."""
    if size in _CB:
        return _CB[size]
    shift = 0.25
    r2 = 2
    while True:
        P = e8_points(r2 + 3) + shift
        if len(P) >= size:
            break
        r2 += 2
    n = (P ** 2).sum(1)
    P = P[np.argsort(n, kind="stable")[:size]]
    _CB[size] = P
    return P

def vq(W, CB, group=256, chunk=4096, iters=0):
    """Vector quantize 8-wide pieces of W to codebook CB, one fp16 scale per group (searched)."""
    r, c = W.shape
    d = CB.shape[1]
    X = W.reshape(r, c // group, group)
    rms = np.sqrt((X ** 2).mean(-1, keepdims=True)) + 1e-12
    cbn = (CB ** 2).sum(1)
    best = None
    # pick the global scale multiplier that minimizes error (the codebook has a fixed size)
    for mult in ([None] if iters == -1 else [0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6]):
        s = rms / (math.sqrt((CB ** 2).sum(1).mean() / d) * mult)
        V = (X / s).reshape(-1, d)
        out = np.empty_like(V)
        for i in range(0, len(V), chunk):
            v = V[i:i + chunk]
            dist = cbn[None, :] - 2 * v @ CB.T
            out[i:i + chunk] = CB[dist.argmin(1)]
        Q = (out.reshape(r, c // group, group) * s).reshape(r, c)
        e = ((Q - W) ** 2).sum()
        if best is None or e < best[0]:
            best = (e, Q, mult)
    bits = math.log2(len(CB)) / d + 16 / group
    return best[1], bits

# ---------------------------------------------------------------- trellis (bitshift trellis, QTIP-like)
def trellis_codebook(L, seed=7):
    """Gaussian value per L-bit state (a stored random codebook; QTIP computes it with a hash instead)."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(2 ** L)
    return (v - v.mean()) / v.std()

def trellis(W, L=12, k=2, T=256, group=256):
    """Viterbi over a bitshift trellis: state = last L bits, each step shifts in k new bits and emits
    codebook[state]. bpw = k + 16/group (the initial state is free: it is the first L/k symbols)."""
    cb = trellis_codebook(L)
    S = 2 ** L
    r, c = W.shape
    X = W.reshape(-1, T)
    rms = np.sqrt((X ** 2).mean(-1, keepdims=True)) + 1e-12
    Z = X / rms
    out = np.empty_like(Z)
    # predecessor of state s: (s >> k) | (j << (L-k)) for j in 0..2^k-1
    s = np.arange(S)
    preds = np.stack([(s >> k) | (j << (L - k)) for j in range(2 ** k)], 1)  # (S, 2^k)
    for b0 in range(0, len(Z), 64):
        zb = Z[b0:b0 + 64]                      # (B, T)
        B = len(zb)
        cost = (zb[:, :1] - cb[None, :]) ** 2   # step 0: any state
        back = np.empty((T, B, S), dtype=np.uint8)
        for t in range(1, T):
            pc = cost[:, preds]                 # (B, S, 2^k)
            j = pc.argmin(2)
            cost = np.take_along_axis(pc, j[:, :, None], 2)[:, :, 0] + (zb[:, t:t + 1] - cb[None, :]) ** 2
            back[t] = j
        st = cost.argmin(1)
        seq = np.empty((B, T), dtype=np.int64)
        for t in range(T - 1, -1, -1):
            seq[:, t] = st
            if t:
                j = back[t][np.arange(B), st]
                st = (st >> k) | (j.astype(np.int64) << (L - k))
        out[b0:b0 + 64] = cb[seq]
    Q = (out * rms).reshape(r, c)
    # a sequence of T values needs L + k (T-1) bits ~ k per value
    return Q, (L + k * (T - 1)) / T + 16 / group

# ---------------------------------------------------------------- metric
def proxy_err(W, Q, h=None):
    D = (W - Q) ** 2
    if h is None:
        return D.sum() / (W ** 2).sum()
    return (D * h).sum() / ((W ** 2) * h).sum()

# ---------------------------------------------------------------- E8 lattice, entropy coded
def _round_d8(X):
    """Nearest point of D8 (integer vectors with even sum), Conway & Sloane."""
    R = np.round(X)
    odd = (R.sum(1) % 2) != 0
    if odd.any():
        Xo, Ro = X[odd], R[odd]
        d = Xo - Ro
        i = np.abs(d).argmax(1)
        rows = np.arange(len(Xo))
        Ro[rows, i] += np.where(d[rows, i] > 0, 1, -1)
        # where d == 0 exactly, direction is arbitrary; fine
        R[odd] = Ro
    return R

def e8_nearest(X):
    """Nearest E8 point for each row of X (n, 8)."""
    A = _round_d8(X)
    B = _round_d8(X - 0.5) + 0.5
    da = ((X - A) ** 2).sum(1)
    db = ((X - B) ** 2).sum(1)
    return np.where((da <= db)[:, None], A, B)

def entropy_bits(keys):
    """Achievable rate for 8-dim E8 points (keys = 2 * point, int): coset flag, then each coordinate
    coded on its own given the coset (an upper bound on what an entropy coder needs; the parity
    constraint, worth about one bit per vector, is not exploited)."""
    def H(v):
        _, c = np.unique(v, return_counts=True)
        p = c / c.sum()
        return -(p * np.log2(p)).sum()
    half = (keys[:, 0] % 2) != 0
    ph = half.mean()
    bits = H(half.astype(np.int8))
    for m, w in ((half, ph), (~half, 1 - ph)):
        if m.any():
            bits += w * sum(H(keys[m, i]) for i in range(8))
    return bits

def e8_ec(W, target_bpw=2.0, group=256, h=None):
    """E8 lattice quantization with an entropy coder: scale tuned so the point entropy hits the target.
    Returns Q and the measured rate (entropy per weight + scale overhead). One step size for the tensor,
    rows normalized by an fp16 scale per group."""
    r, c = W.shape
    X = W.reshape(r, c // group, group)
    rms = np.sqrt((X ** 2).mean(-1, keepdims=True)) + 1e-12
    Z = (X / rms).reshape(-1, 8)
    lo, hi = 0.05, 2.0   # step size (lattice scale)
    sample = Z[np.random.default_rng(0).choice(len(Z), min(len(Z), 200000), replace=False)]
    for _ in range(30):
        st = math.sqrt(lo * hi)
        P = e8_nearest(sample / st)
        rate = entropy_bits((P * 2).astype(np.int16)) / 8
        if rate > target_bpw:
            lo = st
        else:
            hi = st
    st = hi
    P = e8_nearest(Z / st)
    rate = entropy_bits((P[: min(len(P), 2000000)] * 2).astype(np.int16)) / 8
    Q = (P * st).reshape(r, c // group, group) * rms
    return Q.reshape(r, c), rate + 16 / group

# ---------------------------------------------------------------- fast trellis (C)
import ctypes, os
_lib = None
def _trellis_lib():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libtrellis.so"))
        f = ctypes.POINTER(ctypes.c_float)
        _lib.trellis_quant.argtypes = [f, f, f, ctypes.POINTER(ctypes.c_int32), ctypes.c_long, ctypes.c_int,
                                       ctypes.c_int, ctypes.c_int, f]
    return _lib

def trellis_fast(W, L=12, k=2, T=256, group=256, wt=None, cb=None, states=False):
    """As trellis(), in C. wt: optional per-weight importance (same shape as W)."""
    if cb is None:
        cb = trellis_codebook(L)
    r, c = W.shape
    X = W.reshape(-1, T).astype(np.float64)
    rms = np.sqrt((X ** 2).mean(-1, keepdims=True)) + 1e-12
    Z = np.ascontiguousarray((X / rms).astype(np.float32))
    out = np.empty_like(Z)
    cbf = np.ascontiguousarray(cb.astype(np.float32))
    wp = None
    if wt is not None:
        wa = np.ascontiguousarray(wt.reshape(-1, T).astype(np.float32))
        wp = wa.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    P = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    st = np.empty(Z.shape, dtype=np.int32) if states else None
    _trellis_lib().trellis_quant(P(Z), wp, P(out), st.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if states else None,
                                 len(Z), T, L, k, P(cbf))
    Q = (out.astype(np.float64) * rms).reshape(r, c)
    if states:
        return Q, (L + k * (T - 1)) / T + 16 / group, st, rms
    return Q, (L + k * (T - 1)) / T + 16 / group

# ---------------------------------------------------------------- trellis without a C compiler (numba)
def _numba_trellis():
    import numba as nb

    @nb.njit(parallel=True, cache=True, fastmath=True)
    def run(x, out, states, T, L, K, cb):
        S = 1 << L
        P = 1 << K
        nseq = x.shape[0]
        for q in nb.prange(nseq):
            cost = np.empty(S, np.float32)
            nc = np.empty(S, np.float32)
            back = np.empty((T, S), np.uint8)
            for s in range(S):
                d = x[q, 0] - cb[s]
                cost[s] = d * d
            for t in range(1, T):
                v = x[q, t]
                for s in range(S):
                    base = s >> K
                    best = np.float32(3.4e38)
                    bj = 0
                    for j in range(P):
                        c = cost[base | (j << (L - K))]
                        if c < best:
                            best = c
                            bj = j
                    d = v - cb[s]
                    nc[s] = best + d * d
                    back[t, s] = bj
                cost, nc = nc, cost
            st = 0
            best = np.float32(3.4e38)
            for s in range(S):
                if cost[s] < best:
                    best = cost[s]
                    st = s
            for t in range(T - 1, -1, -1):
                out[q, t] = cb[st]
                states[q, t] = st
                if t > 0:
                    j = back[t, st]
                    st = (st >> K) | (j << (L - K))
    return run

_NB = None
def trellis_states(Z, L, k, cb):
    """Viterbi over rows of Z (n, T) already normalized: returns (values, states). C if built, else numba."""
    global _NB
    Z = np.ascontiguousarray(Z.astype(np.float32))
    out = np.empty_like(Z)
    st = np.empty(Z.shape, np.int32)
    cbf = np.ascontiguousarray(cb.astype(np.float32))
    here = os.path.dirname(os.path.abspath(__file__))
    if os.path.exists(os.path.join(here, "libtrellis.so")):
        P = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        _trellis_lib().trellis_quant(P(Z), None, P(out), st.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                                     len(Z), Z.shape[1], L, k, P(cbf))
    else:
        if _NB is None:
            _NB = _numba_trellis()
        _NB(Z, out, st, Z.shape[1], L, k, cbf)
    return out, st
