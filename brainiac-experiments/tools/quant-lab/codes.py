"""Compact codes for the fake-quantized tensors, and decoding them (shared by build and rebuild).
A tensor's codes: method, alpha-whitening vector s (c), rotation seed, per-sequence fp16 scale,
and the packed bits (2-bit Lloyd indices, or trellis start state + k-bit shifts)."""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qlab import rand_hadamard, lloyd_levels

def pack(bits_arr, k):
    """Pack an int array of k-bit values (last axis) into bytes, little end first."""
    v = bits_arr.astype(np.uint8)
    per = 8 // k
    n = v.shape[-1]
    pad = (-n) % per
    if pad:
        v = np.concatenate([v, np.zeros(v.shape[:-1] + (pad,), np.uint8)], -1)
    v = v.reshape(v.shape[:-1] + (-1, per))
    out = np.zeros(v.shape[:-1], np.uint8)
    for i in range(per):
        out |= v[..., i] << (k * i)
    return out

def unpack(b, k, n):
    per = 8 // k
    v = np.stack([(b >> (k * i)) & ((1 << k) - 1) for i in range(per)], -1)
    return v.reshape(b.shape[:-1] + (-1,))[..., :n]

def decode(c, shape):
    """c: dict of arrays for one tensor -> float64 matrix (rows, cols)."""
    rows, cols = shape
    T = int(c["T"])
    method = str(c["method"])
    if method == "lloyd":
        lv = np.asarray(c["levels"], np.float64)
        idx = unpack(c["bits"], int(c["k"]), T)
        Z = lv[idx]
    else:
        L, k = int(c["L"]), int(c["k"])
        cb = np.asarray(c["cb"], np.float64)
        j = unpack(c["bits"], k, T - 1).astype(np.int64)
        st = np.empty(j.shape[:-1] + (T,), np.int64)
        st[..., 0] = c["s0"]
        for t in range(1, T):
            st[..., t] = ((st[..., t - 1] << k) & ((1 << L) - 1)) | j[..., t - 1]
        Z = cb[st]
    X = Z * c["rms"].astype(np.float64)[:, None]
    _, inv = rand_hadamard(cols, seed=int(c["seed"]))
    return inv(X.reshape(rows, cols)) / c["s"]
