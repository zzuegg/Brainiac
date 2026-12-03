"""Hessian-aware column-by-column quantization (GPTQ / LDLQ) with pluggable column quantizers,
in a (randomized Hadamard) rotated basis."""
import numpy as np, math, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qlab import *

def col_lloyd(bits, T=256):
    lv = lloyd_levels(bits); edges = (lv[1:] + lv[:-1]) / 2
    def q(w):  # w: (r,) one input column, scale per T rows
        X = w.reshape(-1, T)
        s = np.sqrt((X ** 2).mean(1, keepdims=True)) + 1e-12
        return (lv[np.searchsorted(edges, X / s)] * s).ravel()
    return q, bits + 16 / T

def col_trellis(L=12, k=2, T=256):
    cb = trellis_codebook(L)
    def q(w):
        Q, _ = trellis_fast(w.reshape(1, -1), L=L, k=k, T=T, group=T, cb=cb)
        return Q.ravel()
    return q, (L + k * (T - 1)) / T + 16 / T

def gptq(W, H, colq, block=128, damp=0.01):
    """W (r, c), H (c, c) input second-moment matrix. Returns Q."""
    W = W.astype(np.float64).copy()
    r, c = W.shape
    H = H + damp * np.mean(np.diag(H)) * np.eye(c)
    Hinv = np.linalg.inv(H)
    U = np.linalg.cholesky(Hinv[::-1, ::-1])[::-1, ::-1].T  # upper: Hinv = U^T U
    Q = np.zeros_like(W)
    for b0 in range(0, c, block):
        b1 = min(c, b0 + block)
        W1 = W[:, b0:b1].copy(); E1 = np.zeros_like(W1)
        U1 = U[b0:b1, b0:b1]
        for i in range(b1 - b0):
            w = W1[:, i]
            q = colq(w)
            Q[:, b0 + i] = q
            e = (w - q) / U1[i, i]
            W1[:, i:] -= np.outer(e, U1[i, i:])
            E1[:, i] = e
        W[:, b1:] -= E1 @ U[b0:b1, b1:]
    return Q

def out_err(W, Q, H):
    D = W - Q
    return np.einsum("ij,jk,ik->", D, H, D) / np.einsum("ij,jk,ik->", W, H, W)
