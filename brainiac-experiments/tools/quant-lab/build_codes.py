"""Quantize the inner matrices of a GGUF; write their compact codes to OUT.npz.
usage: python3 build_codes.py SRC.gguf IMATRIX OUT.npz METHOD(lloyd2|lloyd3|trellis2|trellis3) [alpha] [L]"""
import sys, time, zlib, numpy as np, gguf
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from qlab import *
from codes import pack, decode
src, imp, out, method = sys.argv[1:5]
alpha = float(sys.argv[5]) if len(sys.argv) > 5 else 0.5
L = int(sys.argv[6]) if len(sys.argv) > 6 else 12
T = 256
r = gguf.GGUFReader(src)
imx = {t.name: np.array(t.data, dtype=np.float64) for t in gguf.GGUFReader(imp).tensors}
codes = {}; bits = 0.0; n = 0; t0 = time.time()
for t in r.tensors:
    shape = [int(x) for x in t.shape]
    if not (t.name.startswith("blk.") and len(shape) == 2 and t.name.endswith(".weight")
            and shape[1] >= 256 and shape[0] % 256 == 0 and t.name + ".in_sum2" in imx):
        continue
    rows, cols = shape[1], shape[0]
    W = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float64).reshape(rows, cols)
    h = imx[t.name + ".in_sum2"] / imx[t.name + ".counts"][0]
    s = (np.maximum(h / h.mean(), 1e-4) ** (alpha / 2)).astype(np.float32) if alpha > 0 else np.ones(cols, np.float32)
    seed = zlib.crc32(t.name.encode()) & 0xFFFF
    fwd, _ = rand_hadamard(cols, seed=seed)
    X = fwd(W * s).reshape(-1, T)
    rms = np.maximum(np.sqrt((X ** 2).mean(1)), 1e-6).astype(np.float16)
    c = dict(T=T, seed=seed, s=s, rms=rms)
    if method.startswith("lloyd"):
        k = int(method[-1]); lv = lloyd_levels(k); edges = (lv[1:] + lv[:-1]) / 2
        idx = np.searchsorted(edges, X / rms.astype(np.float64)[:, None])
        c.update(method="lloyd", k=k, levels=lv.astype(np.float32), bits=pack(idx, k))
        b = k + 16 / T
    else:
        k = int(method[-1])
        cb = trellis_codebook(L)
        Zs = X / rms.astype(np.float64)[:, None]
        _, st = trellis_states(Zs, L, k, cb)
        st = st.astype(np.int64)
        j = st[:, 1:] & ((1 << k) - 1)  # each step shifts k new low bits in
        c.update(method="trellis", L=L, k=k, cb=cb.astype(np.float32), s0=st[:, 0].astype(np.uint16), bits=pack(j, k))
        b = (L + k * (T - 1)) / T + 16 / T
    codes[t.name] = c
    bits += b * W.size; n += W.size
    if len(codes) == 1:  # check decode on the first tensor
        Q = decode(c, (rows, cols))
        e = ((Q - W) ** 2 * h).sum() / ((W ** 2) * h).sum()
        print(f"first tensor decode check: out-err {e:.4f}", flush=True)
    print(f"{t.name} {rows}x{cols} {time.time()-t0:.0f}s", flush=True)
flat = {}
for name, c in codes.items():
    for key, v in c.items():
        flat[f"{name}|{key}"] = np.asarray(v)
np.savez(out, **flat)
print(f"quantized {n} weights at {bits / n:.3f} bpw")
