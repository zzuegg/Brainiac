import sys, time, numpy as np, gguf
sys.path.insert(0, "/mnt/project-files/quant-lab")
from gptq import *
r = gguf.GGUFReader("/tmp/claude-0/q35/q35.gguf")
ri = gguf.GGUFReader("/mnt/user-data/uploads/Brainiac-models-large/redundancy/bench/qwen35-2b.imatrix")
imx = {t.name: np.array(t.data, dtype=np.float64) for t in ri.tensors}
T = {t.name: t for t in r.tensors}
def load(name):
    t = T[name]
    return gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float64).reshape(int(t.shape[1]), int(t.shape[0]))
for name in sys.argv[1:]:
    W = load(name)
    h = imx[name + ".in_sum2"] / imx[name + ".counts"][0]
    H = np.diag(h)
    rows = np.sort(np.random.default_rng(0).choice(W.shape[0], min(W.shape[0], 512), replace=False))
    Ws = W[rows]
    fwd, inv = rand_hadamard(W.shape[1])
    print(name, W.shape, flush=True)
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        s = (h / h.mean()) ** (a / 2)
        Wt = fwd(Ws * s)
        Q = inv(trellis_fast(Wt, L=12)[0]) / s
        Q2 = inv(scalar_gauss(Wt, 2)[0]) / s
        print(f"  alpha {a:.2f}: had+trellis {out_err(Ws,Q,H):.4f}   had+lloyd2 {out_err(Ws,Q2,H):.4f}", flush=True)
