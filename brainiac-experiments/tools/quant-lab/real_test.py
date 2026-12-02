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
names = sys.argv[1:] or ["blk.12.ffn_up.weight", "blk.12.ffn_down.weight", "blk.15.attn_q.weight", "blk.12.attn_qkv.weight"]
for name in names:
    W = load(name)
    h = imx[name + ".in_sum2"] / imx[name + ".counts"][0]
    H = np.diag(h)
    rows = np.random.default_rng(0).choice(W.shape[0], min(W.shape[0], 512), replace=False)
    Ws = W[np.sort(rows)]
    fwd, inv = rand_hadamard(W.shape[1])
    Wr = fwd(Ws); Hr = fwd(fwd(H).T)
    res = {}
    def run(tag, f):
        t = time.time(); Q, b = f(); res[tag] = (b, out_err(Ws, Q, H), time.time() - t)
        print(f"  {tag:28s} bpw {b:.3f}  out-err {res[tag][1]:.4f}  ({res[tag][2]:.0f}s)", flush=True)
    print(name, W.shape, "h max/median %.1f" % (h.max() / np.median(h)), flush=True)
    run("rtn2 g64", lambda: rtn(Ws, 2))
    run("lloyd2 g256", lambda: scalar_gauss(Ws, 2))
    run("had+lloyd2", lambda: (inv(scalar_gauss(Wr, 2)[0]), 2.0625))
    run("had+E8P 2bit", lambda: (inv(vq(Wr[:64], e8_codebook(2**16))[0]) if False else inv(vq(Wr, e8_codebook(2**16))[0]), 2.0625))
    run("had+trellis L12", lambda: (inv(trellis_fast(Wr, L=12)[0]), 2.1016))
    q, b = col_lloyd(2); run("had+lloyd2+GPTQ", lambda: (inv(gptq(Wr, Hr, q)), b))
    q, b = col_trellis(12); run("had+trellis L12+GPTQ", lambda: (inv(gptq(Wr, Hr, q)), b))
    q, b = col_lloyd(2); run("lloyd2+GPTQ (no rot)", lambda: (gptq(Ws, H, q), b))
