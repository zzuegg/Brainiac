import numpy as np, time, sys
sys.path.insert(0, "/mnt/project-files/quant-lab")
from qlab import *
rng = np.random.default_rng(0)
W = rng.standard_normal((64, 4096))
print("Shannon bound at 2 bpw: %.4f, 3 bpw: %.4f" % (2**-4, 2**-6))
for name, f in [("rtn2 g64", lambda: rtn(W, 2)), ("rtn3 g64", lambda: rtn(W, 3)),
                ("lloyd2", lambda: scalar_gauss(W, 2)), ("lloyd3", lambda: scalar_gauss(W, 3)),
                ("E8 2bit (2^16)", lambda: vq(W, e8_codebook(2**16))),
                ("trellis L12 k2", lambda: trellis(W[:8], L=12, k=2))]:
    t = time.time(); Q, b = f(); Wr = W[:Q.shape[0]]
    print(f"{name:16s} bpw {b:.3f}  err {proxy_err(Wr, Q):.4f}  {time.time()-t:.1f}s", flush=True)
