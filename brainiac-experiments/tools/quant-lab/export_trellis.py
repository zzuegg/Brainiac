"""Write a GGUF that Brainiac reads natively: the inner matrices in its TRELLIS2/TRELLIS3 formats
(GGML type ids 250/251, see brainiac-io Trellis.java), everything else copied as it is.

usage: python export_trellis.py SRC.gguf IMATRIX OUT.gguf [--high REGEX] [--alpha 0.5] [--low-k 2] [--high-k 3]

Matrices whose name matches REGEX get --high-k bits, the others --low-k. For each matrix W (rows x cols):
  s = importance scale per input (from the imatrix), sigma = random signs seeded by cols,
  W_rot = (W diag(s sigma)) H, H the normalized Sylvester Hadamard in blocks of B (one B for the file),
  W_rot coded per 256 values by Viterbi over the 12-bit bitshift trellis with the 1MAD codebook,
and "<name>.trellis_in" = sigma / s (F32) is written so the reader computes W x = W_rot (H (t x)).
Matrices that see the same input (query, key, value) get the same vector, so they share one rotation."""
import sys, os, re, time, argparse, numpy as np, gguf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qlab import hadamard, trellis_states

L, T = 12, 256
TYPES = {2: (250, 68), 3: (251, 100)}
for k, (tid, nbytes) in TYPES.items():
    gguf.GGML_QUANT_SIZES[tid] = (T, nbytes)


def codebook_1mad():
    s = np.arange(1 << L, dtype=np.uint64)
    x = (s * 34038481 + 76625530) & 0xFFFFFFFF
    total = sum(((x >> (8 * i)) & 0xFF) for i in range(4)).astype(np.float64)
    return (total - 510) / np.sqrt(4 * (256.0 * 256.0 - 1) / 12)


def pack_blocks(d, s0, j, k):
    """d (n,) float16, s0 (n,) states, j (n, T-1) new low bits -> (n, bytes) uint8, Trellis.java's layout."""
    n = len(d)
    head = np.empty((n, 4), np.uint8)
    head[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(n, 2)
    head[:, 2:4] = s0.astype(np.uint16).view(np.uint8).reshape(n, 2)
    bits = ((j[:, :, None] >> np.arange(k)) & 1).astype(np.uint8).reshape(n, -1)   # LSB first
    body = np.packbits(bits, axis=1, bitorder="little")
    out = np.concatenate([head, body], 1)
    assert out.shape[1] == TYPES[k][1], out.shape
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("imatrix"); ap.add_argument("out")
    ap.add_argument("--high", default=None); ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--low-k", type=int, default=2); ap.add_argument("--high-k", type=int, default=3)
    a = ap.parse_args()
    r = gguf.GGUFReader(a.src)
    imx = {t.name: np.array(t.data, dtype=np.float64) for t in gguf.GGUFReader(a.imatrix).tensors}
    cb = codebook_1mad()

    def coded(t):
        shape = [int(x) for x in t.shape]
        return (t.name.startswith("blk.") and len(shape) == 2 and t.name.endswith(".weight")
                and shape[1] >= T and shape[0] % T == 0 and t.name + ".in_sum2" in imx)

    targets = [t for t in r.tensors if coded(t)]
    B = min(min(int(t.shape[0]) & -int(t.shape[0]) for t in targets), 4096)
    print(f"{len(targets)} matrices, Hadamard block {B}", flush=True)
    H = hadamard(B)
    signs = {}

    arch = r.fields["general.architecture"]; arch = bytes(arch.parts[arch.data[0]]).decode()
    w = gguf.GGUFWriter(a.out, arch)
    for f in r.fields.values():
        if f.name.startswith("GGUF.") or f.name == "general.architecture":
            continue
        vt = f.types[0]
        if vt == gguf.GGUFValueType.ARRAY:
            sub = f.types[-1]
            val = ([bytes(f.parts[i]).decode("utf-8", errors="surrogateescape") for i in f.data]
                   if sub == gguf.GGUFValueType.STRING else [f.parts[i].tolist()[0] for i in f.data])
            w.add_key_value(f.name, val, vt, sub_type=sub)
        elif vt == gguf.GGUFValueType.STRING:
            w.add_key_value(f.name, bytes(f.parts[f.data[0]]).decode("utf-8", errors="surrogateescape"), vt)
        else:
            w.add_key_value(f.name, f.parts[f.data[0]].tolist()[0], vt)
    w.add_uint32("trellis.version", 1)
    w.add_uint32("trellis.hadamard_block", B)

    t0 = time.time(); bits = 0.0; n = 0; err = 0.0; ref = 0.0
    names = {t.name for t in targets}
    for t in r.tensors:
        if t.name not in names:
            w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
            continue
        cols, rows = int(t.shape[0]), int(t.shape[1])
        k = a.high_k if a.high and re.search(a.high, t.name) else a.low_k
        W = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float64).reshape(rows, cols)
        h = imx[t.name + ".in_sum2"] / imx[t.name + ".counts"][0]
        s = np.maximum(h / h.mean(), 1e-4) ** (a.alpha / 2) if a.alpha > 0 else np.ones(cols)
        if cols not in signs:
            signs[cols] = np.random.default_rng(cols).choice([-1.0, 1.0], size=cols)
        sig = signs[cols]
        X = ((W * (s * sig)).reshape(rows, cols // B, B) @ H).reshape(-1, T)
        rms = np.maximum(np.sqrt((X ** 2).mean(1)), 1e-6)
        _, st = trellis_states(X / rms[:, None], L, k, cb)
        st = st.astype(np.int64)
        V = cb[st]
        d = (X * V).sum(1) / np.maximum((V * V).sum(1), 1e-12)   # least-squares scale per block
        d16 = d.astype(np.float16)
        Q = d16.astype(np.float64)[:, None] * V
        e = (((Q - X).reshape(rows, cols) ** 2).sum(), (X ** 2).sum())
        err += e[0]; ref += e[1]
        blocks = pack_blocks(d16, st[:, 0], st[:, 1:] & ((1 << k) - 1), k)
        w.add_tensor(t.name, blocks.reshape(rows, -1), raw_dtype=TYPES[k][0])
        w.add_tensor(t.name + ".trellis_in", (sig / s).astype(np.float32))
        bits += W.size * TYPES[k][1] * 8 / T; n += W.size
        print(f"{t.name} {rows}x{cols} k={k} err {e[0] / e[1]:.4f} {time.time() - t0:.0f}s", flush=True)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    print(f"wrote {a.out}: {n} coded weights at {bits / n:.3f} bpw, rotated-space err {err / ref:.4f}")


if __name__ == "__main__":
    main()
