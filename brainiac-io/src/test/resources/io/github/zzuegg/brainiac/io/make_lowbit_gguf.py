# Writes lowbit.gguf: random blocks of the ternary and 1-bit formats next to their values.
# The values come from numpy ports of llama.cpp's dequantize_row_* (ggml-quants.c: TQ1_0, TQ2_0,
# Q1_0, Q2_0; PrismML's PQ2_0 and PTQ1_0 from ggml-org/llama.cpp#29077 and #29672), checked
# against gguf-py's own dequantization where gguf-py has one (TQ1_0, TQ2_0).
# gguf-py does not know PQ2_0 (142) or PTQ1_0 (143), so the file is written by hand here.
#   python make_lowbit_gguf.py lowbit.gguf
import struct, sys
import numpy as np

POW3 = np.array([1, 3, 9, 27, 81, 243], dtype=np.uint8)


def trits(b, n):
    """Trit n of the bytes b, as llama.cpp reads them: ((uint8)(b * 3^n) * 3) >> 8, less 1."""
    q = (b.astype(np.uint8) * POW3[n]).astype(np.uint8)
    return ((q.astype(np.uint16) * 3) >> 8).astype(np.int32) - 1


def tq1_like(raw, block, qs_bytes, qh_bytes):
    out = []
    for blk in raw.reshape(-1, qs_bytes + qh_bytes + 2):
        qs, qh = blk[:qs_bytes], blk[qs_bytes:qs_bytes + qh_bytes]
        d = np.float32(blk[qs_bytes + qh_bytes:].view(np.float16)[0])
        y = []
        j = 0
        for c in (32, 16, 8):
            while j + c <= qs_bytes:
                for n in range(5):
                    y.extend(trits(qs[j:j + c], n))
                j += c
        for n in range(4):
            y.extend(trits(qh, n))
        assert len(y) == block
        out.append(np.array(y, dtype=np.float32) * d)
    return np.concatenate(out)


def tq2_0(raw):
    out = []
    for blk in raw.reshape(-1, 66):
        qs = blk[:64]
        d = np.float32(blk[64:].view(np.float16)[0])
        y = []
        for j in (0, 32):
            for l in range(4):
                y.extend(((qs[j:j + 32] >> (2 * l)) & 3).astype(np.int32) - 1)
        out.append(np.array(y, dtype=np.float32) * d)
    return np.concatenate(out)


def two_bit(raw, block):
    """Q2_0 and PQ2_0: the scale first, then value j in bits 2 (j % 4) of byte j / 4."""
    out = []
    for blk in raw.reshape(-1, 2 + block // 4):
        d = np.float32(blk[:2].view(np.float16)[0])
        q = np.array([int((blk[2 + j // 4] >> (2 * (j % 4))) & 3) - 1 for j in range(block)], dtype=np.float32)
        out.append(q * d)
    return np.concatenate(out)


def q1_0(raw):
    out = []
    for blk in raw.reshape(-1, 18):
        d = np.float32(blk[:2].view(np.float16)[0])
        q = np.array([1 if (blk[2 + j // 8] >> (j % 8)) & 1 else -1 for j in range(128)], dtype=np.float32)
        out.append(q * d)
    return np.concatenate(out)


# name: (ggml id, values per block, bytes per block, scale offset in the block, decoder)
FORMATS = {
    "TQ1_0": (34, 256, 54, 52, lambda r: tq1_like(r, 256, 48, 4)),
    "TQ2_0": (35, 256, 66, 64, tq2_0),
    "Q1_0": (41, 128, 18, 0, q1_0),
    "Q2_0": (42, 64, 18, 0, lambda r: two_bit(r, 64)),
    "PQ2_0": (142, 128, 34, 0, lambda r: two_bit(r, 128)),
    "PTQ1_0": (143, 128, 28, 26, lambda r: tq1_like(r, 128, 24, 2)),
}


def check_against_gguf_py(name, raw, values):
    try:
        import gguf.quants as q
        from gguf import GGMLQuantizationType as T
    except ImportError:
        return
    if hasattr(T, name) and name in ("TQ1_0", "TQ2_0"):
        ref = q.dequantize(raw, getattr(T, name)).astype(np.float32).reshape(-1)
        assert np.array_equal(ref, values), name


def main(out):
    rng = np.random.default_rng(11)
    tensors = []   # (name, ggml type, dims fastest first, bytes)
    for name, (tid, block, size, scale_at, decode) in FORMATS.items():
        rows, cols = 3, block * (2 if block == 256 else 4)
        nb = rows * cols // block
        raw = rng.integers(0, 256, size=(nb, size), dtype=np.uint8)
        raw[:, scale_at:scale_at + 2] = rng.uniform(-0.1, 0.1, size=nb).astype(np.float16).view(np.uint8).reshape(nb, 2)
        values = decode(raw)
        check_against_gguf_py(name, raw, values)
        tensors.append(("q." + name, tid, (cols, rows), raw.tobytes()))
        tensors.append(("expected." + name, 0, (cols, rows), values.astype("<f4").tobytes()))

    def string(s):
        b = s.encode()
        return struct.pack("<Q", len(b)) + b

    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1)
    head += string("general.architecture") + struct.pack("<I", 8) + string("llama")
    offset = 0
    infos = b""
    for name, tid, dims, data in tensors:
        infos += string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", tid, offset)
        offset += (len(data) + 31) // 32 * 32
    body = head + infos
    body += b"\0" * (-len(body) % 32)
    for _, _, _, data in tensors:
        body += data + b"\0" * (-len(data) % 32)
    with open(out, "wb") as f:
        f.write(body)


if __name__ == "__main__":
    main(sys.argv[1])
