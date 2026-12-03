"""Rebuild a GGUF taking each tensor's codes from the high-bit file when its name matches REGEX,
else from the low-bit file. usage: python mix_rebuild.py SRC.gguf LOW.npz HIGH.npz REGEX OUT.gguf"""
import sys, os, re, numpy as np, gguf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from codes import decode
src, lowp, highp, pattern, out = sys.argv[1:6]
rx = re.compile(pattern)
def load(p):
    z = np.load(p); c = {}
    for key in z.files:
        name, field = key.split("|"); c.setdefault(name, {})[field] = z[key]
    return c
low, high = load(lowp), load(highp)
r = gguf.GGUFReader(src)
arch = r.fields["general.architecture"]; arch = bytes(arch.parts[arch.data[0]]).decode()
w = gguf.GGUFWriter(out, arch)
for f in r.fields.values():
    if f.name.startswith("GGUF.") or f.name == "general.architecture":
        continue
    vt = f.types[0]
    if vt == gguf.GGUFValueType.ARRAY:
        sub = f.types[-1]
        val = ([bytes(f.parts[i]).decode("utf-8", errors="surrogateescape") for i in f.data] if sub == gguf.GGUFValueType.STRING
               else [f.parts[i].tolist()[0] for i in f.data])
        w.add_key_value(f.name, val, vt, sub_type=sub)
    elif vt == gguf.GGUFValueType.STRING:
        w.add_key_value(f.name, bytes(f.parts[f.data[0]]).decode("utf-8", errors="surrogateescape"), vt)
    else:
        w.add_key_value(f.name, f.parts[f.data[0]].tolist()[0], vt)
bits = n = nhigh = 0
for t in r.tensors:
    if t.name in low:
        shape = [int(x) for x in t.shape]
        c = high[t.name] if rx.search(t.name) else low[t.name]
        T = int(c["T"]); k = int(c["k"]); L = int(c.get("L", 0))
        b = (L + k * (T - 1)) / T + 16 / T if str(c["method"]) == "trellis" else k + 16 / T
        bits += b * t.n_elements; n += t.n_elements
        if c is high[t.name]:
            nhigh += t.n_elements
        Q = decode(c, (shape[1], shape[0])).astype(np.float32)
        w.add_tensor(t.name, gguf.quants.quantize(Q, gguf.GGMLQuantizationType.Q8_0), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    else:
        w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print(f"MIX {pattern!r}: {nhigh / n:.1%} of weights high, {bits / n:.3f} bpw")
