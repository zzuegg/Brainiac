"""Rebuild a GGUF from the source GGUF and compact codes (needs numpy and gguf).
usage: python rebuild.py SRC.gguf CODES.npz OUT.gguf"""
import sys, os, numpy as np, gguf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from codes import decode
src, cpath, out = sys.argv[1:4]
r = gguf.GGUFReader(src)
z = np.load(cpath)
codes = {}
for key in z.files:
    name, field = key.split("|")
    codes.setdefault(name, {})[field] = z[key]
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
for t in r.tensors:
    if t.name in codes:
        shape = [int(x) for x in t.shape]
        Q = decode(codes[t.name], (shape[1], shape[0])).astype(np.float32)
        w.add_tensor(t.name, gguf.quants.quantize(Q, gguf.GGMLQuantizationType.Q8_0), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        print(t.name, flush=True)
    else:
        w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("wrote", out)
