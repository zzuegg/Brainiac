# Writes draft.gguf: a random multi-token-prediction block for model-q8.gguf (see make_qwen4.py),
# as Qwen4's draft head files hold one: one full-attention block with experts and the nextn
# tensors, its matrices in Q8_0. Its guesses mean nothing; the tests need the shapes.
#   python make_qwen4_draft.py <llama.cpp checkout> <out dir>
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(sys.argv[1], "gguf-py"))
import gguf

EMBD, STREAMS, RANK, EXPERTS, WIDTH, HEADS, HEAD_DIM, LAYERS = 32, 4, 8, 8, 32, 2, 16, 4
WIDE = EMBD * STREAMS

rng = np.random.default_rng(11)
w = gguf.GGUFWriter(os.path.join(sys.argv[2], "draft.gguf"), "qwen4exp")


def add(name, *shape, packed=False):
    """A tensor of the given shape, outermost dimension first."""
    data = (rng.standard_normal(shape) * (0.3 if len(shape) == 1 else 0.25)).astype(np.float32)
    if packed:
        kind = gguf.GGMLQuantizationType.Q8_0
        data = gguf.quants.quantize(data, kind)
        w.add_tensor(f"blk.{LAYERS}.{name}", data, raw_dtype=kind)
    else:
        w.add_tensor(f"blk.{LAYERS}.{name}", data)


w.add_block_count(LAYERS + 1)
for mix in ("hc_attn", "hc_ffn"):
    add(f"{mix}_norm.weight", WIDE)
    add(f"{mix}_down_inject.weight", RANK + STREAMS, WIDE, packed=True)
    add(f"{mix}_up.weight", WIDE, RANK, packed=False)
add("attn_q.weight", 2 * HEADS * HEAD_DIM, EMBD, packed=True)
add("attn_k.weight", HEAD_DIM, EMBD, packed=True)
add("attn_v.weight", HEAD_DIM, EMBD, packed=True)
add("attn_output.weight", EMBD, HEADS * HEAD_DIM, packed=True)
add("attn_q_norm.weight", HEAD_DIM)
add("attn_k_norm.weight", HEAD_DIM)
add("ffn_gate_inp.weight", EXPERTS, EMBD)
add("ffn_gate_exps.weight", EXPERTS, WIDTH, EMBD, packed=True)
add("ffn_up_exps.weight", EXPERTS, WIDTH, EMBD, packed=True)
add("ffn_down_exps.weight", EXPERTS, EMBD, WIDTH, packed=True)
add("ffn_gate_inp_shexp.weight", EMBD)
add("ffn_gate_shexp.weight", WIDTH, EMBD, packed=True)
add("ffn_up_shexp.weight", WIDTH, EMBD, packed=True)
add("ffn_down_shexp.weight", EMBD, WIDTH, packed=True)
add("nextn.eh_proj.weight", EMBD, 2 * EMBD, packed=True)
add("nextn.enorm.weight", EMBD)
add("nextn.hnorm.weight", WIDE)
add("nextn.hc_head_norm.weight", WIDE)
add("nextn.hc_head_down.weight", RANK, WIDE, packed=True)
add("nextn.hc_head_up.weight", WIDE, RANK)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
