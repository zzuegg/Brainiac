# Writes model.gguf, hadamard.gguf and logits.f32: a tiny random Qwen3.5
# (transformers' Qwen3_5ForCausalLM: three gated delta net layers, then one gated attention
# layer), converted by llama.cpp's own convert_hf_to_gguf.py, and the float32 logits
# transformers gives for TOKENS.
# The Hadamard copy folds PrismML's rotation into every matrix the way prism.hadamard.* says:
# each stored row is H D P of the original (P only for ssm_out, from llama.cpp's tiled value
# heads to the grouped order), so x W = (H D P x) W' and the embedding row is D H of its copy.
# With "moe" it writes the same for Qwen3_5MoeForCausalLM (8 experts, 2 used, a shared expert).
#   python make_qwen35.py <llama.cpp checkout> <out dir> [moe]
import json, os, sys, tempfile
import numpy as np
import torch

LLAMA, OUT = sys.argv[1], sys.argv[2]
MOE = len(sys.argv) > 3 and sys.argv[3] == "moe"
sys.path[:0] = [LLAMA, os.path.join(LLAMA, "gguf-py")]
import gguf
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig, Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

TOKENS = [3, 17, 42, 5, 9, 60, 1, 33, 33, 12]
VOCAB, BLOCK = 64, 16

torch.manual_seed(7)
shape = dict(moe_intermediate_size=16, shared_expert_intermediate_size=32, num_experts=8, num_experts_per_tok=2) \
    if MOE else dict(intermediate_size=64)
cfg = (Qwen3_5MoeTextConfig if MOE else Qwen3_5TextConfig)(vocab_size=VOCAB, hidden_size=32, num_hidden_layers=4, **shape,
    num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_conv_kernel_dim=4,
    linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
    layer_types=["linear_attention"] * 3 + ["full_attention"], tie_word_embeddings=True,
    rms_norm_eps=1e-6, max_position_embeddings=128,
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                     "mrope_section": [1, 1, 0], "mrope_interleaved": True})
model = (Qwen3_5MoeForCausalLM if MOE else Qwen3_5ForCausalLM)(cfg).float().eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        p.copy_(torch.randn_like(p) * (0.3 if p.dim() == 1 else 0.25))
    logits = model(torch.tensor([TOKENS])).logits[0].float().numpy()
logits.astype("<f4").tofile(os.path.join(OUT, "logits.f32"))

hf = tempfile.mkdtemp()
model.save_pretrained(hf, safe_serialization=True)

# the converter wants a tokenizer; this model has none, so give it a placeholder vocabulary
import conversion.qwen as qwen
def set_vocab(self):
    w = self.gguf_writer
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen35")
    w.add_token_list([f"<t{i}>" for i in range(VOCAB)])
    w.add_token_types([gguf.TokenType.NORMAL] * VOCAB)
    w.add_token_merges([])
qwen.Qwen3_5TextModel.set_vocab = set_vocab
qwen.Qwen3_5MoeTextModel.set_vocab = set_vocab
plain = os.path.join(OUT, "model.gguf")
sys.argv = ["convert", hf, "--no-mtp", "--outtype", "f32", "--outfile", plain]
import convert_hf_to_gguf
convert_hf_to_gguf.main()

# ---------------------------------------------------------------- the folded copy
def wht(x):
    x = x.copy()
    h = 1
    while h < x.shape[-1]:
        x = x.reshape(*x.shape[:-1], -1, 2, h)
        a, b = x[..., 0, :], x[..., 1, :]
        x = np.stack([a + b, a - b], axis=-2).reshape(*x.shape[:-3], -1)
        h *= 2
    return x / np.sqrt(x.shape[-1])

nk, nv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
rep = nv // nk
def tiled_to_grouped(rows):
    hd = rows.shape[1] // nv
    y = np.empty_like(rows)
    for c in range(rep):
        for b in range(nk):
            y[:, hd * (c + rep * b):hd * (c + rep * b + 1)] = rows[:, hd * (b + nk * c):hd * (b + nk * c + 1)]
    return y

rng = np.random.default_rng(5)
reader = gguf.GGUFReader(plain)
signs = {}
def fold(name, rows):
    width = rows.shape[1]
    if width not in signs:
        signs[width] = rng.choice([-1, 1], size=width).astype(np.int32)
    if ".ssm_out." in name:
        rows = tiled_to_grouped(rows)
    rows = rows * signs[width]
    return wht(rows.reshape(rows.shape[0], -1, BLOCK)).reshape(rows.shape).astype(np.float32)

writer = gguf.GGUFWriter(os.path.join(OUT, "hadamard.gguf"), "qwen35moe" if MOE else "qwen35")
for f in reader.fields.values():
    if f.name.startswith("GGUF.") or f.name == "general.architecture":
        continue
    v = f.contents()
    writer.add_key_value(f.name, v, f.types[0], sub_type=f.types[-1] if len(f.types) > 1 else None)
names = []
for t in reader.tensors:
    data = np.array(t.data, dtype=np.float32)
    if data.ndim >= 2 and t.name.endswith(".weight") and "conv1d" not in t.name:
        # a stack of experts folds matrix by matrix
        data = np.stack([fold(t.name, m) for m in data]) if data.ndim == 3 else fold(t.name, data)
        names.append(t.name)
    elif t.name.endswith("ffn_gate_inp_shexp.weight"):
        data = fold(t.name, data[None, :])[0]   # the shared expert's gate is one row
        names.append(t.name)
    writer.add_tensor(t.name, data, raw_shape=list(reversed([int(d) for d in t.shape])))
widths = sorted(signs)
writer.add_uint32("prism.hadamard.version", 2)
writer.add_uint32("prism.hadamard.block_size", BLOCK)
writer.add_string("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard")
writer.add_string("prism.hadamard.axis", "input-last-dimension")
writer.add_string("prism.hadamard.sign_mode", "explicit")
writer.add_array("prism.hadamard.sign_widths", widths)
writer.add_array("prism.hadamard.sign_values", [int(s) for w in widths for s in signs[w]])
writer.add_array("prism.hadamard.weight_names", [n for n in names if n != "token_embd.weight"])
writer.add_array("prism.hadamard.inverse_weight_names", ["token_embd.weight"])
writer.add_bool("prism.hadamard.gdn_v_grouped", True)
writer.add_bool("prism.hadamard.tied_output", True)
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
print("folded", len(names), "matrices; widths", widths)
