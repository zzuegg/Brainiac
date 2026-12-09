# Writes model.gguf and logits.f32: a tiny random Qwen4 (transformers' Qwen4ExpForCausalLM:
# three gated delta net layers, then one indexed attention layer; four hyper-connection streams;
# n-gram embeddings on the second layer; 8 experts, 2 used, a shared expert), converted by
# llama.cpp's own convert_hf_to_gguf.py, and the float32 logits transformers gives for TOKENS.
# The indexer's budget covers every token, so its attention is dense; token 1 is the end of text,
# which resets the n-gram windows.
#   python make_qwen4.py <llama.cpp checkout> <out dir>
#
# model-q8.gguf, for the experts on a GPU (their widths a multiple of Q8_0's block), is the model
# written with the argument experts32 and then llama-quantize's: llama-quantize model.gguf
# model-q8.gguf q8_0
import os, sys, tempfile
import torch

LLAMA, OUT = sys.argv[1], sys.argv[2]
EXPERT_WIDTH = 32 if sys.argv[3:] == ["experts32"] else 16
sys.path[:0] = [LLAMA, os.path.join(LLAMA, "gguf-py")]
import gguf
from transformers import Qwen4ExpForCausalLM, Qwen4ExpTextConfig

TOKENS = [3, 17, 42, 5, 9, 60, 1, 33, 33, 12]
VOCAB = 64

torch.manual_seed(7)
cfg = Qwen4ExpTextConfig(vocab_size=VOCAB, hidden_size=32, num_hidden_layers=4,
    num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_conv_kernel_dim=4,
    linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
    moe_intermediate_size=EXPERT_WIDTH, shared_expert_intermediate_size=32, num_experts=8, num_experts_per_tok=2,
    layer_types=["linear_attention"] * 3 + ["indexed_attention"], tie_word_embeddings=False,
    rms_norm_eps=1e-6, max_position_embeddings=128, hidden_act="silu", output_gate_type="sigmoid",
    hc_count=4, hc_lowrank=8, ple_layer_ids=[2], ple_embed_dim=32, ple_conv_kernel_size=4, ngram_size=3,
    heads_per_ngram=2, ngram_vocab_size_base=50, make_ngram_vocab_size_divisible_by=8, seed=1234,
    split_ngram_parts=1, eos_token_id=1,
    indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=64, indexer_compress_ratio=4,
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                     "mrope_section": [1, 1, 0], "mrope_interleaved": True})
model = Qwen4ExpForCausalLM(cfg).float().eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        p.copy_(torch.randn_like(p) * (0.3 if p.dim() == 1 else 0.25))
    logits = model(torch.tensor([TOKENS])).logits[0].float().numpy()
logits.astype("<f4").tofile(os.path.join(OUT, "logits.f32"))

hf = tempfile.mkdtemp()
model.save_pretrained(hf, safe_serialization=True)

# the converter wants a tokenizer; this model has none, so give it a placeholder vocabulary
import conversion.qwen4exp as qwen4exp
def set_vocab(self):
    w = self.gguf_writer
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen4")
    w.add_token_list([f"<t{i}>" for i in range(VOCAB)])
    w.add_token_types([gguf.TokenType.NORMAL] * VOCAB)
    w.add_token_merges([])
qwen4exp.Qwen4ExpTextModel.set_vocab = set_vocab
sys.argv = ["convert", hf, "--no-mtp", "--outtype", "f32", "--outfile", os.path.join(OUT, "model.gguf")]
import convert_hf_to_gguf
convert_hf_to_gguf.main()
