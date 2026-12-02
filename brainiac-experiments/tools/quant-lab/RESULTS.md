# Fitting larger models: 2-bit and 3-bit trellis quantization

Test model: Qwen3.5 2B (Q8_0 source, PPL 12.34 on WikiText-2, c=512, 80 chunks, llama.cpp b12847 CPU).
The 8-bit embedding is kept in every run; bits per weight (bpw) below count the inner layers only.
llama.cpp references use the same importance matrix (imatrix) and the same q8_0 embedding.

## Result

| method | bpw | PPL |
|---|---|---|
| Q8_0 (reference) | 8.5 | 12.34 |
| **ours, 3-bit trellis** | **3.10** | **13.74** |
| llama.cpp Q3_K_M | ~3.98 | 13.58 |
| llama.cpp IQ3_XXS | ~3.37 | 14.54 |
| **ours, mixed 2/3-bit (first/last 3 blocks + ffn_down at 3 bits)** | **2.52** | **15.76** |
| **ours, 2-bit trellis** | **2.10** | **20.84** |
| llama.cpp IQ2_S | ~2.81 | 20.11 |
| llama.cpp IQ2_XS | ~2.77 | 20.94 |
| llama.cpp IQ2_XXS | ~2.57 | 28.38 |
| ours, 2-bit scalar (Lloyd) + same tricks | 2.06 | 45.02 |
| llama.cpp Q2_K, no imatrix | ~3.0 | 86.84 |

Same quality for about 22 to 25% fewer bits than llama.cpp's best formats. At 2.5 bpw we get 15.8 where llama.cpp's curve sits near 30.

## Qwen3-8B (official Q8_0 GGUF, 6.95 B inner weights)

wiki.test, context 512, 80 chunks; llama.cpp quants with an imatrix from the same calibration text.
Bits per weight count the inner `blk.*` matrices, scales included.

| method | bpw | PPL |
|---|---|---|
| Q8_0 baseline | 8.5 | 10.22 ± 0.22 |
| llama.cpp IQ2_XXS | 2.140 | 14.36 ± 0.30 |
| **trellis2** | 2.102 | **13.27 ± 0.30** |
| llama.cpp IQ2_S | 2.499 | 11.98 ± 0.25 |
| **mix** (trellis3 on blk 0-2, 33-35 and every ffn_down) | 2.484 | **11.74 ± 0.25** |
| llama.cpp IQ3_XXS | 3.080 | 10.65 ± 0.22 |
| **trellis3** | 3.098 | 10.88 ± 0.24 |
| llama.cpp Q3_K_M | 3.854 | 10.70 ± 0.23 |

At about 2 bits the trellis clearly beats IQ2_XXS; at 2.5 bits it ties or slightly beats IQ2_S; at
3 bits IQ3_XXS is as good or a little better. The lead is smaller than on the 2B. Encoding took
about 2.4 h per code file on a 16-core Ryzen (Python, numba).

## The tricks, and what each is worth

1. **Importance whitening** (new here): scale each input column by (mean x²)^(α/2), α = 0.5, from llama.cpp's imatrix, quantize, then divide back out. This turns the importance-weighted error into a plain one, so any quantizer becomes activation-aware. Output error -30 to -35% on real tensors. The inverse scale is one vector per matrix, applied to the input.
2. **Randomized Hadamard rotation** of the inputs: spreads outliers so weights look Gaussian. Needed for 3 and 4.
3. **Bitshift trellis coding** (QTIP idea): a 4096-state trellis, each weight costs 2 (or 3) bits, and the Viterbi search picks the sequence. It gets within ~0.5 dB of the Shannon bound on Gaussians (0.071 vs 0.0625 at 2 bits; the best scalar gets 0.117, an E8 lattice codebook 0.091). Decoding is a shift and a table lookup per weight, which suits a GPU shader.
4. **Mixed precision by sensitivity**: per extra bit, the first and last blocks and ffn_down help most, attention least.

Tried and not worth it: GPTQ error feedback in the rotated basis with a diagonal Hessian (no gain), E8 with entropy coding (worse than the fixed codebook), duplicate or near-duplicate weights (none exist, see the weight-redundancy scan).

## What fits in 16 GB (about 14 GB for weights, rest for KV cache and activations)

| bpw | dense parameters | quality on this test |
|---|---|---|
| 3.1 (ours) | ~36B | close to Q3_K_M |
| 2.5 (ours, mixed) | ~45B | between IQ3_XXS and IQ2_S |
| 2.1 (ours) | ~53B | like IQ2_S |
| 2.8 (llama.cpp IQ2_S) | ~40B | |

Larger models lose less at a given bpw than this 2B one, so these quality figures are conservative. Combined with MoE expert offloading to the 64 GB of RAM (see research/strata-large-model-inference.md), 2.1 to 2.5 bpw experts put 150 to 200B+ MoE models in reach.

## Next steps

1. A trellis decode kernel in Brainiac (Vulkan/HIP), so these files run natively and not via the Q8 stand-in.
2. Apply to a large model from a BF16 source (download needed), encoding on the PC (32 threads: about 13 min per billion weights at 2 bits).
3. A short fine-tune of the per-sequence scales against the original model's outputs (QuIP#/QTIP report big gains at 2 bits).

Code: `brainiac-experiments/tools/quant-lab/` on branch `claude/project-thread-m6wijc` (PR #234). Logs and files on the PC: `Brainiac-models-large/redundancy/bench/` (`ref/` for llama.cpp, `lab/` for ours).
