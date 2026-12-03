# Redundant computation in quantized weights

Tool: `WeightRedundancy.java` (in the repo under `brainiac-experiments/.../experiments/compression/`, copy in this folder). It reads a GGUF directly and checks every weight matrix for work a product `y = W x` repeats or wastes, for any input. Per-model reports: `bonsai27b.md`, `bonsai2b.md`, `qwen7b-q4k.md`, `qwen35-2b-q8.md` (full per-tensor tables).

Run on the PC (CPU only): Bonsai 2.5 27B took 63 s, the others 8 to 26 s.

## Headline (share of per-token multiply-adds)

| check | Bonsai 2.5 27B (ternary) | Bonsai 2 2B (ternary) | Qwen2.5 7B Q4_K_M | Qwen3.5 2B Q8_0 |
|---|---|---|---|---|
| zero weights | 32.7% | 32.6% | 0.7% | 0.8% |
| dead output rows | 0 | ~0 | 0 | ~0 |
| rows equal to another up to scale/sign | 0 | 0.03% | 0.12% | 0.03% |
| rows with a near twin (abs cos >= 0.99) | ~0 | 0.03% | 0.68% | 0.01% |
| repeated blocks at the same inputs | ~0 | 0.03% | 0.12% | 0.03% |
| adds saved by shared sub-pattern lookups | 83% | 81% | 45% | 14% |
| same, for random levels (control) | 83% | 81% | 45% | 14% |
| bits/weight: stored vs entropy of patterns | 1.75 vs 1.585 | 1.75 vs 1.584 | 4.94 vs 4.26 | 8.5 vs 7.64 |

## What it means

1. **Whole rows or blocks that compute the same thing: essentially none.** Bonsai 27B has zero duplicate rows, zero dead rows, zero all-zero blocks, and only 4 rows (all in the output head) with a near twin. Same story as the earlier expert-sharing study.
2. **Sub-pattern reuse is large but generic.** In a ternary matrix, every run of 8 inputs can only hold 3^8 = 6561 level patterns (3280 up to sign), and a 17408-row matrix uses them many times over. Computing each pattern's partial sum once per input and letting rows look it up cuts adds by about 83% (best group size 8). This is the T-MAC / bitnet.cpp lookup-table trick. But the control with random levels gives exactly the same number, so it comes from the small alphabet, not from anything the model learned. It is still a real speed-up for CPU kernels and for prefill / batched compute.
3. **Bonsai's weights look statistically like pure noise.** Levels are -1/0/+1 at almost exactly 1/3 each (1.585 bits = log2 3), and neighbouring weights are independent. The reason is the Hadamard rotation PrismML folds into the matrices (`prism.hadamard.*`), which mixes every input into every weight. Any structure in the original basis is scrambled, so no weight-only scan will find exploitable duplicates there.
4. **Memory:** an ideal entropy coder would save only about 9% on Bonsai (1.75 to 1.585 bits/weight, mostly the packing and scale overhead). Since token generation on the 9070 XT is limited by memory bandwidth, not adds, this 9% is the ceiling for weight-only tricks there, and the lookup-table saving does not speed up single-token decode on the GPU.

## Leads worth a follow-up (Qwen2.5 7B)

- `blk.0` / `blk.1` `ffn_gate` (and `blk.1.ffn_up`): 3821 / 5655 / 3544 of 18944 rows have a near twin with abs cosine >= 0.99. Those gate pre-activations could be computed once and scaled. Not checked yet whether the matching up/down rows also pair up (needed to merge whole neurons), or how much error it adds on real activations.
- `output.weight`: 2311 identical rows, and `token_embd`: 2358 all-zero rows. These are unused vocabulary slots, so about 1.5% of the output head can be skipped by never computing logits for them.

## Not covered

Redundancy that depends on inputs (dead neurons after the activation, attention heads that barely matter, repeated tokens) needs real activations and is not visible from weights alone.
