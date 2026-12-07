# Runtime and computational complexity

The rubric asks "What is the computational complexity?" without saying time or space, so this
covers both: the Big-O analysis from the code, and the actual runtimes measured on Unity.

Notation: **|V|** = vocabulary size (OPT: 50,272; Llama-3.1: 128,256), **T** = number of generated
tokens (200), **γ** = green-list fraction, **h** = context width used for the hash (LeftHash: h = 1),
**d** = model hidden size, **L** = number of layers, **n** = current sequence length.

---

## 1. Big-O analysis

### Generating with the watermark (per generated token)

What the code does (`watermark_processor.py`, `_get_greenlist_ids`):
1. Hash the previous h tokens into a seed: **O(h) = O(1)** for LeftHash.
2. Shuffle the whole vocabulary with that seed (`torch.randperm(|V|)`) and take the first γ|V|
   ids as the green list: **O(|V|)**.
3. Add δ to those γ|V| logits: **O(γ|V|) = O(|V|)**.

| | Time | Extra space |
|---|---|---|
| Watermark, per token | **O(\|V\|)** | **O(\|V\|)** (the permutation / green-list ids) |
| Watermark, whole text | **O(T · \|V\|)** | O(\|V\|) (reused every step) |

**Why it's essentially free:** the language model itself already does more than O(|V|) work at every
step. Its last layer alone (`lm_head`) multiplies a d-dimensional vector by a d × |V| matrix:
**O(d · |V|)**. The full forward pass is roughly O(L · (d² + n · d) + d · |V|).
- Llama-3.1-8B: about 8 billion multiply-adds per token for the model, against about 128 thousand
  operations for the watermark, so the watermark is roughly **1/60,000** of the work.
- OPT-1.3B: about 1.3 billion against about 50 thousand, roughly **1/25,000**.

The model's own softmax over the vocabulary is also O(|V|), so the watermark doesn't change the
order of the per-token cost; it just adds a small constant.

**Space:** the watermark needs no extra model and no extra weights, only the green-list ids for
the current step. Model memory is unchanged: OPT-1.3B in fp16 is about 2.6 GB; Llama-3.1-8B is about
16 GB in fp16, about 8–9 GB in 8-bit and about 5–6 GB in 4-bit.

### Detecting the watermark (one text of T tokens)

What the code does (`_score_ngrams_in_passage`, `_get_ngram_score_cached`, `_compute_z_score`):
1. For each distinct (previous token, token) pair, rebuild the green list from the previous token
   and check whether the token is in it: **O(|V|)** per pair. Repeated pairs are cached.
2. Count green tokens and compute `z = (green − γT) / sqrt(T γ (1 − γ))`: **O(T)**.

| | Time | Space |
|---|---|---|
| Detection | **O(T · \|V\|)** worst case (all pairs distinct) | O(\|V\| + T) |

**Key point:** detection **does not need the language model at all**, only the tokenizer and the
secret hash key. It runs on a CPU in milliseconds. That's a big practical advantage over detectors
such as DetectGPT, which run the language model many times per text.

(An implementation could make detection O(T): seed a hash per token and test membership directly
instead of shuffling the whole vocabulary. The authors shuffle the vocabulary because it gives an
exact green-list size of γ|V|.)

### Summary in one line

> Generation overhead O(|V|) per token, which is tiny next to the model's own O(d·|V|) output layer;
> detection O(T·|V|) with no language model needed; no extra memory beyond O(|V|).

---

## 2. Measured runtimes on Unity

### Phase 1: reproduction (OPT-1.3B, 500 samples per setting, T = 200)

Each job generates every prompt twice (with and without the watermark), then runs detection and
perplexity (oracle: OPT-2.7B). All 8 jobs ran **in parallel** on 2026-12-06.

| γ | δ | GPU | Time (generation + evaluation) |
|---|---|---|---|
| 0.25 | 1 | NVIDIA L40S | 16 min |
| 0.25 | 2 | Quadro RTX 8000 | 29 min |
| 0.25 | 5 | Quadro RTX 8000 | 27 min |
| 0.25 | 10 | H100 80GB | 9 min |
| 0.5 | 1 | H100 80GB | 10 min |
| 0.5 | 2 | A100 80GB | 17 min |
| 0.5 | 5 | A100 80GB | 17 min |
| 0.5 | 10 | H100 80GB | 9 min |
| **Total** | | | **about 2.2 GPU-hours, about 32 minutes wall-clock** |

The differences come from the GPU each job landed on (the older Quadro RTX 8000 was about 3× slower
than an H100), not from γ or δ: the watermark's cost doesn't depend on them.

### Phase 2: novelty (Llama-3.1-8B, 300 samples per precision)

Generation speed observed during the run (job 2782997), seconds per accepted sample:

| Precision | GPU | Speed |
|---|---|---|
| fp16 | A100 80GB | about 5 s/sample |
| 4-bit (NF4) | L40S | about 6 s/sample |
| 8-bit (LLM.int8) | L40S | about 11 s/sample |

8-bit is the slowest even though it is "between" fp16 and 4-bit in size: LLM.int8 splits every
matrix multiplication into an 8-bit part and a 16-bit part for outlier values, which adds overhead.
Quantization saves memory, not necessarily time.

Total time per job (generation of about 500 rows to get 300 usable ones, both translation attacks,
evaluation with perplexity), all three in parallel on 2026-12-06:

| Precision | GPU | Generation | Translation attacks (FR + DE) | Evaluation | Total |
|---|---|---|---|---|---|
| fp16 | A100 80GB | 27 min | 6 min | 8 min | 41 min |
| 8-bit | L40S | 51 min | 2 min | 6 min | 59 min |
| 4-bit | L40S | 41 min | 2 min | 6 min | 49 min |

About 2.5 GPU-hours in total, one hour wall-clock. The translation attack is cheap: small
MarianMT models translate about 340 texts each way in a minute or two.

Same experiment on Qwen3-8B-Base (job 2790534, 2026-12-06/07, all three in parallel):

| Precision | GPU | Generation | Translation attacks (FR + DE) | Evaluation | Total |
|---|---|---|---|---|---|
| fp16 | A40 48GB | 43 min | 4 min | 10 min | 56 min |
| 8-bit | L40S | 65 min | 2 min | 7 min | 74 min |
| 4-bit | L40S | 49 min | 2 min | 7 min | 59 min |

Qwen3-8B is a little slower than Llama-3.1-8B: it has more layers (36 vs 32) and a larger vocabulary
(151,936 vs 128,256 output logits per token), and the fp16 job landed on an A40, which is slower than
the A100 the Llama fp16 job got. The watermark's own cost grows only with the vocabulary, O(|V|).

---

## 3. Why the reproduction was so fast

- **The method is cheap by design** (section 1): almost all the time is ordinary text generation.
- **The model is small by today's standards**: OPT-1.3B is about 6× smaller than Llama-3.1-8B.
- **Parallel GPUs**: 8 jobs at once on Unity's A100/H100/L40S GPUs.
- **This project reproduces the paper's main experiment**, not every experiment in the paper and
  its follow-up (larger models, beam search, other lengths, paraphrasing attacks with large models
  and APIs), which together take far more compute.
- **Research time ≠ run time**: the authors' time went into the idea, the math (z-test, entropy
  bound), designing experiments and writing, not waiting for GPUs.
