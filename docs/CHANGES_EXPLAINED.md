# What I changed in the original code, and why

The authors' code is correct **for the setup it was written for**: 2022–2023 models (OPT, Llama-1/2),
2023 library versions, and 2023 Hugging Face datasets. Running it in December 2026 on a modern model,
modern GPUs and quantized weights broke several of those assumptions. This file explains every
problem I hit, why it happened, and what I changed.

Short answer to "why didn't the original code work?": **mostly because the world moved on
(new model, new GPUs, renamed datasets, newer packages), not because the authors made mistakes.**

---

## 0. How the pipeline works (so the fixes make sense)

Everything runs in three stages. Each stage reads and writes `.jsonl` files (one JSON row per sample).

```
generation_pipeline.py   ->  gen_table.jsonl            prompt, human ending, text without watermark,
                                                        text with watermark
(attack: translate_attack.py) -> gen_table_attacked.jsonl   adds the attacked (translated) version
evaluation_pipeline.py   ->  gen_table_w_metrics.jsonl  z-scores, green-token counts, perplexity
unity/summarize_runs.py  ->  one table: TPR, FPR, AUC, mean z, perplexity per run
```

- **Generation:** take a C4 news article, cut off its last 200 tokens, and let the model write
  them twice: once normally, once with the watermark (`WatermarkLogitsProcessor` adds δ to the
  green-list logits at every step).
- **Detection:** for each output, rebuild the green list at every position, count green tokens,
  compute `z = (green − γT) / sqrt(T γ (1 − γ))`. `z > 4` means "watermarked".
- **Perplexity:** a separate "oracle" model scores how natural each text is (lower = more fluent).

---

## 1. Installing the code in 2026 (Phase 1)

| Problem | Why it happened | Fix |
|---|---|---|
| `retriv==0.1.5` failed to install | It depends on `cyhunspell`, which must be compiled against the system `hunspell` C library. Unity doesn't have it, and I can't install system libraries on a shared cluster. | Installed `retriv` with `--no-deps` and import it only inside the optional retrieval metric (`utils/evaluation.py`), which this project doesn't use. |
| `simcse` failed to install | It pins `scipy<1.6`. That scipy version was released before Python 3.10 existed, so there is no build of it for Python 3.10. | Installed `simcse` with `--no-deps`; it works fine with the newer scipy. |
| `sentencepiece` missing | The P-SP metric needs it, but the authors' `requirements.txt` doesn't list it (it was probably already installed on their machines). | Added it to `unity/setup_env.sh`. |
| Dataset `c4` not found | Hugging Face removed the old `c4` loading script; the data now lives at `allenai/c4`. | Job scripts use `--dataset_name=allenai/c4`. Same data, new name. |

**Lesson:** research code pins exact package versions, and those versions slowly become
impossible to install. That is exactly why the rubric asks for every package version: my
`requirements-pinned.txt` lists all 152 packages I actually used.

---

## 2. Out of memory on a 24 GB GPU (Phase 1)

**What happened:** two of the first Phase 1 jobs crashed with `CUDA out of memory` on a Tesla M40
(24 GB).

**Why:** prompts are whole news articles minus the last 200 tokens, so some are 1,500+ tokens long.
With a batch of 16 prompts, the attention step needs memory roughly proportional to
`batch × length²`. The crash happened while allocating 6 GB for one attention softmax.

**Fix:** the Slurm script requests a GPU with at least 40 GB (`--constraint=vram40|vram48|vram80`).
No code change; the results are identical, just computed on a bigger GPU.

---

## 3. The original code assumes every "llama" model is Llama-1 or Llama-2 (Phase 2)

**Where:** `utils/generation.py` (`load_model`) and `utils/evaluation.py` (`load_tokenizer`,
`load_detector`, `load_oracle_model`).

**Original logic:**
```python
if "llama" in model_name:
    tokenizer = LlamaTokenizer.from_pretrained(model_name)   # SentencePiece tokenizer
    model.config.pad_token_id = tokenizer.pad_token_id = 0   # "unk"
    model.config.bos_token_id = 1
    model.config.eos_token_id = 2
```

**Why that was right in 2023:** Llama-1 and Llama-2 use a SentencePiece tokenizer with a
32,000-token vocabulary where id 0 = `<unk>`, 1 = `<s>` (start), 2 = `</s>` (end).

**Why it breaks Llama-3.1:** Llama-3 switched to a completely different tokenizer (a byte-level BPE
with 128,256 tokens). Its special tokens are `<|begin_of_text|>` = 128000 and
`<|end_of_text|>` = 128001. In Llama-3, ids 0, 1, 2 are ordinary characters (`!`, `"`, `#`).
So the old code would have:
- loaded the wrong tokenizer class (Llama-3 ships no SentencePiece model file), and
- told the model that "end of text" is the `#` character.

The check `"llama" in model_name` also matches `meta-llama/Meta-Llama-3.1-8B`, so Llama-3.1 would
always take the Llama-1/2 path.

**Fix:** two small helpers, `is_llama3()` and `is_legacy_llama()`. Only Llama-1/2 take the old path.
Llama-3 (and every other model) loads with `AutoTokenizer`, which reads the correct special tokens
from the model's own files. Llama-3 has **no padding token at all**, so I set
`pad_token = eos_token` (end of text). That is the standard approach, but it caused the next bug.

---

## 4. The attention-mask bug: why even the unwatermarked Llama text was garbage (Phase 2)

This was the most important bug. In the second Phase 2 test, every Llama-3.1 output was broken,
**including the text generated without a watermark**, for example:

```
'Figure\n</LetI, when,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,'
' the hype hasn't been, the hype hasn't been, the hype hasn't been, ...'
```

Because the *unwatermarked* text was also broken, the watermark was not the cause.

### Background: padding and the attention mask

The GPU generates for a **batch** of prompts at once (8 or 16). A batch must be a rectangle, but
prompts have different lengths, so shorter prompts are filled with **padding tokens**. For
generation, padding goes on the **left**, so every prompt ends at the same column, right where the
model starts writing:

```
prompt A:  [PAD][PAD][PAD] The   team  won   the   game  ->  model writes here
prompt B:   Butler said  the   hype  hasn't been  up    ->  model writes here
```

The **attention mask** is a second rectangle of 1s and 0s that tells the model which positions are
real text (1) and which are padding to ignore (0):

```
mask A:     0    0    0    1     1     1     1     1
mask B:     1    1    1    1     1     1     1     1
```

Without the mask, the model reads the padding as if it were part of the prompt.

### What the original code did

`utils/generation.py`, function `generate()`:
```python
input_ids = collate_batch(...)                 # padded token ids only
output = generate_with_watermark(input_ids=input_ids)   # no attention_mask passed
```
It never passes `attention_mask`. In that case Hugging Face tries to **guess** the mask:
"every token equal to the pad token is padding." That guess is only allowed when the pad token is
different from the end-of-text token, because otherwise a real end-of-text token would be mistaken
for padding.

### Why it worked for OPT but not for Llama-3.1

| | pad token id | end-of-text id | Can Hugging Face guess the mask? |
|---|---|---|---|
| OPT-1.3B (Phase 1) | 1 | 2 | **Yes**: pad ≠ eos, so it marks every `1` as padding. Correct result. |
| Llama-3.1 (Phase 2) | 128001 (we set pad = eos) | 128001 | **No**: pad = eos, so it gives up and assumes **everything is real text**. |

So with Llama-3.1, the model treated the left padding (a run of "end of text" tokens) as part of
the prompt. Shorter prompts got more padding and more confusion, and the model produced fragments,
repetition and junk. The same wrong mask also shifts each token's *position number* (which the model
computes from the mask), adding more confusion.

**So yes: the bug appears because of the different model.** The authors only ran models where the
guess works (OPT, Llama-1/2 with `pad = unk = 0`), so they never needed to pass the mask.

### Fix

`collate_batch()` now also returns the attention mask, and `generate()` passes it to both
`model.generate(...)` calls. For OPT this mask is exactly the one Hugging Face was already guessing,
so **Phase 1 results are unchanged**; for Llama-3.1 it is now correct.

---

## 4b. Out of memory on long articles with Llama-3.1 (Phase 2)

**What happened:** the first full Phase 2 run crashed in all three precisions after about 45 of 300
samples: `CUDA out of memory. Tried to allocate 20.04 GiB`, inside `lm_head` (the last layer, which
turns the model's hidden state into a score for every word in the vocabulary).

**Why:** before writing the first new token, the model processes the whole prompt at once and
computes a score for **every vocabulary word at every prompt position**. That tensor is
`batch × prompt length × vocabulary × 2 bytes`. Llama-3's vocabulary is 128,256 words (OPT's is
about 50,000), so a batch of 8 prompts of ~10,000 tokens needs about 20 GB for this one step.

The original code doesn't cut long articles. It **skips** any sample where
`prompt + 200 new tokens` is longer than the model's maximum input length:
- OPT's maximum is 2,048 tokens, so in Phase 1 long articles were simply skipped.
- Llama-3.1's maximum is 131,072 tokens, so nothing was skipped and very long articles got in.

**So this is also a "different model" problem:** a much longer context window and a much bigger
vocabulary.

**Fix:** a new option `--max_input_len` in `generation_pipeline.py` (default: the model's own limit,
the original behavior). The Phase 2 script sets `--max_input_len=2048`, so Llama sees prompts of the
same lengths as OPT did in Phase 1 and in the paper. That also keeps the comparison fair.

---

## 5. Perplexity was only implemented for OPT (Phase 2)

**Where:** `utils/evaluation.py`, `get_unpool_fn()`.

**What it does:** to get one perplexity per sample (instead of one average for the whole batch),
the code computes the loss per example. The authors only registered this function for OPT and raise
`NotImplementedError` for anything else.

**Why it's safe to reuse:** the function only uses the model's output scores (logits), the target
tokens and the vocabulary size. Nothing in it is specific to OPT. I registered it for Llama models
too. I also gave the oracle model the same Llama-3 tokenizer handling as in section 3.

---

## 6. Adding quantization (the novelty)

**Where:** `generation_pipeline.py` (new flag `--quantization {none,8bit,4bit}`) and
`utils/generation.py` (`quantization_config()`, `load_model`).

**What quantization is:** a normal model stores each weight as a 16-bit number (fp16). Quantization
stores weights with fewer bits so the model fits on smaller GPUs:
- **8-bit (LLM.int8):** weights in 8-bit integers; the few "outlier" values that matter most stay
  in 16-bit.
- **4-bit (NF4):** weights in 4 bits using a number format designed for neural-network weights
  (the format QLoRA introduced); calculations still happen in fp16.

**Why the watermark still gets applied:** the watermark is a *logits processor*. It runs **after**
the model computes its next-token scores and just adds δ to green tokens. It doesn't care how the
model's weights are stored. What can change is the model's scores themselves: if quantization makes
the model more or less confident (lower or higher entropy), the watermark gets weaker or stronger,
because the paper shows the watermark is weakest when the model has little choice. Measuring that
is the experiment.

---

## 7. 8-bit crashed on H100 GPUs (Phase 2)

**Error:** `Exception: cublasLt ran into an error!` inside `bitsandbytes` (`F.igemmlt`).

**Why:** `bitsandbytes` 0.44 ran 8-bit matrix multiplication through an older NVIDIA cuBLASLt code
path that rearranges matrices into special memory layouts made for older GPU generations
(Turing/Ampere). H100s (Hopper) don't support that path, so the call fails. Version 0.45 rewrote
the int8 multiplication without those special layouts.

**Fix:** upgraded to `bitsandbytes==0.45.5` (updated in `requirements-pinned.txt`).

---

## 8. Round-trip translation attack (my new code, `unity/translate_attack.py`)

**What it does:** takes every watermarked text, translates it English → French → English (and
English → German → English) with small open translation models (Helsinki-NLP OPUS-MT, MarianMT),
then sends it back through the same detector.

**Why it should hurt the watermark:** the watermark lives in *which exact tokens* were chosen.
Translation keeps the meaning but a different model picks almost every word again, and that model
knows nothing about the green lists.

**Two bugs I fixed in my own script:**
1. **Regex error** (`look-behind requires fixed-width pattern`). I split text into sentences after
   `. ! ?` optionally followed by a closing quote. Python's `re` only allows look-behinds of a fixed
   length, and "punctuation with optional quote" can be 1 or 2 characters. Fix: two separate
   fixed-length look-behinds joined with "or".
2. **Translator loops** (`small small small ...`). On strange input, MarianMT can repeat a word
   until it hits its 512-token limit. Fix: cap each translation at about twice the input length.

**Why translate sentence by sentence:** MarianMT is trained on single sentences and accepts at most
512 tokens. Whole paragraphs translate worse and can get cut off.

---

## Summary table

| # | Problem | Root cause | Caused by "different model"? |
|---|---|---|---|
| 1 | Install failures | Old pinned packages, renamed dataset | No: time / library changes |
| 2 | Out of memory | Long prompts × batch 16 on a 24 GB GPU | No: hardware |
| 3 | Wrong tokenizer and special tokens | Code assumes all Llamas are Llama-1/2 | **Yes** (Llama-3) |
| 4 | Garbage generations | No attention mask; guessing fails when pad = eos | **Yes** (Llama-3 has no pad token) |
| 4b | Out of memory on long articles | Input filter used the model's max length: 2,048 for OPT but 131,072 for Llama-3.1; plus a 128k vocabulary | **Yes** |
| 5 | Perplexity not implemented | Per-sample loss registered only for OPT | **Yes** |
| 6 | Quantization | Not in the original code | New feature (novelty) |
| 7 | 8-bit crash | bitsandbytes 0.44 int8 path not supported on H100 | No: new GPU generation |
| 8 | Translation script bugs | My own code | No |
