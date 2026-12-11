# LLM Watermark: Reproduction + Quantization and Translation Robustness

CSC 592 (Large Language Models), University of Rhode Island, final project.
Author: Aashish Pant

This repository reproduces the main results of

> **A Watermark for Large Language Models**
> John Kirchenbauer, Jonas Geiping, Yuxin Wen, Jonathan Katz, Ian Miers, Tom Goldstein. ICML 2023.
> Paper: https://arxiv.org/abs/2301.10226 · Original code: https://github.com/jwkirchenbauer/lm-watermarking

and adds new experiments: **does the watermark survive when the model is quantized (8-bit /
4-bit), and when the text is round-trip translated?** (Section 5), and **our own change to the
method: a context-free green list, used to measure the paper's robustness-vs-security trade-off
in the hash context width** (Section 6).

All original code is by the paper's authors (Apache-2.0, see `LICENSE.md`). Their original README
is kept as [`README_ORIGINAL.md`](README_ORIGINAL.md). My changes: Unity cluster scripts (`unity/`),
comments explaining the watermark code, a fix for the C4 dataset name, pinned package versions,
and the novelty experiments.

---

## 1. What the paper does (short version)

While the model generates text, the watermark secretly prefers a random half (or quarter) of the
vocabulary at each step, the **green list**. The green list is chosen by hashing the previous
token, so it changes at every position. The model's logits for green tokens get a small boost
**δ** before sampling.

To detect the watermark, you only need the text, the tokenizer, and the hash key. Rebuild each
green list, count green tokens, and run a z-test. Human text has about γ·T green tokens by chance;
watermarked text has many more.

```
z = (green_count − γ·T) / sqrt(T · γ · (1 − γ))        z > 4  →  watermarked
```

The fully commented implementation is in
[`watermark_reliability_release/watermark_processor.py`](watermark_reliability_release/watermark_processor.py).

## 2. Hardware and software

| | |
|---|---|
| Cluster | Unity HPC (UMass / URI), Slurm |
| GPU | Phase 1 (OPT-1.3B): any NVIDIA GPU with ≥ 16 GB. Phases 2 and 3 (8B models at fp16): about 40 GB or more; I used 48 GB and 80 GB cards (L40S, A100, H100) |
| Python | 3.10.14 |
| PyTorch | 2.4.1 (CUDA 12.1 wheels) |
| Transformers | 4.44.2 |
| Datasets | 2.21.0 |
| All packages, exact versions | [`requirements-pinned.txt`](requirements-pinned.txt) |

## 3. Setup (step by step)

**3.1 Get the code onto Unity**
```bash
ssh <your-username>@unity.rc.umass.edu
git clone https://github.com/Aashish-32/lm-watermarking-csc592.git ~/lm-watermarking
cd ~/lm-watermarking
```

**3.2 Create the environment (one time, ~15 min)**
```bash
bash unity/setup_env.sh 2>&1 | tee unity/setup.log
```
This creates a Python 3.10 virtual environment in `/work/pi_csc592_uri_edu/$USER/venvs/wm`, installs
all packages, and writes `requirements-pinned.txt`.
If you're not in the CSC 592 group, change `WORK=` at the top of the script to your own `/work` folder.

To install from the exact pinned versions instead (152 packages):
```bash
module load python/3.10.14
python -m venv /path/to/venv && source /path/to/venv/bin/activate
pip install --no-deps -r requirements-pinned.txt
```
`--no-deps` is needed because two old packages declare dependencies that can't be installed on
Python 3.10 (see "Install problems and fixes" below). Every package actually needed is already
listed in the file.

**Install problems and fixes** (the authors' `requirements.txt` does not install cleanly in 2026):

| Problem | Fix |
|---|---|
| `retriv==0.1.5` needs `cyhunspell`, which won't compile without the system hunspell library | install `retriv` with `--no-deps`; import it only when the optional retrieval metric is used (`utils/evaluation.py`) |
| `simcse` pins `scipy<1.6`, which has no Python 3.10 build | install `simcse` with `--no-deps`; it works with scipy 1.15 |
| `sentencepiece` is used by the P-SP metric but not listed | added to `setup_env.sh` |
| Hugging Face dataset `c4` was removed | use `allenai/c4` |

**3.3 Hugging Face access**
OPT models (Phase 1) are public. Llama-3.1 (Phase 2) is gated: accept the license at
https://huggingface.co/meta-llama/Llama-3.1-8B, then put your token in `~/.hf_token`
(the job scripts read it from there).

## 4. Reproducing the paper (Phase 1)

**Settings (same as the paper):**

| Setting | Value |
|---|---|
| Model | `facebook/opt-1.3b` |
| Prompts | C4 `realnewslike` news articles; last 200 tokens removed, the model writes them |
| Generated length T | 200 tokens |
| Samples N | 500 per setting |
| Decoding | multinomial sampling, temperature 0.7 |
| Watermark | LeftHash (previous token seeds the green list) |
| γ (green fraction) | 0.25, 0.5 |
| δ (logit boost) | 1, 2, 5, 10 |
| Perplexity oracle | `facebook/opt-2.7b` |
| Detection threshold | z = 4 |

**Quick test first (10 samples, one setting, a few minutes):**
```bash
cd ~/lm-watermarking
mkdir -p logs
sbatch --export=ALL,N=10 --array=1 -t 00:45:00 unity/phase1_reproduce.sbatch
```

**Full run (8 GPU jobs, one per γ/δ pair):**
```bash
sbatch unity/phase1_reproduce.sbatch
squeue --me                       # watch progress
tail -f logs/phase1_<jobid>_0.out # follow one job
```

Each job runs two steps:
1. `generation_pipeline.py`: generates 500 rows of (prompt, human completion, unwatermarked
   output, watermarked output)
2. `evaluation_pipeline.py`: computes z-scores, ROC/AUC, and perplexity

Results land in `/work/pi_csc592_uri_edu/$USER/runs/phase1/<run_name>_eval/`.

**Quick test result** (γ = 0.25, δ = 2, 13 rows, NVIDIA A100-SXM4-80GB, 2 min 24 s total):

| Text | mean z-score (min – max) | mean perplexity |
|---|---|---|
| Human (C4 original ending) | −0.12 (−2.09 – 1.84) | 10.46 |
| Model, no watermark | −0.64 (−2.58 – 2.01) | 5.11 |
| Model, watermarked | **11.29** (6.22 – 19.85) | 6.08 |

Every watermarked sample is above the z = 4 threshold and no unwatermarked sample is, with a
small perplexity cost, as in the paper. (Only 13 rows, so this just confirms the pipeline works.)

**Full results** (job 2757997, 8 GPU jobs, 10–17 min each on L40S / RTX 8000 / A100 / H100).
Rows kept: generated length 200 ± 25 tokens for both outputs (524–549 rows per setting).
Detection threshold z = 4. AUC compares watermarked vs. unwatermarked model text.
Perplexity is measured by OPT-2.7B; human text (the real C4 ending) averages about 10.8.

| γ | δ | mean z (watermarked) | TPR (z > 4) | FPR (z > 4) | AUC | PPL no watermark | PPL watermarked |
|---|---|---|---|---|---|---|---|
| 0.25 | 1 | 4.71 | 0.670 | 0.002 | 0.990 | 5.07 | 5.48 |
| 0.25 | 2 | 10.40 | 0.987 | 0.000 | 0.997 | 5.20 | 6.57 |
| 0.25 | 5 | 20.57 | 0.998 | 0.002 | 1.000 | 5.18 | 12.15 |
| 0.25 | 10 | 23.95 | 0.998 | 0.002 | 0.999 | 4.97 | 18.78 |
| 0.5 | 1 | 4.41 | 0.636 | 0.002 | 0.990 | 5.17 | 5.54 |
| 0.5 | 2 | 7.97 | 0.979 | 0.004 | 0.999 | 5.07 | 6.33 |
| 0.5 | 5 | 12.37 | 1.000 | 0.000 | 1.000 | 5.14 | 9.17 |
| 0.5 | 10 | 13.97 | 1.000 | 0.000 | 1.000 | 5.13 | 11.45 |

What this shows (the same trends as the paper):
- **Bigger δ → stronger watermark but worse text.** δ = 1 catches only about two thirds of
  watermarked texts; δ = 2 already catches about 98% while perplexity rises only from about 5.1
  to 6.5; δ = 10 is detected perfectly but perplexity more than triples.
- **False positives stay near zero** (at most 2 of about 530 unwatermarked texts), matching the
  theory: z > 4 has a one-sided false-positive rate of about 3 in 100,000 for independent tokens.
- **Smaller γ gives bigger z-scores** for the same δ, because the boost is concentrated on fewer
  tokens, so each green token is stronger evidence.

Make the table yourself: `python unity/summarize_runs.py /work/pi_csc592_uri_edu/$USER/runs/phase1`
(also saved as `results/phase1_summary.csv`).

## 5. Novelty: quantization and round-trip translation (Phase 2)

The paper tested 2022-era OPT models in full precision, on clean text. In 2026 most people run
open models **quantized** (8-bit or 4-bit) to fit consumer GPUs, and the easiest way to hide
AI-written text is to **reword it automatically**. Phase 2 tests both on a modern model.

**Questions**
1. Does the watermark still work when the model generating the text is quantized to 8-bit or
   4-bit? The watermark is added to the logits *after* the model runs, so it should still be
   applied. But quantization changes the model's next-token distribution (and its entropy), and
   the paper shows the watermark is weaker in low-entropy text.
2. Does the watermark survive **round-trip translation** (English → French → English and
   English → German → English)? Translation keeps the meaning but re-chooses nearly every token
   with a different model that knows nothing about the green lists.

**Setup**

| Setting | Value |
|---|---|
| Model | `meta-llama/Meta-Llama-3.1-8B` (base model, gated: needs an accepted license + token); repeated on `Qwen/Qwen3-8B-Base` in part (c) |
| Precision | fp16, 8-bit (LLM.int8), 4-bit (NF4), via bitsandbytes 0.45.5 |
| Watermark | LeftHash, γ = 0.25, δ = 2 (the paper's main setting) |
| Prompts / length | C4 `realnewslike`, T = 200, sampling temperature 0.7, N = 300 per precision |
| Translation attack | `Helsinki-NLP/opus-mt-en-fr` + `opus-mt-fr-en`, and `opus-mt-en-de` + `opus-mt-de-en`; greedy decoding, translated sentence by sentence |
| Text quality | perplexity under fp16 Llama-3.1-8B |

**Run**
```bash
cd ~/lm-watermarking
sbatch --export=ALL,N=8 --array=0 -t 00:45:00 unity/phase2_novelty.sbatch   # quick test
sbatch unity/phase2_novelty.sbatch                                          # full run (3 GPU jobs)
python unity/summarize_runs.py /work/pi_csc592_uri_edu/$USER/runs/phase2
```

Same experiment on Qwen3-8B-Base (part (c) below). Qwen3 needs `transformers` 4.51 or newer, so it
runs in a copy of the environment with only that package upgraded; the main `wm` environment is
left exactly as listed in `requirements-pinned.txt`:
```bash
W=/work/pi_csc592_uri_edu/$USER
cp -a $W/venvs/wm $W/venvs/wm-qwen
grep -rlI "/venvs/wm" $W/venvs/wm-qwen/bin | xargs sed -i 's#/venvs/wm\b#/venvs/wm-qwen#g'   # fix paths in activate + shebangs
source $W/venvs/wm-qwen/bin/activate
pip install transformers==4.51.3        # pulls tokenizers 0.21.4, huggingface-hub 0.36.2
# Unity already has the weights in /datasets/ai/qwen3; link them instead of downloading 16 GB
ln -s /datasets/ai/qwen3/hub/models--Qwen--Qwen3-8B-Base $W/hf_cache/hub/
sbatch --export=ALL,MODEL=Qwen/Qwen3-8B-Base,TAG=qwen3-8b,VENV=wm-qwen unity/phase2_novelty.sbatch
```

Prompts are limited to 2,048 tokens (`--max_input_len=2048`), the same limit OPT had in Phase 1.

**Results** (job 2782997; 337–345 rows per precision with generated length 200 ± 25 tokens;
detection threshold z = 4; perplexity scored by fp16 Llama-3.1-8B; full table in
`results/phase2_summary.csv`)

*(a) Quantization: clean (not attacked) text*

| Precision | mean z (watermarked) | TPR (z > 4) | FPR (z > 4) | AUC | PPL no watermark | PPL watermarked | mean spike entropy | Run time |
|---|---|---|---|---|---|---|---|---|
| fp16 | 10.83 | 0.988 | 0.000 | 1.000 | 4.14 | 5.30 | 0.679 | 41 min (A100) |
| 8-bit (LLM.int8) | 10.78 | 0.997 | 0.003 | 1.000 | 4.25 | 5.37 | 0.680 | 59 min (L40S) |
| 4-bit (NF4) | 10.83 | 0.985 | 0.000 | 0.998 | 4.55 | 5.66 | 0.684 | 49 min (L40S) |

*(b) Round-trip translation attack on the watermarked text*

| Precision | Pivot | mean z after attack | TPR after attack (z > 4) | AUC after attack | word pairs kept |
|---|---|---|---|---|---|
| fp16 | French | 5.82 | 0.841 | 0.994 | 59% |
| fp16 | German | 5.93 | 0.853 | 0.989 | 60% |
| 8-bit | French | 5.89 | 0.846 | 0.989 | 59% |
| 8-bit | German | 5.97 | 0.872 | 0.994 | 60% |
| 4-bit | French | 6.07 | 0.861 | 0.987 | 59% |
| 4-bit | German | 5.99 | 0.866 | 0.993 | 59% |

"Word pairs kept" = share of (previous token, token) pairs in the translated text that also appear in
the original watermarked text, measured with the Llama-3.1 tokenizer.

**What the results show**

1. **Quantization does not weaken the watermark.** Mean z (about 10.8), detection rate (98.5–99.7%)
   and false-positive rate (at most 1 in 345) are the same for fp16, 8-bit and 4-bit. The reason is
   visible in the spike entropy column: quantization barely changes how uncertain the model is about
   the next token (0.679 → 0.684), and the paper's analysis says watermark strength depends on that
   entropy. The watermark itself runs on the logits *after* the model, so how the weights are stored
   doesn't matter to it.
2. **Quantization costs text quality, not watermark strength.** Perplexity rises a little with fewer
   bits (4.14 → 4.25 → 4.55 without watermark), while the extra perplexity caused by the watermark
   stays about the same (+1.1 to +1.2) at every precision.
3. **Modern model, same behavior.** Llama-3.1-8B at γ = 0.25, δ = 2 gives almost the same mean z and
   detection rate as OPT-1.3B in Phase 1 (10.4, 98.7%), so the paper's results carry over to a 2024
   model.
4. **Round-trip translation weakens but does not remove the watermark.** Mean z falls from about 10.8
   to about 6, and 13–16% of watermarked texts now fall below the z = 4 threshold. But AUC stays at
   about 0.99, so a lower threshold would still separate watermarked from normal text well. French
   and German give the same result.
5. **Why translation only halves z:** the green list is decided by (previous token, token) pairs.
   Translation back to English keeps about 60% of those pairs (names, numbers, common phrases), and
   only the new pairs are random (green with probability γ = 0.25). A simple estimate (keep 60% of
   watermarked pairs at their green rate, replace 40% with random ones) predicts z ≈ 6.5, close to
   the measured 5.8–6.1. A stronger attack would have to change more word pairs, for example a full
   paraphrase, which the authors study in their follow-up paper.

*(c) Second model: Qwen3-8B-Base* (job 2790534; same settings, perplexity scored by fp16 Qwen3-8B)

To check that (a) and (b) are not specific to Llama, the whole experiment was repeated on
`Qwen/Qwen3-8B-Base` (Alibaba, 2025): same size (8B), a different model family and training data, and a
bigger vocabulary (151,669 tokens vs 128,256, so a different green list for every word).

| Precision | mean z | TPR (z > 4) | FPR (z > 4) | AUC | PPL no WM → WM | spike entropy | z after FR | TPR after FR | z after DE | TPR after DE | Run time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 10.75 | 0.991 | 0.000 | 1.000 | 4.47 → 5.43 | 0.684 | 5.76 | 0.850 | 7.18* | 0.859 | 56 min (A40) |
| 8-bit | 11.08 | 0.985 | 0.003 | 0.997 | 4.49 → 5.63 | 0.686 | 5.88 | 0.834 | 7.27* | 0.885 | 74 min (L40S) |
| 4-bit | 10.93 | 0.994 | 0.003 | 0.999 | 4.78 → 6.17 | 0.690 | 5.84 | 0.845 | 7.24* | 0.848 | 59 min (L40S) |

(336–341 rows per precision. Perplexities are scored by different oracle models for Llama and Qwen,
so compare them within a model, not across models.)

6. **Same result on a second model family.** Qwen3 gives the same picture as Llama-3.1: z about
   10.8–11.1 and 98.5–99.4% detection at every precision, spike entropy almost unchanged
   (0.684 → 0.690), perplexity rising only with fewer bits, and translation cutting z to about 6
   with AUC still about 0.98–0.99. The findings in (a) and (b) are not a Llama quirk.
7. **\*The higher z after German translation is an artifact of the translator, not a stronger
   watermark.** For 19% of Qwen texts the German→English MarianMT model got stuck repeating a phrase
   (more than 10% repeated 4-word sequences; 12–15% in the other runs). The detector counts each repeat
   of a green word pair again, which pushes z up. Without those looping texts, mean z after German
   translation is 5.9, the same as French (5.7) and as Llama (5.9). The share of word pairs kept is
   also the same for both pivots (61–63% for Qwen; 61–62% for Llama measured the same way). The
   authors' detector has an option to score each word pair only once (`ignore_repeated_ngrams`).
   Phase 3 re-scored every run with it and confirms that it removes this effect (Section 6(b)).

**Limitations:** one watermark setting (γ = 0.25, δ = 2), one model size (8B, two model families),
about 340 samples per precision, and each perplexity oracle is the same model as the generator in
fp16, which may slightly favor fp16 text.

## 6. Our own change: how wide should the hash context be? (Phase 3)

**Idea.** The green list at each position is seeded by the previous *h* tokens (the paper's
default is h = 1). Section 5 of the paper argues there is a trade-off: a **small h is more
robust** (an edit changes few green lists), a **large h is more secure** (the lists can't be
learned by counting which tokens follow which). The paper never measures this trade-off, and
never against a translation attack. Phase 2 showed that translation keeps only about 60% of word
pairs, so the context width should matter a lot. Phase 3 changes h and measures both sides.

**What we changed in the code**

- **New context-free scheme, `--seeding_scheme=unigram` (h = 0).** The green list ignores the
  previous tokens: one fixed list for the whole text (the same idea as the Unigram-Watermark of
  Zhao et al., 2023). Added `fixed_prf` and the `unigram` scheme to
  [`alternative_prf_schemes.py`](watermark_reliability_release/alternative_prf_schemes.py).
- **Slicing fix in `watermark_processor.py`.** The original `input_ids[-h:]` returns the *whole
  sequence* when h = 0 (because `-0 == 0`), so a context-free scheme was impossible.
- **New security test, [`unity/green_list_recovery.py`](unity/green_list_recovery.py).** An attacker
  with 250 watermarked texts and their own unwatermarked model guesses "green" for every
  (context, token) that appears more often in watermarked text. We then score the guesses on
  held-out watermarked texts.
- **New prediction check, [`unity/ngram_survival.py`](unity/ngram_survival.py).** It measures how
  many (h+1)-grams survive translation and predicts the attacked z as z_clean × survival.
- **Selfhash stopping rule.** Selfhash (the paper's Algorithm 3) now uses the paper's stopping
  rule (`tail_rule="fixed_score"`) instead of always testing 41 candidates. Even so, it is very
  slow with this code, so it runs with a smaller N.
- **Repeat-aware re-scoring.** All Phase 2 runs were re-scored with the authors' repeat-aware
  detection (`--ignore_repeated_ngrams=True`, counting each n-gram once). This checks the German
  looping artifact from 5(c).

Job script: [`unity/phase3_context.sbatch`](unity/phase3_context.sbatch) (jobs 3004498, 3007627,
3007628, 3067027, 3067028). Setup as in Phase 2: Llama-3.1-8B fp16, γ = 0.25, δ = 2, T = 200,
C4 news, about 340 rows per scheme.

**Run**

Each array task is one seeding scheme. It generates the text, runs both round-trip translations,
scores them, and then runs the attacker. Task 2 doesn't generate anything; it re-scores the Phase 2
runs with repeat-aware detection.

| Task | Scheme | h |
|---|---|---|
| 0 | `unigram` (my new option) | 0 |
| 1 | `selfhash` (Algorithm 3) | 4 |
| 2 | re-score Phase 2 with `--ignore_repeated_ngrams=True` | 1 |
| 3 | `ff-additive_prf-4-False-15485863` (plain window) | 4 |
| 4, 5 | `ff-additive_prf-2-…`, `ff-additive_prf-3-…` (plain window) | 2, 3 |
| 6, 7 | `ff-anchored_minhash_prf-2-…`, `ff-anchored_minhash_prf-3-…` (self-hash) | 2, 3 |

```bash
cd ~/lm-watermarking
sbatch --export=ALL,N=8 --array=0 -t 01:00:00 unity/phase3_context.sbatch   # quick test
sbatch --array=0,2,3,4,5 unity/phase3_context.sbatch                       # unigram, re-score, plain windows
sbatch --array=1,6,7 --export=ALL,N=60 unity/phase3_context.sbatch         # self-hash (slow), fewer texts
python unity/summarize_runs.py /work/pi_csc592_uri_edu/$USER/runs/phase3
python unity/ngram_survival.py <run>_rtt_fr_eval <h> <run>_rtt_de_eval <h>  # survival and predicted z
```
The attacker results go to `runs/phase3/recovery_<scheme>.json`. Self-hash is slow with this code
(about 7 hours for 60 texts), which is why it runs with N = 60.

**(a) Robustness vs security**

| Context width h | Scheme | mean z | TPR | FPR | PPL no WM → WM | z after FR / DE | TPR after FR / DE | AUC after FR / DE | (h+1)-grams surviving | attacker finds green tokens (precision) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `unigram` (new) | 10.17 | 0.991 | 0.006 | 4.12 → **5.11** | **7.88 / 7.55** | **0.944 / 0.942** | 0.991 / 0.988 | 84% | **78%** (94%) |
| 1 | `lefthash` (paper default, Phase 2) | 10.83 | 0.988 | 0.000 | 4.13 → 5.30 | 5.82 / 5.93 | 0.841 / 0.853 | 0.994 / 0.989 | 61% | 31% (88%) |
| 4 | `ff-additive_prf-4` (paper's "naive" window) | 10.05 | 0.991 | 0.000 | 4.19 → 5.66 | **2.82 / 2.87** | **0.179 / 0.213** | 0.946 / 0.952 | 30% | **≈ 0%** |
| 4 | `selfhash` (paper's Algorithm 3, 67 rows) | 7.00 | 0.910 | 0.000 | 4.30 → 3.75 | **3.31 / 3.36** | 0.343 / 0.343 | 0.945 / 0.945 | 31% | ≈ 0% |

1. **The paper's trade-off is real and large under translation.**
   - h = 0 keeps 94% detection after a round trip.
   - h = 1 keeps 84–85%.
   - The naive h = 4 window drops to about 20%. This is the "attack amplification" the paper
     warns about: one changed word re-randomizes the next 4 green lists.
2. **The other side of the trade-off is just as large.**
   - With h = 0, an attacker who only counts word frequencies in 250 watermarked texts can point at
     78% of the green tokens in new text, and 94% of the tokens they point at really are green. They
     would know which words to replace to remove the watermark.
   - With h = 1 they find 31%.
   - With h = 4 they find almost none: 39k distinct 5-grams, almost none seen 3 times.
3. **A one-line model predicts the attacked z:** z_attacked ≈ z_clean × (share of (h+1)-grams
   that survive the translation).

   | h | survival | predicted z | measured z |
   |---|---|---|---|
   | 0 | 84% | 8.6 | 7.7 |
   | 1 | 61% | 6.5 | 5.9 |
   | 4 | 30% | 3.1 | 2.9 |

   It overestimates by about 10% because a set-membership check counts a surviving n-gram even when
   it moved.
4. **h = 0 needs care with the z-test.** With one fixed list, a common token like "the" is green
   (or red) in every position, so tokens are no longer independent.
   - With standard counting, unwatermarked text has mean z = −0.49 instead of 0, and 2 of 342
     unwatermarked texts were flagged (FPR 0.6%).
   - Repeat-aware counting fixes this (mean z −0.13, FPR 0) but loses power: clean z 5.9, TPR 0.93;
     after translation, TPR 0.60–0.64.
   - This is why the authors chose h ≥ 1.
5. **h = 0 had the lowest perplexity cost** (5.11 vs 5.30 for h = 1 and 5.66 for h = 4, same oracle).
6. **Algorithm 3 (selfhash) softens the amplification, but does not remove it.** Small run (67 rows),
   so read it as a trend.
   - It keeps 47% of its clean z after translation (7.0 → 3.3), against 28% for the naive h = 4
     window (10.1 → 2.9). The n-gram model predicts only 2.2–2.3 for it: because selfhash takes the
     *minimum* hash over the window, a 5-gram does not have to survive whole for its green list to
     stay the same.
   - Its security matches the naive window: the attacker (trained on 160 texts, not 250) finds almost no green tokens
     (21k distinct keys, recall < 0.1%).
   - Its clean z (7.0) and TPR (0.91) are lower, and its PPL is *below* unwatermarked text. The
     paper's stopping rule takes the first green token among the top-ranked candidates, so generation
     leans toward the most likely token (close to greedy) and pushes fewer green tokens in.
   - It costs a lot of time with this code: about 7 hours of generation for 67 rows, against about
     1 hour for 340 rows with the naive window.

**(b) Repeat-aware detection removes the German looping artifact.** We re-scored all six Phase 2
runs, counting each word pair once (`_uniq` rows in
[`results/phase3_summary.csv`](results/phase3_summary.csv)).
- Qwen3 via German falls from z 7.2 to 5.0–5.15, the same as French (4.9–5.0) and as Llama
  (4.9–5.06). This confirms point 7 of 5(c).
- The price: clean z drops from about 10.8 to about 9.3, because repeated green pairs no longer
  count twice. Detection stays at 98.2–99.1% with no false alarms (one exception: 1 in 338 for
  Qwen 8-bit).
- After translation, 73–80% of texts are caught at z > 4, with AUC still 0.99.

**Takeaway.** No single h wins. h = 1, the paper's choice, sits in the middle: decent robustness
to translation and not trivially learnable. If translation-style attacks matter more than
reverse-engineering, a smaller context helps. If secrecy matters, the window must grow, and then
the paper's Algorithm 3 (selfhash) helps: same security as the naive h = 4 window, with about 1.7x
more of the signal left after translation, but at a large generation-time cost.

## 7. Changes from the original code

Every problem and fix is explained in detail, including *why* the original code broke, in
[`docs/CHANGES_EXPLAINED.md`](docs/CHANGES_EXPLAINED.md). Time/space complexity of the watermark
and the measured runtimes are in [`docs/RUNTIME_AND_COMPLEXITY.md`](docs/RUNTIME_AND_COMPLEXITY.md).
My section-by-section notes on the paper itself (method, theory, experiments, attacks, key
numbers) are in [`docs/PAPER_NOTES.md`](docs/PAPER_NOTES.md).

| File | Change | Why |
|---|---|---|
| `unity/*` | new | Slurm scripts for the Unity cluster |
| `unity/translate_attack.py` | new | round-trip translation attack (Phase 2) |
| `unity/summarize_runs.py` | new | one results table (z-score, TPR/FPR, AUC, perplexity) per run folder |
| `watermark_reliability_release/utils/generation.py` | `--quantization` option; Llama-3 and Qwen tokenizer handling; attention mask passed to `generate` | 8/4-bit models for Phase 2; the original code treats every "llama" as Llama-1/2 (wrong tokenizer and special-token ids for Llama-3), does not recognize Qwen as a decoder-only model, and never passed an attention mask, which breaks batched generation for models whose pad token equals EOS (Llama-3, Qwen3) |
| `watermark_reliability_release/generation_pipeline.py` | `--quantization {none,8bit,4bit}` flag | Phase 2 |
| `watermark_reliability_release/utils/evaluation.py` | Llama-3 / Qwen tokenizer for detection and the perplexity oracle | Phase 2 |
| `unity/phase2_novelty.sbatch` | `MODEL`, `TAG`, `VENV` settings (default Llama-3.1-8B) | run the same experiment on Qwen3-8B-Base |
| `watermark_reliability_release/watermark_processor.py` | comments | explain the algorithm |
| `watermark_reliability_release/utils/evaluation.py` | `detect_retrieval` imported lazily | its dependency can't be installed on Unity; the metric is optional |
| `requirements-pinned.txt` | new | exact versions of all 152 packages used (bitsandbytes upgraded to 0.45.5: 0.44's 8-bit kernels crash on H100 GPUs) |
| job scripts use `allenai/c4` | dataset name | the old `c4` loader was removed from the Hugging Face Hub |
| `watermark_reliability_release/alternative_prf_schemes.py` | new `unigram` scheme (h = 0) and `fixed_prf` | Phase 3: context-free green list |
| `watermark_reliability_release/watermark_processor.py` | context slicing works for h = 0; selfhash uses the paper's stopping rule | `input_ids[-0:]` is the whole sequence; the 41-candidate default made selfhash too slow |
| `watermark_reliability_release/utils/evaluation.py` | `unigram` in `scheme_hparam_extractor` | so the evaluation step understands the new scheme |
| `unity/phase3_context.sbatch`, `unity/green_list_recovery.py`, `unity/ngram_survival.py`, `unity/test_seeding_schemes.py` | new | Phase 3 runs, security test, survival prediction, unit checks |
| `README.md` | new | this guide; original kept as `README_ORIGINAL.md` |

## 8. Citation

```bibtex
@inproceedings{kirchenbauer2023watermark,
  title     = {A Watermark for Large Language Models},
  author    = {Kirchenbauer, John and Geiping, Jonas and Wen, Yuxin and Katz, Jonathan and Miers, Ian and Goldstein, Tom},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2023}
}
```
