# LLM Watermark: Reproduction, Quantization, Translation and Context Width

CSC 592 (Large Language Models) final project, University of Rhode Island. Author: Aashish Pant.

This repo reproduces the ICML 2023 paper *"A Watermark for Large Language Models"* by Kirchenbauer
et al. ([paper](https://arxiv.org/abs/2301.10226), [original code](https://github.com/jwkirchenbauer/lm-watermarking))
and adds three experiments of my own:

1. Does the watermark still work when the model is quantized to 8-bit or 4-bit?
2. Does it survive a round-trip translation (English → French/German → English)?
3. My change to the method: a new "unigram" option (h = 0) to measure how the number of previous
   tokens used for the green list trades robustness against secrecy.

All original code is by the paper's authors (Apache-2.0, see `LICENSE.md`); their README is kept as
[`README_ORIGINAL.md`](README_ORIGINAL.md). The watermark code I use is in
`watermark_reliability_release/` (the code from the authors' follow-up paper, which includes the
original method). My notes on the paper are in [`docs/PAPER_NOTES.md`](docs/PAPER_NOTES.md).

## How the watermark works (short)

While the model generates, the previous token is hashed into a seed, the seed shuffles the
vocabulary, and the first γ·|V| tokens are the "green list". δ is added to the logits of green
tokens before sampling, so the model picks green tokens more often. To detect it you only need the
text, the tokenizer and the key: rebuild each green list, count the green tokens G out of T, and
compute

```
z = (G − γ·T) / sqrt(T · γ · (1 − γ))        z > 4  →  watermarked
```

The commented implementation is
[`watermark_reliability_release/watermark_processor.py`](watermark_reliability_release/watermark_processor.py).

# Step by Step Guide

1. Get a machine with an NVIDIA GPU (see System Requirements). I used the Unity cluster at URI.
2. Clone this repo:
   ```bash
   git clone https://github.com/Aashish-32/lm-watermarking-csc592.git ~/lm-watermarking
   cd ~/lm-watermarking
   ```
3. Install the packages (see Software Installation).
4. Accept the Llama-3.1 license on Hugging Face and put your token in `~/.hf_token` (see Models).
5. Run a quick test, then the full run of each phase (see Running the Experiments).
6. Make the result tables: `python unity/summarize_runs.py <runs folder>`.

# Software Installation

Main versions:

- Python 3.10.14
- torch 2.4.1 (CUDA 12.1)
- transformers 4.44.2 (Qwen3 needs 4.51.3, see below)
- datasets 2.21.0
- accelerate 0.34.2
- bitsandbytes 0.45.5

All 152 packages with exact versions are in [`requirements-pinned.txt`](requirements-pinned.txt).

On Unity, `unity/setup_env.sh` makes the environment and installs everything (about 15 minutes):
```bash
bash unity/setup_env.sh 2>&1 | tee unity/setup.log
```
It puts the venv in `/work/pi_csc592_uri_edu/$USER/venvs/wm`. If you're not in the CSC 592 group,
change `WORK=` at the top of the script.

Or install the pinned versions directly:
```bash
python3.10 -m venv venv && source venv/bin/activate
pip install --no-deps -r requirements-pinned.txt
```

The authors' `requirements.txt` doesn't install cleanly anymore. What I had to fix:

| Problem | Fix |
|---|---|
| `retriv` needs `cyhunspell`, which won't compile without the hunspell system library | install it with `--no-deps`, and only import it when that optional metric is used |
| `simcse` pins `scipy<1.6`, which has no Python 3.10 build | install it with `--no-deps`, it works with the newer scipy |
| `sentencepiece` is needed but not listed | added to `setup_env.sh` |
| the Hugging Face dataset `c4` was removed | use `allenai/c4` |
| bitsandbytes 0.44 crashes in 8-bit mode on H100 GPUs | use 0.45.5 |

Qwen3 needs a newer transformers, so I made a second venv for it and left the main one as it is:
```bash
W=/work/pi_csc592_uri_edu/$USER
cp -a $W/venvs/wm $W/venvs/wm-qwen
grep -rlI "/venvs/wm" $W/venvs/wm-qwen/bin | xargs sed -i 's#/venvs/wm\b#/venvs/wm-qwen#g'
source $W/venvs/wm-qwen/bin/activate
pip install transformers==4.51.3
```

# Models

All models download from Hugging Face the first time they're used.

| Model | Used for |
|---|---|
| `facebook/opt-1.3b` | Phase 1 generation (same as the paper) |
| `facebook/opt-2.7b` | Phase 1 perplexity (same as the paper) |
| `meta-llama/Meta-Llama-3.1-8B` | Phases 2 and 3. Gated: accept the license at https://huggingface.co/meta-llama/Llama-3.1-8B and put your token in `~/.hf_token` |
| `Qwen/Qwen3-8B-Base` | Phase 2, second model (on Unity the weights are already in `/datasets/ai/qwen3`) |
| `Helsinki-NLP/opus-mt-en-fr`, `-fr-en`, `-en-de`, `-de-en` | translation attack |

Dataset: C4 `realnewslike` (`allenai/c4`), also downloaded automatically.

# System Requirements

- Tested on the Unity HPC cluster (Linux, Slurm). The job scripts in `unity/` are written for Unity;
  on another machine, run the `python` commands inside them directly.
- Phase 1 (OPT-1.3B): any NVIDIA GPU with 16 GB or more.
- Phases 2 and 3 (8B models at fp16): about 40 GB of GPU memory. I used 48 GB and 80 GB cards
  (L40S, A100, H100).
- Disk for the model weights: the 8B models are about 16 GB each.
- Time: Phase 1 is about 2 GPU-hours (8 jobs in parallel, 32 minutes wall-clock), each Phase 2
  precision is about 1 hour, each Phase 3 scheme about 1 hour (self-hash about 7 hours for 60 texts).

# Running the Experiments

Run everything from the repo root, and `mkdir -p logs` once. Results go to
`/work/pi_csc592_uri_edu/$USER/runs/phase1`, `phase2`, `phase3`.

**Phase 1, reproduce the paper.** OPT-1.3B, γ ∈ {0.25, 0.5} × δ ∈ {1, 2, 5, 10}, 500 texts each:
```bash
sbatch --export=ALL,N=10 --array=1 -t 00:45:00 unity/phase1_reproduce.sbatch   # quick test
sbatch unity/phase1_reproduce.sbatch                                            # full run, 8 jobs
python unity/summarize_runs.py /work/pi_csc592_uri_edu/$USER/runs/phase1
```

**Phase 2, quantization and translation.** Llama-3.1-8B at fp16 / 8-bit / 4-bit, γ = 0.25, δ = 2:
```bash
sbatch --export=ALL,N=8 --array=0 -t 00:45:00 unity/phase2_novelty.sbatch   # quick test
sbatch unity/phase2_novelty.sbatch                                          # full run, 3 jobs
sbatch --export=ALL,MODEL=Qwen/Qwen3-8B-Base,TAG=qwen3-8b,VENV=wm-qwen unity/phase2_novelty.sbatch
python unity/summarize_runs.py /work/pi_csc592_uri_edu/$USER/runs/phase2
```

**Phase 3, context width h.** Each array task is one scheme; it generates the text, translates it,
scores it and runs the attacker:

| Task | Scheme | h |
|---|---|---|
| 0 | `unigram` (my new option) | 0 |
| 1 | `selfhash` (the paper's Algorithm 3) | 4 |
| 2 | re-score Phase 2, counting each n-gram once | 1 |
| 3, 4, 5 | plain window (`ff-additive_prf-4/2/3-…`) | 4, 2, 3 |
| 6, 7 | self-hash (`ff-anchored_minhash_prf-2/3-…`) | 2, 3 |

```bash
sbatch --export=ALL,N=8 --array=0 -t 01:00:00 unity/phase3_context.sbatch   # quick test
sbatch --array=0,2,3,4,5 unity/phase3_context.sbatch
sbatch --array=1,6,7 --export=ALL,N=60 unity/phase3_context.sbatch         # self-hash is slow
python unity/summarize_runs.py /work/pi_csc592_uri_edu/$USER/runs/phase3
python unity/ngram_survival.py <run>_rtt_fr_eval <h> <run>_rtt_de_eval <h>
```
The attacker results are written to `runs/phase3/recovery_<scheme>.json`.

# Results

The tables are also saved in [`results/`](results/). "Caught" means z > 4; false alarms are
unwatermarked texts with z > 4.

## Phase 1: reproduction (OPT-1.3B, about 530 texts per row)

| γ | δ | mean z | Caught | False alarms | AUC | Perplexity no WM → WM | Paper: caught / PPL |
|---|---|---|---|---|---|---|---|
| 0.25 | 1 | 4.71 | 67.0% | 0.2% | 0.990 | 5.07 → 5.48 | 72.9% / 5.5 |
| 0.25 | 2 | 10.40 | 98.7% | 0.0% | 0.997 | 5.20 → 6.57 | 99.4% / 6.6 |
| 0.25 | 5 | 20.57 | 99.8% | 0.2% | 1.000 | 5.18 → 12.15 | 100% / 10.7 |
| 0.25 | 10 | 23.95 | 99.8% | 0.2% | 0.999 | 4.97 → 18.78 | – / 12.4 |
| 0.5 | 1 | 4.41 | 63.6% | 0.2% | 0.990 | 5.17 → 5.54 | 76.7% / 5.4 |
| 0.5 | 2 | 7.97 | 97.9% | 0.4% | 0.999 | 5.07 → 6.33 | 98.4% / 6.2 |
| 0.5 | 5 | 12.37 | 100% | 0.0% | 1.000 | 5.14 → 9.17 | 99.6% / 9.1 |
| 0.5 | 10 | 13.97 | 100% | 0.0% | 1.000 | 5.13 → 11.45 | – / 11.6 |

Same trends as the paper: a bigger δ gives a stronger watermark but worse text, and false alarms
stay near zero. At δ = 2 and 5 I'm within about a point of the paper. At δ = 1 I catch fewer,
because the mean z (about 4.5) sits right on the threshold. Human text has perplexity about 10.8.

## Phase 2: quantization and translation (about 340 texts per row)

Quantization, clean text:

| Model | Precision | mean z | Caught | False alarms | Perplexity no WM → WM | Spike entropy |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | fp16 | 10.83 | 98.8% | 0.0% | 4.14 → 5.30 | 0.679 |
| Llama-3.1-8B | 8-bit | 10.78 | 99.7% | 0.3% | 4.25 → 5.37 | 0.680 |
| Llama-3.1-8B | 4-bit | 10.83 | 98.5% | 0.0% | 4.55 → 5.66 | 0.684 |
| Qwen3-8B | fp16 | 10.75 | 99.1% | 0.0% | 4.47 → 5.43 | 0.684 |
| Qwen3-8B | 8-bit | 11.08 | 98.5% | 0.3% | 4.49 → 5.63 | 0.686 |
| Qwen3-8B | 4-bit | 10.93 | 99.4% | 0.3% | 4.78 → 6.17 | 0.690 |

Round-trip translation (Llama-3.1-8B):

| Precision | Via | mean z after | Caught after | AUC after | Word pairs kept |
|---|---|---|---|---|---|
| fp16 | French | 5.82 | 84.1% | 0.994 | 59% |
| fp16 | German | 5.93 | 85.3% | 0.989 | 60% |
| 8-bit | French | 5.89 | 84.6% | 0.989 | 59% |
| 8-bit | German | 5.97 | 87.2% | 0.994 | 60% |
| 4-bit | French | 6.07 | 86.1% | 0.987 | 59% |
| 4-bit | German | 5.99 | 86.6% | 0.993 | 59% |

What I found:
- Quantization doesn't weaken the watermark. z, catch rate and false alarms are the same at every
  precision, for both models. Spike entropy (what the paper ties watermark strength to) barely
  moves, and the watermark acts on the logits after the model anyway. Fewer bits only cost text
  quality (perplexity 4.14 → 4.55 for Llama).
- Translation cuts z about in half (10.8 → 6) but doesn't remove the watermark: 84–87% are still
  caught and AUC stays about 0.99. Only about 60% of word pairs survive, which predicts z ≈ 6.5.
- Qwen gave the same picture. Its German z after translation looked higher (7.2), but that was the
  translator getting stuck repeating phrases in 19% of texts. Counting each word pair once
  (`--ignore_repeated_ngrams=True`) brings it down to 5.0, the same as French.
- Perplexity is scored by each model's own fp16 version, so compare it within a model.

## Phase 3: context width h (Llama-3.1-8B fp16)

What I changed in the code:
- New `unigram` seeding scheme (h = 0, one fixed green list) in `alternative_prf_schemes.py`.
- Fixed the context slicing in `watermark_processor.py`: `input_ids[-h:]` returns the whole
  sequence when h = 0 (`-0 == 0`).
- Self-hash now uses the paper's stopping rule instead of always testing 41 candidates (too slow).
- `unity/green_list_recovery.py`: an attacker that counts which tokens (or token pairs, or n-grams)
  are over-used in 250 watermarked texts and guesses they are green. Scored on held-out texts.
- `unity/ngram_survival.py`: the share of (h+1)-grams that survive translation, and the z it predicts.

| Green list from | Caught after translation (FR / DE) | z clean → translated | Attacker finds green tokens | False alarms | (h+1)-grams surviving |
|---|---|---|---|---|---|
| h = 0, `unigram` (new) | 94.4% / 94.2% | 10.17 → 7.7 | 78% | 0.6% | 84% |
| h = 1, `lefthash` (paper) | 84.1% / 85.3% | 10.83 → 5.9 | 31% | 0.0% | 61% |
| h = 2, plain window | 57.6% / 53.0% | 10.02 → 4.2 | 3% | 0.3% | 47% |
| h = 3, plain window | 36.9% / 34.7% | 10.09 → 3.4 | 0.2% | 0.0% | 38% |
| h = 4, plain window | 17.9% / 21.3% | 10.05 → 2.9 | ≈ 0% | 0.0% | 30% |
| h = 2, self-hash (73 texts) | 43.8% / 42.5% | 7.13 → 4.0 | 4% | 0.0% | 49% |
| h = 3, self-hash (79 texts) | 32.9% / 38.0% | 6.77 → 3.6 | 0.2% | 0.0% | 39% |
| h = 4, self-hash (67 texts) | 34.3% / 34.3% | 7.00 → 3.3 | ≈ 0% | 0.0% | 31% |

What I found:
- The trade-off the paper describes is real. A small h survives translation (h = 0: 94%) but the
  green list can be learned by simple counting (78% found). A large h is secret (≈ 0% found) but
  fragile (20%), because one changed word spoils h + 1 green lists.
- Robustness drops fast past h = 1: 85% caught at h = 1, 55% at h = 2, 36% at h = 3, 20% at h = 4.
  h = 2 is the closest thing to a sweet spot: the attacker finds only 3% of the green tokens and
  about half the texts are still caught.
- z after translation ≈ z before × share of (h+1)-grams that survive: predicted 8.6 / 6.5 / 4.7 /
  3.8 / 3.1 for h = 0 to 4, measured 7.7 / 5.9 / 4.2 / 3.4 / 2.9.
- h = 0 breaks the z-test a little: common words are green (or red) everywhere, so tokens aren't
  independent and 2 of 342 clean texts were flagged. Counting each token once fixes that but makes
  the watermark weaker (clean z 5.9).
- Self-hash starts with a weaker watermark (clean z about 7 instead of 10, since its generation
  rule stays close to the model's top choice) but keeps more of it after translation, because each
  token depends on only one earlier token. So it only pays off for a wide window: better than the
  plain window at h = 4 (34% vs 20%), the same at h = 3, worse at h = 2 (43% vs 55%). It's slow with
  this code, so only 67–79 texts each.
- My takeaway: h = 1 is the best balance. h = 2 is a reasonable choice if keeping the green list
  secret matters more than surviving paraphrase. Beyond that, robustness drops fast.
- Counting each n-gram once on all Phase 2 runs: clean z goes from about 10.8 to 9.3, false alarms
  stay at 0, and the Qwen/German artifact goes away.

# Changes From the Original Code

Why each change was needed is explained in [`docs/CHANGES_EXPLAINED.md`](docs/CHANGES_EXPLAINED.md);
complexity and runtimes are in [`docs/RUNTIME_AND_COMPLEXITY.md`](docs/RUNTIME_AND_COMPLEXITY.md).

| File | Change | Why |
|---|---|---|
| `utils/generation.py` | `--quantization` option, Llama-3 / Qwen tokenizers, pass the attention mask | 8/4-bit models; the code treated every "llama" as Llama-1/2; without the mask Llama-3 read its EOS padding as text |
| `generation_pipeline.py` | `--quantization`, `--max_input_len` | Phase 2; Llama-3.1 accepts 131k tokens, so long articles ran out of memory |
| `utils/evaluation.py` | Llama-3 / Qwen tokenizers, lazy `detect_retrieval` import, `unigram` scheme | Phase 2 and 3; `retriv` doesn't install on Unity |
| `alternative_prf_schemes.py` | `unigram` scheme and `fixed_prf` | Phase 3 |
| `watermark_processor.py` | comments, slicing fix for h = 0, self-hash stopping rule | explain the method; Phase 3 |
| `requirements-pinned.txt` | new | exact versions of all packages |
| `unity/` | new | Slurm job scripts, translation attack, attacker, summaries |

(All paths except `requirements-pinned.txt` and `unity/` are under `watermark_reliability_release/`.)

# Citation

```bibtex
@inproceedings{kirchenbauer2023watermark,
  title     = {A Watermark for Large Language Models},
  author    = {Kirchenbauer, John and Geiping, Jonas and Wen, Yuxin and
               Katz, Jonathan and Miers, Ian and Goldstein, Tom},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2023}
}
```

# Contact

For questions, contact me at aashish.pant@uri.edu.
