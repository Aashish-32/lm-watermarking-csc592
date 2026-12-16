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
original method).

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

Qwen3 needs a newer transformers, so I made a second venv (`wm-qwen`) the same way and upgraded
transformers in it:
```bash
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

The full tables are in [`results/`](results/). "Caught" means z > 4.

- **Phase 1 (reproduction):** same trends as the paper. At δ = 2, γ = 0.25 I catch 98.7% of
  watermarked texts (paper: 99.4%) with no false alarms, and perplexity goes from 5.2 to 6.6
  (paper: 6.6).
- **Phase 2 (quantization and translation):** 8-bit and 4-bit don't weaken the watermark on
  Llama-3.1 or Qwen3 (z about 10.8 and 98.5-99.7% caught at every precision). Round-trip
  translation lowers z to about 6, but about 85% are still caught.
- **Phase 3 (context width h):** h = 0 survives translation best (94% caught) but an attacker can
  learn 78% of its green list. h = 4 keeps the list secret but only 20% are caught. h = 1, the
  paper's choice, is the best balance.

# Changes From the Original Code

All under `watermark_reliability_release/`:

- `utils/generation.py`, `generation_pipeline.py`: 8-bit/4-bit option, Llama-3 and Qwen tokenizers,
  pass the attention mask, limit long prompts.
- `utils/evaluation.py`: Llama-3 and Qwen tokenizers, `unigram` scheme.
- `alternative_prf_schemes.py`, `watermark_processor.py`: new `unigram` option (h = 0) and comments.

New: `requirements-pinned.txt` (exact package versions) and `unity/` (job scripts, translation
attack, attacker, summaries).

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
