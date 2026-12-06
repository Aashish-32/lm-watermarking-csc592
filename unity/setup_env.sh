#!/bin/bash
# One-time environment setup on Unity (UMass/URI HPC cluster).
#
# Run from the repo root on a Unity login node:
#   bash unity/setup_env.sh 2>&1 | tee unity/setup.log
#
# What it does:
#   1. creates a Python 3.10 virtual environment in /work (home quota is small; /work is shared course storage)
#   2. installs the pipeline's packages, with versions pinned where newer releases break this 2023 code
#   3. writes the exact installed versions to requirements-pinned.txt (commit this file)

set -e

WORK=/work/pi_csc592_uri_edu/$USER
VENV=$WORK/venvs/wm
mkdir -p "$WORK/hf_cache" "$WORK/runs" "$WORK/venvs"

module load python/3.10.14      # code uses `from types import NoneType`, which needs Python >= 3.10

python -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip wheel

# Core stack. Pins:
#  - transformers 4.44: new enough for Llama-3 (needs >= 4.40), old enough for this code's generation API
#  - datasets 2.x: 3.x removed loading-script support, which some of the repo's dataset loaders use
#  - numpy < 2: several metric packages (mauve, simcse) were built against numpy 1.x
pip install "torch==2.4.1" "transformers==4.44.2" "datasets==2.21.0" "numpy<2" \
    "accelerate==0.34.2" "tokenizers" "scipy" "scikit-learn" "pandas" "tqdm"

# Everything else the pipeline imports (evaluation imports all metric modules at start-up).
# retriv 0.1.5 depends on cyhunspell, which fails to compile on Unity (no system hunspell
# library). retriv is only used by the optional "detect-retrieval" baseline, so install
# it without dependencies and add its other dependencies by hand.
# simcse pins scipy<1.6 (a 2020 release with no Python 3.10 wheels), but works with the newer
# scipy already installed, so it is also installed without dependencies.
grep -v -E "^(retriv|simcse)" watermark_reliability_release/requirements.txt > /tmp/req_filtered_$USER.txt
pip install -r /tmp/req_filtered_$USER.txt
pip install --no-deps simcse
pip install sentencepiece    # used by the P-SP metric but missing from requirements.txt
pip install --no-deps "retriv==0.1.5"
pip install $(pip show retriv | grep "^Requires:" | cut -d: -f2 | tr ',' '\n' | grep -v -i hunspell | tr -d ' ' | grep -v '^$' | sed 's/^pystemmer$/pystemmer==2.0.1/I')

# For the novelty part (4-bit / 8-bit quantization)
pip install "bitsandbytes==0.44.1"

# Record exact versions for the README / grading rubric
pip freeze > requirements-pinned.txt
python -c "import torch, transformers, datasets; print('python', __import__('sys').version.split()[0]); print('torch', torch.__version__, 'cuda', torch.version.cuda); print('transformers', transformers.__version__); print('datasets', datasets.__version__)"

echo "Done. venv: $VENV   HF cache: $WORK/hf_cache"
