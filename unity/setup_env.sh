#!/bin/bash
# One-time setup on Unity: makes a Python 3.10 venv in /work, installs the packages and
# saves the exact versions to requirements-pinned.txt.
#   bash unity/setup_env.sh 2>&1 | tee unity/setup.log

set -e

WORK=/work/pi_csc592_uri_edu/$USER
VENV=$WORK/venvs/wm
mkdir -p "$WORK/hf_cache" "$WORK/runs" "$WORK/venvs"

module load python/3.10.14      # code uses `from types import NoneType`, which needs Python >= 3.10

python -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip wheel

# pins: transformers 4.44 (new enough for Llama-3, old enough for this code),
# datasets 2.x (3.x dropped loading scripts), numpy < 2 (mauve and simcse need 1.x)
pip install "torch==2.4.1" "transformers==4.44.2" "datasets==2.21.0" "numpy<2" \
    "accelerate==0.34.2" "tokenizers" "scipy" "scikit-learn" "pandas" "tqdm"

# the rest of what the pipeline imports. retriv needs cyhunspell, which doesn't compile on
# Unity, and simcse pins an old scipy with no Python 3.10 build. both work without their
# deps, so they go in with --no-deps.
grep -v -E "^(retriv|simcse)" watermark_reliability_release/requirements.txt > /tmp/req_filtered_$USER.txt
pip install -r /tmp/req_filtered_$USER.txt
pip install --no-deps simcse
pip install sentencepiece    # used by the P-SP metric but missing from requirements.txt
pip install --no-deps "retriv==0.1.5"
pip install $(pip show retriv | grep "^Requires:" | cut -d: -f2 | tr ',' '\n' | grep -v -i hunspell | tr -d ' ' | grep -v '^$' | sed 's/^pystemmer$/pystemmer==2.0.1/I')

# for Phase 2 (8-bit / 4-bit)
pip install "bitsandbytes==0.44.1"

# save the exact versions
pip freeze > requirements-pinned.txt
python -c "import torch, transformers, datasets; print('python', __import__('sys').version.split()[0]); print('torch', torch.__version__, 'cuda', torch.version.cuda); print('transformers', transformers.__version__); print('datasets', datasets.__version__)"

echo "Done. venv: $VENV   HF cache: $WORK/hf_cache"
