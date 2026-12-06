#!/bin/bash
# Phase 1: reproduce the original paper's main detection + text-quality results.
#
# Setup follows the paper (Kirchenbauer et al., ICML 2023, Sec. 6):
#   model      OPT-1.3B
#   prompts    C4 "realnewslike" news articles; the last 200 tokens are cut off and the model writes them
#   length     T = 200 new tokens, N = 500 samples per setting
#   decoding   multinomial sampling, temperature 0.7
#   watermark  LeftHash (h = 1): the green list for each token is seeded by the previous token
#   quality    perplexity measured by a larger "oracle" model, OPT-2.7B
# Sweep: gamma (green-list fraction) in {0.25, 0.5} x delta (green-logit boost) in {1, 2, 5, 10}
#        = 8 array tasks, one GPU each.
#
# Submit from the repo root on a Unity login node:
#   mkdir -p logs
#   sbatch unity/phase1_reproduce.sbatch
# Quick test first (10 samples, one setting: gamma=0.25, delta=2):
#   sbatch --export=ALL,N=10 --array=1 -t 00:45:00 unity/phase1_reproduce.sbatch
# Check status:   squeue --me
# Logs:           logs/phase1_<jobid>_<task>.out
# Results:        /work/pi_csc592_uri_edu/$USER/runs/phase1/<run_name>_eval/

#SBATCH --job-name=wm-repro
#SBATCH -p uri-gpu,gpu-highvram
#SBATCH -A pi_csc592_uri_edu
#SBATCH --gpus=1
# modern GPU with >= 40 GB: long C4 prompts x batch 16 ran out of memory on a 24 GB Tesla M40
#SBATCH --constraint=vram40|vram48|vram80
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH --array=0-7
#SBATCH -o logs/phase1_%A_%a.out

set -e

GAMMAS=(0.25 0.25 0.25 0.25 0.5 0.5 0.5 0.5)
DELTAS=(1.0  2.0  5.0  10.0 1.0 2.0 5.0 10.0)
GAMMA=${GAMMAS[$SLURM_ARRAY_TASK_ID]}
DELTA=${DELTAS[$SLURM_ARRAY_TASK_ID]}

WORK=/work/pi_csc592_uri_edu/$USER
source "$WORK/venvs/wm/bin/activate"
export HF_HOME=$WORK/hf_cache
export PYTHONUNBUFFERED=1
[ -z "$HF_TOKEN" ] && [ -f ~/.hf_token ] && export HF_TOKEN=$(cat ~/.hf_token)

N=${N:-500}    # number of samples; override for a quick test (see top of file)
RUN_NAME="opt1.3b_g${GAMMA}_d${DELTA}_T200_N${N}"
OUT_DIR="$WORK/runs/phase1/$RUN_NAME"

echo "NODE=$(hostname) GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) START=$(date)"
echo "gamma=$GAMMA delta=$DELTA -> $OUT_DIR"

cd watermark_reliability_release

# Step 1: generate 500 (prompt, human completion, unwatermarked output, watermarked output) rows
python generation_pipeline.py \
    --model_name_or_path=facebook/opt-1.3b \
    --dataset_name=allenai/c4 \
    --dataset_config_name=realnewslike \
    --max_new_tokens=200 \
    --min_prompt_tokens=50 \
    --min_generations=$N \
    --input_truncation_strategy=completion_length \
    --input_filtering_strategy=prompt_and_completion_length \
    --output_filtering_strategy=max_new_tokens \
    --use_sampling=True \
    --sampling_temp=0.7 \
    --seeding_scheme=lefthash \
    --gamma=$GAMMA \
    --delta=$DELTA \
    --generation_batch_size=16 \
    --run_name="${RUN_NAME}_gen" \
    --output_dir="$OUT_DIR" \
    --overwrite=True

# Step 2: detection z-scores + ROC/AUC, and perplexity of each column under OPT-2.7B
python evaluation_pipeline.py \
    --evaluation_metrics=z-score,ppl \
    --oracle_model_name_or_path=facebook/opt-2.7b \
    --run_name="${RUN_NAME}_eval" \
    --input_dir="$OUT_DIR" \
    --output_dir="${OUT_DIR}_eval" \
    --roc_test_stat=all \
    --overwrite_output_file=True

echo "END=$(date)"
