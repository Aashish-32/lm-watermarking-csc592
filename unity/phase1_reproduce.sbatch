#!/bin/bash
# Phase 1: reproduce the paper's main results.
# OPT-1.3B, C4 realnewslike, T = 200, N = 500, sampling temp 0.7, lefthash, PPL with OPT-2.7B.
# 8 array tasks: gamma {0.25, 0.5} x delta {1, 2, 5, 10}.
#
# run from the repo root:
#   mkdir -p logs
#   sbatch unity/phase1_reproduce.sbatch
#   sbatch --export=ALL,N=10 --array=1 -t 00:45:00 unity/phase1_reproduce.sbatch   (quick test)
# results go to /work/pi_csc592_uri_edu/$USER/runs/phase1/

#SBATCH --job-name=wm-repro
#SBATCH -p uri-gpu,gpu-highvram
#SBATCH -A pi_csc592_uri_edu
#SBATCH --gpus=1
# needs a big GPU, batch 16 ran out of memory on a 24 GB card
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
