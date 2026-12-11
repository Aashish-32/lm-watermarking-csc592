#!/bin/bash
# Phase 2: does the watermark survive quantization and round-trip translation?
# Llama-3.1-8B, task 0 = fp16, 1 = 8-bit, 2 = 4-bit. lefthash, gamma 0.25, delta 2, T = 200.
# every output is translated EN->FR->EN and EN->DE->EN (unity/translate_attack.py).
#
#   sbatch unity/phase2_novelty.sbatch
#   sbatch --export=ALL,N=8 --array=0 -t 00:45:00 unity/phase2_novelty.sbatch   (quick test)
#   sbatch --export=ALL,MODEL=Qwen/Qwen3-8B-Base,TAG=qwen3-8b,VENV=wm-qwen unity/phase2_novelty.sbatch
# results go to /work/pi_csc592_uri_edu/$USER/runs/phase2/

#SBATCH --job-name=wm-novelty
#SBATCH -p uri-gpu,gpu-highvram
#SBATCH -A pi_csc592_uri_edu
#SBATCH --gpus=1
# 8B model with a 128k vocab: needs a big GPU
#SBATCH --constraint=vram48|vram80
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH --array=0-2
#SBATCH -o logs/phase2_%A_%a.out

set -e

QUANTS=(none 8bit 4bit)
QUANT=${QUANTS[$SLURM_ARRAY_TASK_ID]}
GAMMA=0.25
DELTA=2.0
MODEL=${MODEL:-meta-llama/Meta-Llama-3.1-8B}   # override to compare another model
TAG=${TAG:-llama3.1-8b}                         # short model name used in the run folder
VENV=${VENV:-wm}                                # python env under $WORK/venvs

WORK=/work/pi_csc592_uri_edu/$USER
source "$WORK/venvs/$VENV/bin/activate"
export HF_HOME=$WORK/hf_cache
export PYTHONUNBUFFERED=1
[ -z "$HF_TOKEN" ] && [ -f ~/.hf_token ] && export HF_TOKEN=$(cat ~/.hf_token)

N=${N:-300}    # samples per precision; override for a quick test (see top of file)
BS=${BS:-8}    # generation batch size
PREC=$([ "$QUANT" = none ] && echo fp16 || echo "$QUANT")
RUN_NAME="${TAG}_${PREC}_g${GAMMA}_d${DELTA}_T200_N${N}"
OUT_DIR="$WORK/runs/phase2/$RUN_NAME"
REPO=$(pwd)

echo "NODE=$(hostname) GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) START=$(date)"
echo "model=$MODEL precision=$PREC gamma=$GAMMA delta=$DELTA N=$N -> $OUT_DIR"

cd watermark_reliability_release

# Step 1: generate (prompt, human completion, unwatermarked output, watermarked output) rows
python generation_pipeline.py \
    --model_name_or_path=$MODEL \
    --quantization=$QUANT \
    --max_input_len=2048 \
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
    --generation_batch_size=$BS \
    --run_name="${RUN_NAME}_gen" \
    --output_dir="$OUT_DIR" \
    --overwrite=True
echo "generation done $(date)"

# Step 2: round-trip translation attacks (the clean watermarked text is kept alongside)
for PIVOT in fr de; do
    python "$REPO/unity/translate_attack.py" \
        --input_dir="$OUT_DIR" \
        --output_dir="${OUT_DIR}_rtt_${PIVOT}" \
        --pivot=$PIVOT
done
echo "attacks done $(date)"

# Step 3: z-scores and AUC for clean and attacked text, perplexity only once (French run)
for PIVOT in fr de; do
    METRICS=z-score
    [ "$PIVOT" = fr ] && METRICS=z-score,ppl
    python evaluation_pipeline.py \
        --evaluation_metrics=$METRICS \
        --oracle_model_name_or_path=$MODEL \
        --run_name="${RUN_NAME}_rtt_${PIVOT}_eval" \
        --input_dir="${OUT_DIR}_rtt_${PIVOT}" \
        --output_dir="${OUT_DIR}_rtt_${PIVOT}_eval" \
        --roc_test_stat=z_score \
        --overwrite_output_file=True
done

echo "END=$(date)"
