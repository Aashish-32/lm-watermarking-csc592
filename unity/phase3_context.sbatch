#!/bin/bash
# Phase 3 (our own change): how wide should the hash context be?
#
# The paper (Sec. 5) argues there is a trade-off in h, the number of previous tokens the green
# list depends on: a small h survives edits better, a large h is harder to reverse-engineer.
# It never measures this against a translation attack. We do, with three schemes:
#   h = 0  unigram   our addition to the code: one fixed green list (alternative_prf_schemes.py)
#   h = 1  lefthash  the paper's default (Phase 2 already generated this text)
#   h = 4  additive  the paper's "naive" wider window (Sec. 5 warns about attack amplification)
#   h = 4  selfhash  the paper's Algorithm 3 ("robust private watermark"); very slow to generate
#                    with this code (every candidate token is re-hashed), so it runs with a smaller N
#   h = 2, 3         the same two rules with a narrower window, to look for a sweet spot
#                    between h = 1 and h = 4 (plain: tasks 4, 5; self-hash: tasks 6, 7)
# Everything else is the Phase 2 setup: Llama-3.1-8B fp16, gamma 0.25, delta 2, T = 200,
# C4 news prompts, round-trip translation EN->FR->EN and EN->DE->EN.
#
# Detection is run twice: the paper's default (count every token) and "uniq"
# (--ignore_repeated_ngrams=True, each distinct n-gram counted once). Unigram needs "uniq":
# with one fixed list, a common word like "the" is green or red in every position, so counting
# repeats would break the z-test even on human text.
#
# Array task 0 = unigram, 1 = selfhash, 3 = additive h=4, 4/5 = additive h=2/3,
#            6/7 = selfhash h=2/3 (generate + attack + evaluate),
#            2 = re-score all 6 Phase 2 runs with "uniq" detection (no new generation).
# Every task also runs unity/green_list_recovery.py, the security test.
#
#   sbatch --array=0,2,3 unity/phase3_context.sbatch        (from the repo root)
#   sbatch --array=1 --export=ALL,N=60 unity/phase3_context.sbatch   (selfhash, smaller)
#   sbatch --array=4,5 unity/phase3_context.sbatch; sbatch --array=6,7 --export=ALL,N=60 ...
#   sbatch --export=ALL,N=8 --array=0-1 -t 01:00:00 unity/phase3_context.sbatch   (quick test)
# Results: /work/pi_csc592_uri_edu/$USER/runs/phase3/

#SBATCH --job-name=wm-context
#SBATCH -p uri-gpu,gpu-highvram
#SBATCH -A pi_csc592_uri_edu
#SBATCH --gpus=1
#SBATCH --constraint=vram48|vram80
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH --array=0-3
#SBATCH -o logs/phase3_%A_%a.out

set -e

GAMMA=0.25
DELTA=2.0
MODEL=meta-llama/Meta-Llama-3.1-8B
TAG=llama3.1-8b
WORK=/work/pi_csc592_uri_edu/$USER
source "$WORK/venvs/wm/bin/activate"
export HF_HOME=$WORK/hf_cache
export PYTHONUNBUFFERED=1
[ -z "$HF_TOKEN" ] && [ -f ~/.hf_token ] && export HF_TOKEN=$(cat ~/.hf_token)

N=${N:-300}
BS=${BS:-8}
REPO=$(pwd)
P2=$WORK/runs/phase2
P3=$WORK/runs/phase3
mkdir -p "$P3"
echo "NODE=$(hostname) GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) START=$(date)"

cd watermark_reliability_release

# z-score evaluation of an attacked folder; $3 = true for "uniq" detection
evaluate() {
    local IN=$1 OUT=$2 UNIQ=$3 METRICS=$4 PY=${5:-python}
    $PY evaluation_pipeline.py \
        --evaluation_metrics=$METRICS \
        --oracle_model_name_or_path=$MODEL \
        --run_name="$(basename "$OUT")" \
        --input_dir="$IN" \
        --output_dir="$OUT" \
        --roc_test_stat=z_score \
        --ignore_repeated_ngrams=$UNIQ \
        --overwrite_args=True \
        --overwrite_output_file=True
}

if [ "$SLURM_ARRAY_TASK_ID" -ne 2 ]; then
    SCHEMES=(unigram selfhash "" ff-additive_prf-4-False-15485863
             ff-additive_prf-2-False-15485863 ff-additive_prf-3-False-15485863
             ff-anchored_minhash_prf-2-True-15485863 ff-anchored_minhash_prf-3-True-15485863)
    SHORTS=(unigram selfhash "" additive4 additive2 additive3 selfhash2 selfhash3)
    SCHEME=${SCHEMES[$SLURM_ARRAY_TASK_ID]}
    SHORT=${SHORTS[$SLURM_ARRAY_TASK_ID]}
    RUN_NAME="${TAG}_fp16_${SHORT}_g${GAMMA}_d${DELTA}_T200_N${N}"
    OUT_DIR="$P3/$RUN_NAME"
    echo "scheme=$SCHEME N=$N -> $OUT_DIR"

    python generation_pipeline.py \
        --model_name_or_path=$MODEL \
        --quantization=none \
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
        --seeding_scheme=$SCHEME \
        --gamma=$GAMMA \
        --delta=$DELTA \
        --generation_batch_size=$BS \
        --run_name="${RUN_NAME}_gen" \
        --output_dir="$OUT_DIR" \
        --overwrite=True
    echo "generation done $(date)"

    for PIVOT in fr de; do
        python "$REPO/unity/translate_attack.py" --input_dir="$OUT_DIR" \
            --output_dir="${OUT_DIR}_rtt_${PIVOT}" --pivot=$PIVOT
    done
    echo "attacks done $(date)"

    for PIVOT in fr de; do
        M=z-score; [ "$PIVOT" = fr ] && M=z-score,ppl
        evaluate "${OUT_DIR}_rtt_${PIVOT}" "${OUT_DIR}_rtt_${PIVOT}_eval" False $M
        evaluate "${OUT_DIR}_rtt_${PIVOT}" "${OUT_DIR}_rtt_${PIVOT}_eval_uniq" True z-score
    done
    python "$REPO/unity/green_list_recovery.py" --run_dir="$OUT_DIR" --seeding_scheme=$SCHEME \
        --out="$P3/recovery_${SHORT}.json"
else
    # Re-score the Phase 2 text (lefthash) with "uniq" detection, all models and precisions.
    for RUN in $(ls -d $P2/*_N300 2>/dev/null); do
        PY=python
        case "$RUN" in *qwen*) PY=$WORK/venvs/wm-qwen/bin/python ;; esac   # Qwen3 needs transformers 4.51
        for PIVOT in fr de; do
            evaluate "${RUN}_rtt_${PIVOT}" "$P3/$(basename "$RUN")_rtt_${PIVOT}_eval_uniq" True z-score $PY
        done
    done
    python "$REPO/unity/green_list_recovery.py" --run_dir="$P2/${TAG}_fp16_g${GAMMA}_d${DELTA}_T200_N300" \
        --seeding_scheme=lefthash --out="$P3/recovery_lefthash.json"
fi

echo "END=$(date)"
