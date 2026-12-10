"""Summarize watermark runs into one table (works for Phase 1 and Phase 2 output folders).

For each *_eval (and *_eval_uniq, Phase 3 repeat-aware detection) folder it reads gen_table_w_metrics.jsonl and reports, as in the paper:
  - n          rows kept (generated length within T +/- 25 tokens, like the paper's filter)
  - z_wm       mean z-score of watermarked text
  - TPR@4      fraction of watermarked texts detected (z > 4)
  - FPR@4      fraction of non-watermarked model texts wrongly flagged (z > 4)
  - AUC        ROC AUC of z-score, watermarked vs non-watermarked model text
  - ppl_*      mean perplexity under the oracle model (lower = more fluent)
If an attacked column (w_wm_output_attacked) exists, its z-score / TPR / AUC are reported too.

Usage:
  python unity/summarize_runs.py /work/pi_csc592_uri_edu/$USER/runs/phase1 [--csv out.csv]
"""
import argparse
import csv
import glob
import json
import math
import os


def auc(pos, neg):
    """ROC AUC = probability that a random positive scores above a random negative (ties count 1/2)."""
    if not pos or not neg:
        return float("nan")
    scored = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    # average ranks for ties (Mann-Whitney U)
    ranks, i = [0.0] * len(scored), 0
    while i < len(scored):
        j = i
        while j + 1 < len(scored) and scored[j + 1][0] == scored[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    rank_sum = sum(r for r, (_, lab) in zip(ranks, scored) if lab == 1)
    n_pos, n_neg = len(pos), len(neg)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")


def summarize(eval_dir, target_t=200, tol=25, z_thr=4.0):
    path = os.path.join(eval_dir, "gen_table_w_metrics.jsonl")
    rows = [json.loads(l) for l in open(path)]
    keep = [
        r for r in rows
        if abs(r.get("w_wm_output_length", 0) - target_t) <= tol
        and abs(r.get("no_wm_output_length", 0) - target_t) <= tol
    ]
    z_wm = [r["w_wm_output_z_score"] for r in keep]
    z_no = [r["no_wm_output_z_score"] for r in keep]
    out = {
        "run": os.path.basename(eval_dir.rstrip("/")).replace("_eval", ""),
        "n": len(keep),
        "z_wm": mean(z_wm),
        "z_no_wm": mean(z_no),
        "TPR@4": mean([z > z_thr for z in z_wm]),
        "FPR@4": mean([z > z_thr for z in z_no]),
        "AUC": auc(z_wm, z_no),
        "ppl_human": mean([r.get("baseline_completion_ppl") for r in keep]),
        "ppl_no_wm": mean([r.get("no_wm_output_ppl") for r in keep]),
        "ppl_wm": mean([r.get("w_wm_output_ppl") for r in keep]),
    }
    if keep and "w_wm_output_attacked_z_score" in keep[0]:
        z_att = [r["w_wm_output_attacked_z_score"] for r in keep if r.get("w_wm_output_attacked_z_score") is not None]
        out.update({
            "z_attacked": mean(z_att),
            "TPR@4_attacked": mean([z > z_thr for z in z_att]),
            "AUC_attacked": auc(z_att, z_no),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_dir")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    results = [summarize(d) for d in sorted(glob.glob(os.path.join(args.runs_dir, "*_eval")) + glob.glob(os.path.join(args.runs_dir, "*_eval_uniq")))
               if os.path.exists(os.path.join(d, "gen_table_w_metrics.jsonl"))]
    if not results:
        print("no *_eval folders with results in", args.runs_dir)
        return
    cols = list(dict.fromkeys(k for r in results for k in r))
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in results:
        print("| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(results)
        print("wrote", args.csv)


if __name__ == "__main__":
    main()
