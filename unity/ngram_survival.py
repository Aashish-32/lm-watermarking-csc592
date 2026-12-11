"""Share of (h+1)-grams that survive the translation, and the z it predicts:
z_attacked ~= z_clean * survival (a token keeps its evidence only if its whole (h+1)-gram survives).

    python unity/ngram_survival.py <attacked_eval_dir> <h> [<dir> <h> ...]
"""
import json
import sys

from transformers import AutoTokenizer

tok = None
args = sys.argv[1:]
for d, h in zip(args[::2], args[1::2]):
    h = int(h)
    rows = [json.loads(l) for l in open(f"{d}/gen_table_w_metrics.jsonl")]
    if tok is None:
        meta = json.load(open(f"{d}/gen_table_w_metrics_meta.json"))
        tok = AutoTokenizer.from_pretrained(meta["model_name_or_path"])
    surv, zc, za = [], [], []
    for r in rows:
        if abs(r.get("w_wm_output_length", 0) - 200) > 25 or r.get("w_wm_output_attacked_z_score") is None:
            continue
        a = tok(r["w_wm_output"], add_special_tokens=False)["input_ids"]
        b = tok(r["w_wm_output_attacked"], add_special_tokens=False)["input_ids"]
        ga = [tuple(a[i - h: i + 1]) for i in range(h, len(a))]
        gb = set(tuple(b[i - h: i + 1]) for i in range(h, len(b)))
        if ga:
            surv.append(sum(g in gb for g in ga) / len(ga))
            zc.append(r["w_wm_output_z_score"])
            za.append(r["w_wm_output_attacked_z_score"])
    m = lambda x: sum(x) / len(x)
    s = m(surv)
    print(f"{d.rstrip('/').split('/')[-1]}  h={h}  n={len(surv)}  survival={s:.3f}  "
          f"z_clean={m(zc):.2f}  predicted={m(zc) * s:.2f}  measured={m(za):.2f}")
