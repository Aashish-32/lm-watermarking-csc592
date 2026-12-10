"""How much of the watermark evidence survives a round-trip translation, for each context width h?

The green decision for a token depends on the token and the h tokens before it, i.e. on an
(h+1)-gram. After translation, a token only keeps its watermark evidence if that whole (h+1)-gram
comes back unchanged. So the expected z after the attack is roughly
    z_attacked ~= z_clean * (share of (h+1)-grams that survive)
(evidence that does not survive turns into random tokens with expected z contribution 0).
This script measures the survival share from the attacked runs and prints the prediction next to
the measured z.

    python unity/ngram_survival.py <attacked_eval_dir> <h> [<attacked_eval_dir> <h> ...]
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
