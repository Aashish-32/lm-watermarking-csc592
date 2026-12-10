"""Phase 3 security test: how much of the green list can an attacker learn from watermarked text?

The paper (Sec. 5) says a short hash context is easy to reverse-engineer by counting which tokens
follow which, and a long one is not. This script measures that directly, with a simple
frequency-analysis attacker:

  * The attacker has watermarked outputs (here: the first `--train` texts of a run) and their own
    unwatermarked model (here: the run's `no_wm_output` texts, which come from the same model).
  * For every "key" (the token plus whatever the green list depends on: nothing for unigram, the
    previous token for lefthash, the previous 4 tokens for selfhash), they compare how often it
    appears in watermarked vs unwatermarked text. Seen at least `--min_count` times and more
    frequent under the watermark -> they guess "green".
  * On the held-out watermarked texts we then ask: of the tokens that really are green, what share
    did the attacker flag (recall), and how many of the flagged ones really are green (precision)?
    A high recall means the attacker knows which words to change to scrub the watermark.

    python unity/green_list_recovery.py --run_dir <phase run folder> --seeding_scheme unigram
"""
import argparse
import collections
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "watermark_reliability_release"))
from transformers import AutoTokenizer  # noqa: E402

from watermark_processor import WatermarkBase  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run_dir", required=True)
p.add_argument("--seeding_scheme", required=True)
p.add_argument("--model", default=None, help="defaults to the model in gen_table_meta.json")
p.add_argument("--gamma", type=float, default=0.25)
p.add_argument("--train", type=int, default=250)
p.add_argument("--min_count", type=int, default=3)
p.add_argument("--out", default=None)
args = p.parse_args()

meta = json.load(open(os.path.join(args.run_dir, "gen_table_meta.json")))
model = args.model or meta["model_name_or_path"]
rows = [json.loads(l) for l in open(os.path.join(args.run_dir, "gen_table.jsonl"))]
tok = AutoTokenizer.from_pretrained(model)
device = "cuda" if torch.cuda.is_available() else "cpu"
wm = WatermarkBase(vocab=list(tok.get_vocab().values()), gamma=args.gamma, seeding_scheme=args.seeding_scheme)
wm.rng = torch.Generator(device=device)
h, self_salt = wm.context_width, wm.self_salt


def ids_of(text):
    return tok(text, add_special_tokens=False)["input_ids"]


def keys(ids):
    # the n-gram the green decision depends on: h context tokens + the token itself
    return [tuple(ids[i - h: i + 1]) for i in range(h, len(ids))]


green_cache = {}


def is_green(key):
    if key not in green_cache:
        ctx = list(key) if self_salt else list(key[:-1])
        gl = wm._get_greenlist_ids(torch.tensor(ctx, dtype=torch.long, device=device))
        green_cache[key] = bool((gl == key[-1]).any())
    return green_cache[key]


n_train = min(args.train, len(rows) * 5 // 6)  # always keep at least 1/6 of the texts for testing
train, test = rows[:n_train], rows[n_train:]
c_wm, c_ref = collections.Counter(), collections.Counter()
for r in train:
    c_wm.update(keys(ids_of(r["w_wm_output"])))
for r in rows:  # attacker's own unwatermarked model: use all no-WM outputs as the reference
    c_ref.update(keys(ids_of(r["no_wm_output"])))
n_wm, n_ref = sum(c_wm.values()), sum(c_ref.values())


def guess_green(key):
    a = c_wm.get(key, 0)
    if a < args.min_count:
        return False  # not enough evidence: attacker does not know
    return a / n_wm > c_ref.get(key, 0) / n_ref


tp = fp = fn = 0
known = 0
total = 0
for r in test:
    for k in keys(ids_of(r["w_wm_output"])):
        total += 1
        g, guess = is_green(k), guess_green(k)
        known += c_wm.get(k, 0) >= args.min_count
        tp += g and guess
        fp += (not g) and guess
        fn += g and not guess

res = {
    "seeding_scheme": args.seeding_scheme,
    "context_width": h,
    "train_texts": len(train),
    "test_texts": len(test),
    "test_tokens": total,
    "distinct_keys_seen": len(c_wm),
    "share_of_test_tokens_seen_enough": known / total,
    "green_share_in_test": (tp + fn) / total,
    "attacker_recall_of_green": tp / max(tp + fn, 1),
    "attacker_precision": tp / max(tp + fp, 1),
}
print(json.dumps(res, indent=2))
if args.out:
    json.dump(res, open(args.out, "w"), indent=2)
