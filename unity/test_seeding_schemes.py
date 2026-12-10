"""Sanity checks for the seeding schemes used in Phase 3 (run on CPU, needs only a tokenizer).

    python unity/test_seeding_schemes.py [--model meta-llama/Meta-Llama-3.1-8B]

Checks, for lefthash (h=1, the paper's default), selfhash (h=4, the paper's Algorithm 3) and our
new unigram scheme (h=0):
  1. the detector gives z ~ 0 on random token sequences (no watermark),
  2. the detector gives a high z on a sequence built only from green tokens,
  3. for unigram, the green list is the same whatever the previous tokens are,
  4. for lefthash, the new slicing gives exactly the same green list as the original code.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "watermark_reliability_release"))
from transformers import AutoTokenizer  # noqa: E402

from watermark_processor import WatermarkBase, WatermarkDetector  # noqa: E402
from alternative_prf_schemes import prf_lookup  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", default="meta-llama/Meta-Llama-3.1-8B")
p.add_argument("--gamma", type=float, default=0.25)
args = p.parse_args()

tok = AutoTokenizer.from_pretrained(args.model)
vocab = list(tok.get_vocab().values())
V = len(vocab)
g = torch.Generator().manual_seed(0)
ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok &= bool(cond)


# 3. unigram green list does not depend on the context
base = WatermarkBase(vocab=vocab, gamma=args.gamma, seeding_scheme="unigram")
base.rng = torch.Generator()
lists = [set(base._get_greenlist_ids(torch.randint(0, V, (n,), generator=g)).tolist()) for n in (0, 1, 5, 50)]
check("unigram: same green list for every context", all(l == lists[0] for l in lists))
check("unigram: green list size = gamma*|V|", len(lists[0]) == int(V * args.gamma))

# 4. lefthash unchanged by the slicing fix
lh = WatermarkBase(vocab=vocab, gamma=args.gamma, seeding_scheme="lefthash")
lh.rng = torch.Generator()
ctx = torch.randint(0, V, (30,), generator=g)
new = lh._get_greenlist_ids(ctx)
lh.rng.manual_seed(prf_lookup["additive_prf"](ctx[-1:], salt_key=lh.hash_key) % (2**64 - 1))
old = torch.randperm(V, generator=lh.rng)[: int(V * args.gamma)]
check("lefthash: identical to the original slicing", torch.equal(new, old))

# 1 + 2. detector on random vs all-green sequences
for scheme in ["lefthash", "selfhash", "unigram"]:
    det = WatermarkDetector(vocab=vocab, gamma=args.gamma, seeding_scheme=scheme, device="cpu",
                            tokenizer=tok, normalizers=[], ignore_repeated_ngrams=True)
    zs = []
    for _ in range(20):
        ids = torch.randint(0, V, (200,), generator=g)
        zs.append(det._score_sequence(ids)["z_score"])
    mean_z = sum(zs) / len(zs)
    check(f"{scheme}: random text mean z = {mean_z:.2f} (should be near 0)", abs(mean_z) < 1.0)

    # build a sequence where every token is green for its own context
    ids = torch.randint(0, V, (4,), generator=g).tolist()
    for _ in range(150):
        if det.self_salt:  # selfhash: the token must be green under a list that includes itself
            while True:
                cand = int(torch.randint(0, V, (1,), generator=g))
                if cand in det._get_greenlist_ids(torch.tensor(ids + [cand])):
                    break
        else:
            gl = det._get_greenlist_ids(torch.tensor(ids))
            cand = int(gl[torch.randint(0, len(gl), (1,), generator=g)])
        ids.append(cand)
    z = det._score_sequence(torch.tensor(ids))["z_score"]
    check(f"{scheme}: all-green text z = {z:.1f} (should be > 10)", z > 10)

print("ALL PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
