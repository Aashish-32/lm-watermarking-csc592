"""Round-trip translation attack on watermarked text (CSC 592 novelty, Phase 2).

Idea: the watermark lives in *which tokens* were chosen. Translating the text to another
language and back keeps the meaning but re-picks almost every token with a different model
(an open MarianMT translator that knows nothing about the green lists). How much of the
watermark survives that?

Input : a generation folder made by generation_pipeline.py (gen_table.jsonl + gen_table_meta.json)
Output: gen_table_attacked.jsonl + gen_table_attacked_meta.json in --output_dir, in the same
        format the authors' attack_pipeline.py writes. The added columns are
          w_wm_output_attacked         English -> pivot -> English version of w_wm_output
          w_wm_output_attacked_length  its length in tokens of the *generator's* tokenizer
        evaluation_pipeline.py then scores the attacked column automatically (z-score, ROC/AUC).

Usage (on a GPU node):
  python unity/translate_attack.py --input_dir RUN_DIR --output_dir RUN_DIR_rtt_fr --pivot fr
"""
import argparse
import json
import os
import re
import time

import torch
from transformers import AutoTokenizer, MarianMTModel, MarianTokenizer

# Public Helsinki-NLP OPUS-MT models (about 300 MB each, no Hugging Face token needed)
TRANSLATORS = {
    "fr": ("Helsinki-NLP/opus-mt-en-fr", "Helsinki-NLP/opus-mt-fr-en"),
    "de": ("Helsinki-NLP/opus-mt-en-de", "Helsinki-NLP/opus-mt-de-en"),
    "es": ("Helsinki-NLP/opus-mt-en-es", "Helsinki-NLP/opus-mt-es-en"),
}

# split after . ! ? (optionally followed by a closing quote) when the next char starts a sentence.
# Python look-behinds must be fixed-width, so the "with quote" and "without quote" cases are two
# separate look-behinds.
SENTENCE_SPLIT = re.compile(
    r"(?:(?<=[.!?])|(?<=[.!?][\"'”’]))\s+(?=[\"'“‘(A-Z0-9])"
)


def split_sentences(text):
    """MarianMT is trained on sentences and caps inputs at 512 tokens, so translate per sentence."""
    parts = [s.strip() for s in SENTENCE_SPLIT.split(text.strip())]
    return [s for s in parts if s]


class Translator:
    def __init__(self, name, device):
        self.tok = MarianTokenizer.from_pretrained(name)
        self.model = MarianMTModel.from_pretrained(name).to(device).eval()
        if device == "cuda":
            self.model = self.model.half()
        self.device = device

    @torch.no_grad()
    def __call__(self, sentences, batch_size):
        out = []
        for i in range(0, len(sentences), batch_size):
            batch = self.tok(sentences[i : i + batch_size], return_tensors="pt", padding=True,
                             truncation=True, max_length=512).to(self.device)
            # greedy decoding: the attack should be deterministic and reproducible.
            # Cap the output at ~2x the input length: on odd input, MarianMT can otherwise loop
            # ("small small small ...") until it hits the 512-token limit.
            cap = min(512, 2 * int(batch["attention_mask"].sum(dim=1).max()) + 10)
            gen = self.model.generate(**batch, num_beams=1, do_sample=False, max_new_tokens=cap)
            out.extend(self.tok.batch_decode(gen, skip_special_tokens=True))
        return out


def round_trip(texts, fwd, back, batch_size):
    """Translate a list of documents EN -> pivot -> EN, keeping sentence boundaries per document."""
    sents, owner = [], []
    for doc_id, text in enumerate(texts):
        for s in split_sentences(text):
            sents.append(s)
            owner.append(doc_id)
    pivot = fwd(sents, batch_size)
    english = back(pivot, batch_size)
    docs = [[] for _ in texts]
    for doc_id, s in zip(owner, english):
        docs[doc_id].append(s)
    return [" ".join(d) for d in docs]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_dir", required=True, help="folder with gen_table.jsonl from generation_pipeline.py")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--pivot", default="fr", choices=sorted(TRANSLATORS))
    ap.add_argument("--batch_size", type=int, default=64, help="sentences per translation batch")
    ap.add_argument("--limit_rows", type=int, default=-1)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.load(open(os.path.join(args.input_dir, "gen_table_meta.json")))
    rows = [json.loads(l) for l in open(os.path.join(args.input_dir, "gen_table.jsonl"))]
    if args.limit_rows > 0:
        rows = rows[: args.limit_rows]
    print(f"{len(rows)} rows from {args.input_dir}; pivot language: {args.pivot}; device: {device}")

    # lengths are measured with the generator's tokenizer, since that is what the detector counts
    gen_tok = AutoTokenizer.from_pretrained(meta["model_name_or_path"])

    fwd_name, back_name = TRANSLATORS[args.pivot]
    fwd, back = Translator(fwd_name, device), Translator(back_name, device)

    t0 = time.time()
    attacked = round_trip([r["w_wm_output"] for r in rows], fwd, back, args.batch_size)
    print(f"translated in {time.time() - t0:.0f} s")

    for r, a in zip(rows, attacked):
        r["w_wm_output_attacked"] = a
        r["w_wm_output_attacked_length"] = len(gen_tok(a, add_special_tokens=False)["input_ids"])

    os.makedirs(args.output_dir, exist_ok=True)
    meta.update({
        "attack_method": "round_trip_translation",
        "rtt_pivot": args.pivot,
        "rtt_models": [fwd_name, back_name],
        "input_dir": args.input_dir,
        "output_dir": args.output_dir,
        "limit_rows": args.limit_rows,
    })
    json.dump(meta, open(os.path.join(args.output_dir, "gen_table_attacked_meta.json"), "w"), indent=4)
    with open(os.path.join(args.output_dir, "gen_table_attacked.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    ex = rows[0]
    print("\nExample\n  watermarked:", ex["w_wm_output"][:300], "\n  round-trip :", ex["w_wm_output_attacked"][:300])
    print("wrote", args.output_dir)


if __name__ == "__main__":
    main()
