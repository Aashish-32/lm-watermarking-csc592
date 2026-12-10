# Paper notes: "A Watermark for Large Language Models"

Kirchenbauer, Geiping, Wen, Katz, Miers, Goldstein (University of Maryland). ICML 2023, Outstanding
Paper Award. arXiv: https://arxiv.org/abs/2301.10226 (these notes follow v4, May 2024; 13 pages + 9
pages of appendix). Code: https://github.com/jwkirchenbauer/lm-watermarking

These are my study notes for the presentation. Section numbers refer to the paper.

---

## 1. The problem (Sec. 1)

LLM text can be misused (fake news, social media bots, cheating on assignments), and synthetic text
also pollutes future training data. Post-hoc detectors (classifiers like GPTZero) get worse as models
improve and can falsely flag human writers, especially non-native speakers. A watermark puts a
signal into the text on purpose, so detection does not depend on guessing.

What the authors want from a watermark:
- Detect it **without the model** (no weights, no API). Detection can be open-sourced and is cheap.
- Add it to **any existing model without retraining**.
- Detect it from **any contiguous slice** of the text.
- **Can't remove it** without changing a large share of the tokens.
- A **rigorous confidence number** (p-value) for every detection.

**Caveat (Sec. 1.2): low-entropy text can't be watermarked.** If the next tokens are nearly forced
("The quick brown fox jumps over the lazy dog", a for-loop), humans and models write the same thing,
and forcing a different token would ruin quality.

## 2. Hard red list: proof of concept (Sec. 2, Algorithm 1)

For each new token:
1. Run the LM to get probabilities.
2. Hash the **previous token** and use it to seed a random number generator.
3. Split the vocabulary at random into a green half and a red half.
4. Sample **only from the green list**.

**Detection.** Null hypothesis H0: "the text was written with no knowledge of the red list rule."
A human picks green about half the time. Count green tokens |s|_G out of T and compute a one-proportion
z-test:

    z = 2(|s|_G - T/2) / sqrt(T)          (gamma = 1/2)

- Threshold **z > 4** gives a false-positive rate of **3 x 10^-5** (one-sided p-value).
- With the hard rule every token is green, so **16 tokens** are enough to reach z = 4.

**Removal is hard.** T = 1000 tokens and an attacker changes 200 of them. Each change can make at most 2
tokens red: the changed token and the next one, whose list it seeds. So there are at most 400 red
tokens, and 600 stay green. That still gives z ≈ 6.3 (p ≈ 10^-10). In general you need to change about
**a quarter of the tokens** to remove the watermark. An attacker who doesn't know the lists does even
worse: about 200 red tokens from 200 edits.

**Drawback.** It forbids forced continuations. "Barack" → "Obama" may be banned if "Obama" is red.

## 3. Soft watermark: the actual method (Sec. 3, Algorithm 2)

Same hashing, but now:
- The green list has size **gamma·|V|** (gamma = green-list fraction).
- Instead of banning red tokens, **add delta to every green logit** before the softmax.

        p̂_k = exp(l_k + δ) / (Σ_red exp(l_i) + Σ_green exp(l_i + δ))   if k is green
        p̂_k = exp(l_k)     / (same denominator)                         if k is red

Why it works: when one token is far more likely than the rest (low entropy), a boost of +delta
doesn't change the winner, so quality is preserved. When many tokens are close (high entropy), +delta
tips the choice to green. **The watermark adapts to entropy automatically.**

General detection score, for any gamma:

    z = (|s|_G - γT) / sqrt(T γ (1 - γ))

The detector only needs **gamma and the hash function**. It doesn't depend on delta at all (Sec. 9).
So the provider can change delta per context (code vs prose, small vs large model) or change the
sampler without touching the detector. It could even turn the watermark on only for suspicious users.

## 4. Analysis (Sec. 4)

**Spike entropy (Def. 4.1):**

    S(p, z) = Σ_k p_k / (1 + z p_k)

- Lowest value 1/(1+z), when all the mass is on one token.
- Highest value N/(N+z), when the distribution is uniform.
- Roughly, it is a soft count of how many tokens have probability above 1/z. It measures how "spiky"
  the distribution is, and spikes are exactly what weaken the watermark.

**Theorem 4.2 (expected green count).** Let α = e^δ. The modulus is z = (1-γ)(α-1)/(1+(α-1)γ). If the
average spike entropy is at least S*, then:

    E|s|_G  >= γαT S* / (1 + (α-1)γ)
    Var|s|_G <= T · [γαS*/(1+(α-1)γ)] · [1 - γαS*/(1+(α-1)γ)]      (and <= Tγ(1-γ) if γ >= 0.5)

- Example: γ = 1/2, δ = ln 2 gives E >= (2/3)·T·S*.
- Hard rule (δ → ∞): E >= T·S*.
- Proof idea (App. E): bound the chance that one token is green using a random partition and Jensen's
  inequality. Then treat the tokens as independent Bernoullis, sum the means, and bound the variance.

**Worked example (Sec. 4.1).** OPT-1.3B, C4 RealNewsLike, T = 200, γ = 0.5, δ = 2, z = 4 (128 green out
of 200 needed):

| | Value |
|---|---|
| Average spike entropy | 0.807 |
| Green count predicted by the theorem | >= 142.2 |
| Green count actually observed | 159.5 |
| Sensitivity from the bound | 98.6% (σ <= 6.41) |
| Type-II error using the empirical mean | 5.3 x 10^-7 |
| Detected, multinomial sampling | **98.4%** |
| Detected, 4-way beam search | **99.6%** |
| Detected, top 75% by entropy | **100%** |

Misses are low-entropy texts: **memorized text** (the model copies human text it saw in training) or
**templated text** (date/time lists).

**Repeated n-grams (Sec. 4.1).** The lists are pseudo-random, so a repeated bigram such as "Barack Obama"
scores the same way every time. Human text that repeats one green bigram many times could be flagged.
Two fixes:
- Make the hash context h longer.
- Better: count each repeated n-gram only once (score it as neither green nor red and don't add it to
  T). The code's `ignore_repeated_ngrams` option does this.

Skipping repeats also makes detection more sensitive, because repeats are low entropy anyway.

**Theorem 4.3 (quality / perplexity bound).** The expected per-token log-perplexity term is at most
(1 + (α-1)γ) times the original. Maximum entropy and minimum entropy both cost nothing; only medium
entropy costs perplexity.

## 5. Private watermarking (Sec. 5)

- Keep a **secret key K** and use a pseudo-random function F_K (AES, SHA-3). Seed the list from
  F_K(previous **h** tokens). Detection then needs the owner's API, which must be **rate-limited**.
- **Brute-force attack.** By tabulating which tokens follow which context, an attacker could recover the
  lists, but that takes about |V|^(1+h) queries. With h = 1 that's possible; with h >> 1 it's hopeless.
- **Attack amplification.** With the naive rule and h = 5, changing one token re-randomizes the lists of
  the 5 tokens after it: about 2.5 extra red tokens when γ = 0.5. **The trade-off: a bigger h is more
  secure but less robust.** For the naive rule the authors suggest h = 2 or 3.
- **Algorithm 3 (robust private watermark).** The list for s(t) depends on **s(t) itself plus one earlier
  token s(t−i*)**, where i* = argmin_i F_K(s(t), s(t−i)) over the last h tokens.
  - Generation tries candidates from the highest logit down until one is green.
  - If the logit drops by more than δ, it gives up and takes the best red token.
  - Changing one earlier token affects position t with probability only 1/h, so there's **no
    amplification**: one edit costs about one extra red token, and you still get security from a wide
    window.
  - This is the "SelfHash" scheme in the follow-up paper.
- **Multiple keys.** Use k keys, pick one at random per generation, test all k at detection (Bonferroni
  correction). With γ = 0.5, make every word green for exactly k/2 keys so frequency analysis sees no
  bias.

## 6. Experiments (Sec. 6, App. A and C)

**Setup**
- **Model:** OPT-1.3B. The Fig. 1 example uses OPT-6.7B.
- **Implementation:** a HuggingFace `LogitsProcessor`. Lists come from torch's RNG seeded with
  **1 previous token**.
- **Data:** C4 RealNewsLike. Take a random text, cut a fixed number of tokens off the end (that's the
  human "baseline" completion), and use the rest as the prompt.
- **Length:** T = 200 ± 5 tokens, at least 500 generations per setting. Greedy and beam search suppress
  EOS and truncate to 200.
- **Sampling:** multinomial at temperature 0.7, greedy, and 4- or 8-way beam search.
- **Perplexity:** measured by a larger **oracle model, OPT-2.7B**, on the generated tokens only, given the
  prompt.
- **Sweep:** γ ∈ {0.1, 0.25, 0.5, 0.75, 0.9}, δ ∈ {0, 0.5, 1, 2, 5, 10}.

**Findings**
- **Strength vs quality trade-off (Fig. 2).** Smaller γ and bigger δ give a stronger watermark and
  higher perplexity. **γ = 0.1 is Pareto-optimal.**
- **Beam search "irons in" the watermark (Fig. 2 right, Fig. 3c).** With 8 beams the points form an
  almost vertical line: much higher z for almost no perplexity cost. At δ = 2, 8 beams give z > 5 with
  only about **35 tokens**.
- **z grows with T (Fig. 3).** Longer text gives a stronger signal, about sqrt(T).
- **ROC / AUC, multinomial (Fig. 4)**, with the δ = 0 baseline at PPL 5.1:

| δ | γ | AUC | PPL |
|---|---|---|---|
| 10 | 0.5 | 1.000 | 11.6 |
| 10 | 0.25 | 1.000 | 12.4 |
| 5 | 0.5 | 1.000 | 9.1 |
| 5 | 0.25 | 1.000 | 10.7 |
| 2 | 0.5 | 0.998 | 6.2 |
| **2** | **0.25** | **0.998** | **6.6** |
| 1 | 0.5 | 0.985 | 5.4 |
| 1 | 0.25 | 0.989 | 5.5 |

  With beam search every PPL is about 1.2–1.3, because greedy and beam output has very low perplexity.

**Table 2: error rates at z = 4 (multinomial, about 500 samples each)**

| δ | γ | TPR | FNR |
|---|---|---|---|
| 1 | 0.5 | 0.767 | 0.233 |
| 1 | 0.25 | 0.729 | 0.271 |
| 2 | 0.5 | 0.984 | 0.016 |
| **2** | **0.25** | **0.994** | **0.006** |
| 5 | 0.5 | 0.996 | 0.004 |
| 5 | 0.25 | 1.000 | 0.000 |

- 8-beam at δ = 2: 0.992 / 0.994. At δ = 5: 1.000.
- **FPR = 0.0 in every row**; at most one false positive in any run.
- At δ = 2, the most missed is 1.6% (8 of 500).
- At z = 5, TPR drops only slightly; for example δ = 2, γ = 0.25 gives 0.988.

**Fig. 7 / App. C.** The Theorem 4.2 bound is tight for small δ and too pessimistic for large δ.

## 7. Attacks (Sec. 7, App. B)

**Threat model (App. B)**
- The attacker moves second, knows a watermark exists, and can use other models that are **weaker**
  than the watermarked one.
- In public mode the attacker knows the hash and seed. In private mode they know the algorithm but not
  the key.
- Only attacks that keep the quality reasonable count. You can always "remove" the watermark by
  replacing the text with garbage.
- A defense succeeds if removal drags quality down to what a public model could produce anyway.

**Three kinds of edits**
- **Insertion:** add tokens.
- **Deletion:** remove tokens.
- **Substitution:** swap tokens.

Each can also change the lists of the tokens that follow.

**Known attacks**
- **Paraphrasing.**
  - Manual paraphrasing is outside the threat model.
  - Automatic paraphrasing uses a weaker model, so it lowers both watermark strength and fluency.
  - If the attacker had an equally strong model, they wouldn't need the watermarked API.
- **Discreet alterations.** Extra whitespace or misspellings. Fix: normalize the text before hashing.
- **Tokenization attacks.** Changing "\n" to a space can change how the next word splits into tokens
  (V-err-ili-us → Ver-r-ili-us), so more tokens turn red.
- **Homoglyphs and zero-width characters.** Cyrillic look-alike letters split words into many tokens
  ("Lighthouse" goes from 2 tokens to 9). Fix: canonicalize Unicode before detection.
- **Generative attacks.** The strongest known attacks.
  - **The emoji attack (Goodside, 2023):** prompt the model to put an emoji after every word, then
    delete the emojis. Each real word's list was seeded by an emoji, so after deletion the lists the
    detector rebuilds no longer match.
  - Related tricks: "replace every a with e"; "use a Cyrillic i".
  - These need a strong model that can follow the rule, and they waste tokens and context.
  - Defense: fine-tune the model to refuse such requests, the same way RLHF handles other malicious
    prompts.

**Sec. 7.1: T5 span-replacement attack (Fig. 6, Table 8)**
- Setup: γ = 0.5, δ = 2, multinomial sampling, T = 200.
- T5-Large masks and refills random words until ε·T words have been replaced.

| Budget ε | AUC | PPL | TPR at z = 4 |
|---|---|---|---|
| none | 0.998 | 6.3 | 0.984 |
| 0.1 | 0.988 | 13.1 | 0.819 |
| 0.3 | 0.954 | 21.2 | 0.353 |
| 0.5 | 0.838 | 28.4 | 0.094 |
| 0.7 | 0.696 | 33.9 | 0.039 |

- The attack only hurts badly from ε = 0.3, and then perplexity is about 3x worse (about +15 PPL).
- Beam-search text holds up better: TPR 0.652 at ε = 0.3.
- No false positives under attack.

## 8. Other appendix points

- **App. D, multiple watermarks.** Use a public and a private watermark at the same time: take the
  union of the red lists, let the public verify, and keep a private check to catch removal attempts.
- **App. D, selective watermarking.** Turn it on, or raise δ, only for suspicious accounts.
- **App. D, can an attacker tell a watermark is there?** Easy with the hard rule: some token pairs never
  appear. Hard with a soft rule, small δ and a wide h.
- **App. G, factuality (TriviaQA, greedy, γ = 0.5, δ = 2, 50k questions).**
  - Exact match drops by less than 4 points:
    - FLAN-UL2: 0.374 → 0.336
    - BLOOMZ: 0.296 → 0.259
  - z is about 0 because the answers are only 5–10 low-entropy tokens.
  - The authors call this a worst case: short, constrained answers where the watermark can only push
    the model off its best token.
- **Semantic watermarks are out of scope (App. B).** The watermark lives in the tokens, not the
  meaning. An essay a human rewrites from an LLM outline can't be detected.

## 9. Related work (Sec. 8), in one paragraph

- **Older text watermarks** edited syntax trees or used synonym tables (Atallah et al. 2001 onward).
  They hurt quality badly.
- **Neural steganography** (Fang et al. 2017) restricts the model to an "allowed" vocabulary block. That's
  a hard rule, so quality drops. Meteor (Kaptchuk et al. 2021) needs a model shared by sender and
  receiver.
- **Aaronson / OpenAI (2022)** described a biased-sampling scheme with n-gram hashing but gave no
  details.
- **Model watermarking** (protecting the weights against theft) is a different problem.

**What's new here:**
- A soft rule that adapts to entropy.
- Detection that needs no model.
- A rigorous z-test.
- Theory (spike entropy) that predicts strength and quality.

## 10. Open questions the authors list (Sec. 9)

- Which robust hashing rules exist, and when are they provably optimal?
- How do you detect in a stream, or find a short watermarked span inside a long human text?
- Are there tighter sensitivity bounds for large δ and small γ?

---

## How this project lines up with the paper

| | Paper | This project |
|---|---|---|
| Model | OPT-1.3B, oracle OPT-2.7B | Phase 1: same. Phase 2: Llama-3.1-8B and Qwen3-8B-Base (fp16 / 8-bit / 4-bit) |
| Data | C4 RealNewsLike, T = 200 | Same |
| δ = 2, γ = 0.25, z = 4 | TPR 0.994, FPR 0, PPL 6.6 | Phase 1: TPR 0.987, FPR 0, PPL 5.2 → 6.6 |
| Attacks | Emoji (discussed), T5 span replacement (tested) | Round-trip translation EN→FR/DE→EN (z 10.8 → ~6, TPR 83–89%, AUC ~0.99) |
| Not in the paper | — | Quantization (8-bit LLM.int8, 4-bit NF4): no loss of watermark strength |

**Likely presentation questions and where the answer is**
- How does the algorithm work? Sections 2–3 above.
- What's new about it? Sections 1, 3 and 9.
- Hyperparameters? γ, δ, h = 1, z = 4, T = 200, temperature 0.7 (Section 6).
- Dataset? C4 RealNewsLike (Section 6).
- PPL and accuracy numbers? Table 2 and Fig. 4 (Section 6).
- Why is it effective? Spike entropy and Theorem 4.2 (Section 4).
- Complexity? Generation adds O(|V|) per token for the list and the boost, and detection is O(T·|V|)
  (rebuilding each token's green list) with no LM. See `docs/RUNTIME_AND_COMPLEXITY.md`.
