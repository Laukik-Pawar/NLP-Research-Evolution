# Phase 10 Error Analysis

**Inputs:** the saved Qwen zero-shot, Qwen few-shot and Gemini zero-shot prediction files from Phase 6, plus the Phase 10 TF-IDF and rule-baseline predictions. All are scored against the frozen reference set (64 papers / 128 sentences). No model was re-run.
**Files:** `error_cases.csv` (one row per error; 294 rows), `claim_items_all_llms_wrong.csv`, `error_summary.json`.

`heuristic_reason` is produced by rules (for example, "booster word present, but reference says Neutral"). It is a starting hypothesis for manual review, not a confirmed diagnosis. The `manual_reason` column is empty so the team can confirm or correct each reason.

## 1. Technical failures and classification mistakes

| System | Topic: technical | Topic: schema violation | Topic: wrong labels | Claim: technical | Claim: wrong label |
|---|---:|---:|---:|---:|---:|
| Qwen 2.5 3B zero-shot | 0 | 12 (10 "Other"+X, 2 out-of-taxonomy) | 42 | 0 | 21 |
| Qwen 2.5 3B few-shot | 0 | 17 (11 "Other"+X, 6 out-of-taxonomy) | 33 | 0 | 15 |
| Gemini 3.1 Flash Lite zero-shot | 3 (HTTP 503) | 1 ("Other"+X) | 40 | 10 (8×503, 2×504) | 38 |
| TF-IDF + LR (top-1 fallback) | 0 | 0 | 46 | — | — |
| Rule-based lexicon | — | — | — | 0 | 16 |

* **Qwen's topic score is held down mainly by schema violations, not wrong topics.** 17 of 64 few-shot outputs (27%) and 12 of 64 zero-shot outputs (19%) broke the output rules. Most combined "Other" with a substantive label; the rest invented labels such as "Ontology" or "Robustness and security". Constrained decoding, or a single re-prompt on a schema violation, would probably recover many of these. Any such change needs a new run, reported as a separate result.
* **Gemini's failures are mostly infrastructure.** All 10 claim failures are API 503/504 errors, spread across sentences from 2018–2025. One of the two Hedged reference sentences (P6_0282_S2) and 3 of the 13 Strong sentences failed. In the primary scores these failures count as errors, which is correct. A **sensitivity-only** rescoring that drops technical failures raises Gemini's claim accuracy from 0.625 to 0.678 (n = 118). Its macro-F1 barely moves (0.420 → 0.441), so the failures do not explain Gemini's weak claim performance.

## 2. Classification error patterns

**Claim strength**

* **Gemini over-reads confidence.** 28 of its 38 classification errors are Neutral → Strong. 22 of these 28 sentences contain no booster word at all, e.g. method descriptions such as "We apply phrase-based and hierarchical SMT decoders…". Gemini also labels 8 Neutral sentences as Hedged. Its zero-shot prompt sets a lower bar for "Strong" than the annotation guideline does.
* **The rule baseline under-reads confidence.** 10 of its 16 errors are Strong → Neutral. They are implicit claims that use no booster word: "first attempt", "ranked first", "+0.92 BLEU over the strong Transformer". The lexicon cannot see these. The baseline's Strong recall is 0.23.
* **Qwen few-shot sits between the two.** Its errors are balanced (5 Strong→Neutral, 5 Neutral→Strong). It is the only system with Strong-class F1 above 0.5 (0.615).
* **Every LLM got the same 8 sentences wrong** (`claim_items_all_llms_wrong.csv`). Several sit on a guideline boundary, for example:
  * a reported score with no comparison ("achieves a peak accuracy of 76.96%", labelled Neutral because "a score alone is Neutral");
  * a sentence about another system's performance (Grover "surpassed GPT-2 and BERT").

  These are worth discussing during adjudication. Do **not** relabel the frozen set.
* **The Hedged class has only 2 reference sentences**, so no per-class conclusion about Hedged is possible. The targeted pool in the v2 annotation sheets exists to fix this.

**Topics**

* **"Language modeling" accounts for most missed labels** (21 misses across the three LLMs). The reference gives this label to embedding and topic-model papers, e.g. "Fast and Discriminative Semantic Embedding" and "Improving Contextualized Topic Models with Negative Sampling", and the LLMs do not. This is a taxonomy-definition question, not only a model error. It is now an open item in `annotation_protocol.md`.
* **"Evaluation and benchmarks" is the hardest label for every system** (best F1 = 0.34). It is cross-cutting, and annotators and models disagree about when it applies.
* **"Other" is a source of errors in both directions:** Gemini F1 0.55, both Qwen runs 0.00. The Qwen runs either append "Other" to substantive labels (which makes the output invalid) or never use it alone.
* **The TF-IDF baseline is trained on only 50 papers.** It cannot predict "Syntax and parsing", which has zero training positives, and it predicts nothing at all for 55 of 64 papers at the 0.5 threshold. The top-1 fallback rescues micro-F1 (0.43), but macro-F1 stays low (0.19).

## 3. Reproducibility gap found

For outputs rejected by schema validation, the saved `topic_responses.jsonl` files store `raw: ""` and only the validation error. The model's actual text was discarded, so these invalid outputs cannot be inspected now. Future runs should log the raw model text before validation.
