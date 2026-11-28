# Topic × Claim-Strength Findings (Phase 10, Task 3)

**Research question.** Are some NLP research topics associated with stronger or more cautious scientific language, and does that association change over time?

The question is answered at two levels. **Their labels are never mixed.**

| Level | Topic labels | Claim labels | Size | Status |
|---|---|---|---|---|
| A | Reviewed reference (Phase 6) | Reviewed reference (Phase 6) | 64 papers / 128 sentences (80 sentences from 2016–2025) | Reviewed reference, small |
| B | Phase 7 keyword indicators (predicted) | Phase 4 rule classifier (predicted) | 64,583 papers / 410,759 abstract sentences, 2016–2025 | Model-predicted, exploratory |

A paper can have several topics, and each of its sentences counts once in every one of them. Topic rows therefore do not add up to the total.

---

## A. Reviewed reference labels

Source files: `topic_claim_joined.csv`, `topic_claim_distribution.csv`, `topic_claim_heatmap.png`, `topic_claim_stacked.png`, `reference_exploratory_tests.csv`.

* Overall, 11.7% of reviewed sentences are not Neutral: 13 Strong (10.2%, 95% Wilson CI 6.0–16.6%) and 2 Hedged (1.6%).
* Among topics with at least 10 reviewed sentences, the share of non-Neutral sentences is highest for:
  * Fairness, bias and ethics: 3/10
  * Multilingual / low-resource: 5/22
  * Machine translation: 6/28
  * Speech: 2/10

  It is lowest for:
  * Information extraction: 0/16
  * Language modeling: 1/22
  * Other: 1/16
* **None of these differences is statistically reliable.** We ran Fisher exact tests of each topic against all other sentences. The smallest unadjusted p is 0.09 (Machine translation and Fairness). After Benjamini–Hochberg correction across the 16 tests, every adjusted p is ≥ 0.72. The confidence intervals overlap heavily; for example, the Strong share is 1–22% for Language modeling and 8–36% for Machine translation.
* **Period comparison (2016–2025 subset only).**
  * 2016–2022: 7 of 56 sentences are non-Neutral (7 Strong, 0 Hedged).
  * 2023–2025: 4 of 24 sentences are non-Neutral (2 Strong, 2 Hedged).
  * Fisher p = 0.73.
  * Every topic × period cell has at most 12 sentences, so every per-topic period comparison is **exploratory only**. The figure marks them that way.

**What this level supports:** a descriptive table with sample sizes. It cannot show that any topic uses stronger or weaker language than another. The minimum-count rule (≥ 10 sentences for a "detailed" cell) leaves 11 topics at the all-years level and **no** topic × period cell. Level A becomes informative only after the v2 annotation is done (Task 1).

---

## B. Corpus-scale, model-predicted labels (exploratory)

Source files: `predicted_topic_claim_distribution.csv`, `topic_claim_largest_changes.csv`, panel B of `topic_claim_period_comparison.png`.

**Classifier error must be considered first.** On the 128 reference sentences, the rule classifier has:
* Strong: precision 0.50, recall 0.23
* Hedged: precision 0.40, recall 1.00 (only 2 Hedged items)

So the classifier under-counts Strong sentences in absolute terms. Corpus-wide it predicts about 7% Strong, against 10% in the reference. It misses implicit claims such as "first …", "ranked first" and "+0.9 BLEU". The comparisons below rest on one assumption: that this bias is roughly stable across periods and topics. That assumption is untested.

### Finding B1 (main, defensible): strong-claim language per sentence barely changed

Across all 2016–2025 abstracts, the predicted Strong share of sentences went from 7.15% to 7.43%:
* +0.28 percentage points (paper-bootstrap 95% CI +0.13 to +0.44).
* The Hedged share went from 3.40% to 3.23% (−0.17 pp, CI −0.27 to −0.05).

Compare this with the paper-level keyword measure from the midterm: +10.32 pp for strong-claim cues and +7.25 pp for hedging cues. Task 4 shows why the two measures disagree:
* **Abstracts got longer.** The mean went from 6.0 to 6.7 sentences (136 → 153 words), so each abstract has more chances to contain any cue word.
* **The venue mix changed.** Within ACL and EMNLP main volumes alone, paper-level strong-cue prevalence rose only +1.7 pp (63.2% → 64.9%).

**Interpretation:** the large midterm rise in "strong-claim cues" mostly reflects how much text is measured and where it was published. It is weak evidence that individual sentences became more assertive.

### Finding B2 (exploratory): topics moved in different directions

Change in the predicted Strong share of sentences, 2023–25 minus 2016–22, in percentage points, with 95% paper-bootstrap CIs:

| Topic (keyword) | Papers 2016–22 → 2023–25 | Strong Δ pp [95% CI] | Hedged Δ pp [95% CI] |
|---|---|---:|---:|
| Evaluation and benchmarks | 3,648 → 7,539 | **−1.78** [−2.18, −1.38] | −0.38 [−0.62, −0.16] |
| Question answering | 1,846 → 1,851 | **−1.30** [−1.94, −0.66] | −0.05 [−0.52, 0.38] |
| Summarization | 1,267 → 1,316 | −0.84 [−1.69, −0.06] | −0.43 [−0.94, 0.08] |
| Language modeling | 4,063 → 17,110 | −0.33 [−0.66, 0.01] | −0.31 [−0.59, −0.02] |
| Reasoning | 1,219 → 4,622 | −0.01 [−0.61, 0.71] | **−0.82** [−1.31, −0.34] |
| *All papers* | 32,223 → 32,360 | +0.28 [0.13, 0.44] | −0.17 [−0.27, −0.05] |
| Multimodal NLP | 896 → 2,445 | +1.00 [0.22, 1.71] | −0.50 [−0.97, 0.03] |
| Speech and spoken language | 815 → 777 | **+1.52** [0.62, 2.44] | −0.10 [−0.80, 0.63] |

* Sentences in benchmark and evaluation papers and in QA papers became *less* Strong-marked. This happened while these topics grew (benchmarks doubled in paper count).
* Language-modeling sentences did **not** become more assertive, even though the topic grew more than fourfold. If anything, the change is slightly negative for both Strong and Hedged.
* Speech and multimodal sentences became more Strong-marked.
* Reasoning sentences became less hedged.

These shifts are small, under 2 pp. They come from a lexicon with low Strong recall, and the CIs do not account for that classification error. A change in what topic keywords capture could also produce them: for example, "benchmark" now appears in many papers whose main contribution is not a benchmark. **Report them as hypotheses to test with the v2 reviewed labels or a better classifier, not as results.**

---

## Bottom line for the report

1. **Defensible:** the midterm's paper-level rise in strong-claim keywords does not appear at the sentence level, because abstract length and venue composition explain most of it. Per sentence, strong-cue language rose by about 1.5 pp using the Phase 7 lexicon (Task 4) and about 0.3 pp using the Phase 4 rule classifier.
2. **Not yet supported:** any claim that a particular topic uses stronger or more hedged language. The reviewed sample is too small (no topic × period cell reaches 10 sentences, and no BH-adjusted test is significant).
3. **Next step:** after the v2 annotations are finalized, re-run this script on the expanded reference. Use only random-sample items for prevalence (targeted items are for classifier evaluation only).
