# Phase 10 Annotation Protocol (v2)
**Final annotation status — 27 November 2026:** The expanded reference dataset has been finalized and frozen, containing 400 topic-labelled papers and 700 claim-labelled sentences. The original 64 papers and 128 sentences remain unchanged. The additional 336 papers and 572 sentences were labelled using AI-assisted annotation followed by human review by Annotator A. Independent double annotation was not performed; therefore, no independent inter-annotator agreement is claimed for the expanded dataset.

## 1. What is in the v2 sheets

| File | Rows | Contents |
|---|---:|---|
| `papers_reviewed_v2.csv` | 400 | 64 frozen reviewed papers + 236 pending random papers (rest of the Phase 6 sample) + 100 pending *targeted parent* papers |
| `sentences_reviewed_v2.csv` | 700 | 128 frozen reviewed sentences + 472 pending random sentences + 100 pending targeted rare-class candidates |
| `annotator_A_*_blind.csv` | all pending | Annotator A's working sheets |
| `annotator_B_*_blind.csv` | double-annotation subset | Annotator B's working sheets (44 papers, 188 sentences) |
| `annotation_agreement.csv` | — | written by `agreement`; currently shows "not computed" for v2 |
| `build_summary.json` | — | counts, seed, and candidate-pool sizes |

The frozen Phase 6 files in `results/phase6/independent_annotation/` are **not modified**. Their content is checked against `annotation_manifest.json` every time a Phase 10 script runs. The check normalises line endings, because the manifest hashes were computed on Windows (CRLF) and a GitHub/zip checkout has LF endings.

### Provenance columns (do not delete)

* `selection_method`
  * `random_stratified_phase6`: part of the original seeded random sample (stratified by year, 2010–2025).
  * `targeted_keyword_hedge` / `targeted_keyword_strong`: a sentence found by searching for the Phase 4 hedge or booster lexicon in 2016–2025 papers that are outside every existing sample. One sentence per paper; 30 hedge and 20 strong candidates per period; seed 42. **The keyword only nominates a candidate. The human label is final.**
  * `targeted_parent_paper`: the source paper of a targeted sentence. Topic labels are optional (`topic_required = False`).
* `review_status`: `reviewed_phase6_frozen`, `pending` or `reviewed_v2` (set by `finalize`).
* `final_label_provenance`: `phase6_frozen_reference`, `double_annotated_agreed`, `adjudicated` or `single_annotator_A`.

**Targeted items are not a representative sample.** Use them to evaluate classifiers on rare classes. Never use them to estimate how common Strong or Hedged language is in the corpus. Report random-sample and targeted results separately (`agreement` already does this).

## 2. Labelling rules

### Topics (multi-label, 15-label taxonomy, `results/phase3/topic_taxonomy.csv`)

Open questions to settle as a team before labelling starts (found in the Phase 10 error analysis):

* **Language modeling scope.** The frozen reference gives `Language modeling` to papers on word embeddings, semantic embeddings and topic models (e.g. P6_0163, P6_0172). The three LLMs almost never do; this label accounts for most of their missed topic labels. Decide whether `Language modeling` means "(pre)trained language models / LM objectives" or "representation learning in general", then write the decision here.
* **Evaluation and benchmarks.** This is a cross-cutting label, and every system scores poorly on it (F1 ≤ 0.34). Decide whether it applies to *any* paper that reports an evaluation, or only to papers whose *contribution* is an evaluation method or benchmark.

Read the title and abstract, then assign **every** label that applies, separated by `; `. Use the exact taxonomy spelling. Use `Other` only when none of the 14 substantive labels applies; it cannot be combined with another label. Do not invent labels. Raise any taxonomy change with the whole team first.

### Claim strength (one label per sentence)

Read the sentence. The paper abstract is in the sheet for context.

| Label | Use when | Example |
|---|---|---|
| **Hedged** | The sentence expresses uncertainty, qualification, or a tentative conclusion | "Our results suggest that the approach may improve performance." |
| **Neutral** | The sentence describes a method, an objective, data, or a factual observation, with no explicit certainty signal. A bare score is Neutral. | "We introduce a dataset for multilingual evaluation." |
| **Strong** | The sentence makes a confident claim about performance, capability, novelty, or impact, including superiority over a baseline | "Our model significantly outperforms previous methods." |

Decision notes:

* Cue words do not decide the label. "Significantly" in "we significantly reduce the vocabulary size" (a design choice) is Neutral. "May" in "users may upload documents" (permission or ability) is Neutral.
* A sentence that reports an improvement over a baseline is Strong, even when the claim is small, e.g. "+0.8 BLEU" (this is consistent with the frozen set).
* "First" or "novel" claims about the paper's own contribution are Strong.
* A sentence with both a hedge and a strong claim gets the label of its main assertion. Write the reason in `notes`.
* A sentence describing other people's work, e.g. "Prior work has shown...", is Neutral unless the authors make their own strong or hedged claim about it.

## 3. Procedure

1. **Build (done).** `python scripts/phase10_annotation_review.py build`. The command refuses to overwrite existing v2 sheets unless `--force` is given.
2. **Independent labelling.** A labels `annotator_A_*_blind.csv`. B labels `annotator_B_*_blind.csv`. The blind sheets are shuffled and do not show `selection_method`, cue words or existing labels. A and B must not discuss items or share sheets until step 4.
3. **Copy labels in.** Paste each label into `annotator_A_topics` / `annotator_B_topics` and `annotator_A_claim` / `annotator_B_claim` in the v2 sheets, joining on `paper_id` / `sentence_id`.
4. **Agreement.** `python scripts/phase10_annotation_review.py agreement` writes:
   * claims: Cohen's κ, percent agreement and the full A×B confusion matrix, for all items, random-only and targeted-only;
   * topics: mean Jaccard similarity, exact-set match, and per-label percent agreement and κ.
5. **Adjudicate.** Discuss every disagreement. Write the agreed label in `adjudicated_topics` / `adjudicated_claim` and the reason in `notes`.
6. **Finalize.** `python scripts/phase10_annotation_review.py finalize` fills `final_*`. A disagreement without an adjudicated label stays unresolved. The command writes `reference_v2_papers.csv` / `reference_v2_sentences.csv` with provenance columns.
7. **Freeze.** `python scripts/phase10_annotation_review.py freeze` hashes the two reference_v2 files into `reference_v2_manifest.json`. Do this before any model is scored on v2. Every Phase 10 script refuses to use v2 if the files change afterwards. The 64/128 results stay as the historical comparison set.

## 4. Re-running the analyses on the expanded reference

**Step 1 — baselines, no API needed:**
```bash
python scripts/phase10_matched_evaluation.py --reference v2
python scripts/phase10_topic_claim_analysis.py --reference v2
```
* Outputs go to `results/phase10/comparison_v2/` and `results/phase10/topic_claim_v2/`. The 64/128 outputs are not touched.
* `baselines_full_v2.csv` scores the TF-IDF and rule baselines on **all** v2 items. Claim results are split into `random_sample` and `targeted_rare_class`.
* The LLM comparison table uses only the items that **every** LLM has a prediction for. Until new runs exist, that is the original 64/128. The script then writes the missing items to `comparison_v2/llm_inputs_v2_papers.csv` and `llm_inputs_v2_sentences.csv`.

**Step 2 — run the LLMs on the missing items (Ollama / API key needed; Gemini may incur charges):**
```powershell
$P = "results/phase10/comparison_v2/llm_inputs_v2_papers.csv"
$S = "results/phase10/comparison_v2/llm_inputs_v2_sentences.csv"
python scripts/phase5_llm.py --topics $P --claims $S --out results/phase10/llm_v2/qwen_zero --mode zero-shot
python scripts/phase5_llm.py --topics $P --claims $S --out results/phase10/llm_v2/qwen_few --mode few-shot --k 3 `
       --dev-topics results/phase5/split/dev_topics.csv --dev-claims results/phase5/split/dev_claims.csv
python scripts/phase5_gemini.py --topics $P --claims $S --out results/phase10/llm_v2/gemini_zero --model gemini-3.1-flash-lite
```
* Use exactly these `--out` folders. The scripts add `zero-shot/qwen2.5_3b/`, `few-shot/qwen2.5_3b/` and `gemini-3.1-flash-lite/`, which is where Phase 10 looks for the predictions.
* Log the command lines and run `python scripts/capture_environment.py` on that machine.
* For Gemini, retry 503/504 failures *before* scoring. After scoring, a failure stays in the denominator.

**Step 3 — re-run the scoring.** Run `python scripts/phase10_matched_evaluation.py --reference v2` again. The matched set grows to every item covered by all three models. Saved Phase 6 predictions are kept for the original 64/128 items.

## 5. Honesty rules (from the project handoff)

* Report inter-annotator agreement only for items that two people actually labelled independently.
* The Phase 3 pilot files `claims_annotator_A.csv` and `claims_annotator_B.csv` (and the topic equivalents) have **identical labels**. Their κ of 1.0 therefore says nothing about independent agreement. It is listed in `annotation_agreement.csv` only to be transparent. Earlier metadata also describes those labels as *user-reviewed AI-generated labels*. Cite them that way.
* Items labelled only by annotator A count as single-annotator labels and must be reported as such.
* Never mix model-predicted labels into these sheets.

## 6. Final annotation methodology and protocol deviations

This section supersedes the earlier planned procedure wherever the two differ.

### 6.1 Final annotation procedure

The expanded annotation process consisted of:

1. Generation of annotation sheets using the existing sampling procedure.
2. AI-assisted initial annotation using the predefined topic taxonomy and claim-strength categories.
3. Validation and correction of annotation formats and taxonomy violations.
4. Human review by Annotator A.
5. Import of reviewed annotations using `phase10_import_reviewed.py`.
6. Finalization using the `--allow-single` option.
7. Freezing of the expanded reference before expanded model evaluation.

The original Phase 6 reference labels were preserved without modification. Newly reviewed labels use the provenance identifier `ai_assisted_human_reviewed_A`.

### 6.2 Final dataset composition

| Dataset component | Count |
|---|---:|
| Total topic-labelled papers | 400 |
| Original frozen papers | 64 |
| Newly reviewed papers | 336 |
| Total claim-labelled sentences | 700 |
| Original frozen sentences | 128 |
| Newly reviewed sentences | 572 |
| Stratified random sentences | 600 |
| Targeted rare-class sentences | 100 |

The final claim-label distribution consists of 85 Hedged, 563 Neutral, and 52 Strong sentences.

Targeted rare-class samples are reported separately and are not used to estimate natural corpus prevalence.

### 6.3 Inter-annotator agreement

The originally proposed independent double-annotation procedure was not completed. Annotator B's working sheets remain unfilled.

Consequently:

- No independent Cohen's kappa is reported for the expanded reference.
- No independent topic-label agreement statistic is reported.
- The identical Phase 3 annotation files are not treated as evidence of independent agreement.
- No independent adjudication is claimed.

### 6.4 Expanded model evaluation

The expanded matched evaluation includes TF-IDF with logistic regression, rule-based claim classification, a majority-class reference, Qwen 2.5 3B zero-shot, and Qwen 2.5 3B few-shot.

Both Qwen configurations have complete prediction-record coverage across 400 papers and 700 sentences. Invalid and failed predictions remain included in the evaluation.

Expanded Gemini inference was discontinued following recurring API reliability issues. Its original evaluation results on 64 papers and 128 sentences are retained as a separate historical comparison.

### 6.5 Methodological limitations

The expanded reference is an AI-assisted, human-reviewed benchmark rather than an independently annotated human gold standard.

AI-generated initial labels may introduce annotation bias, anchoring effects, and potential dependence between annotation and evaluation methods. The absence of a second independent reviewer limits the assessment of annotation reliability.

The targeted claim samples were selected using lexical cues, which may favor the rule-based classifier. Results on the random and targeted subsets must therefore be interpreted separately.

Unresolved taxonomy boundaries, including the scope of Language modeling and Evaluation and benchmarks, remain potential sources of annotation inconsistency.

The statistical analysis uses sentence-level bootstrap resampling and does not explicitly account for dependence between sentences originating from the same paper.

### 6.6 Reproducing the final expanded evaluation

Run the following commands from the repository root using the frozen reference and saved model predictions:

```bash
python scripts/phase10_matched_evaluation.py --reference v2 --qwen-only
python scripts/phase10_topic_claim_analysis.py --reference v2
python scripts/phase10_error_analysis_v2.py
python scripts/phase10_reproducibility.py
```

These commands reproduce the expanded scoring and analysis without requiring additional LLM inference or paid API access.