# Phase 10 — Final-stage Experiments (status 27 Nov 2026)

Everything here was produced from saved files by the `scripts/phase10_*.py` scripts. No model or API was called, and no midterm file was modified. The frozen 64/128 reference is hash-checked on every run.

| Task | Status | Main outputs |
|---|---|---|
| 1. Expand annotations | **Tooling ready; human labelling not started** | `annotations/` |
| 2. Fair baseline vs. LLM comparison | Done on the frozen 64/128 set | `comparison/` |
| 3. Topic × claim relationship | Done (reviewed level + predicted corpus level) | `topic_claim/` |
| 4. Temporal and venue robustness | Done | `temporal/` |
| 5. Error analysis and reproducibility | Done; team to-dos remain (environment capture, confirming reconstructed commands) | `error_analysis/`, `reproducibility_checklist.md`, `scripts/capture_environment.py` |
| Final report | Draft with marked `\TEAM{}` boxes | `reports/final_report.tex` → `reports/final_report.pdf` |

## Headline results

### Task 2: matched comparison (same 64 papers / 128 sentences, failures counted as errors, 95% bootstrap CIs)

| System | Topic micro-F1 | Topic macro-F1 | Claim acc. | Claim macro-F1 |
|---|---:|---:|---:|---:|
| TF-IDF + LR (trained on 50 pilot papers; top-1 fallback) | 0.425 [0.33, 0.54] | 0.190 | — | — |
| Rule-based lexicon | — | — | 0.875 | 0.606 [0.36, 0.77] |
| Majority class (always Neutral) | — | — | **0.883** | 0.313 |
| Qwen 2.5 3B zero-shot | 0.393 | 0.270 | 0.836 | 0.648 [0.42, 0.80] |
| Qwen 2.5 3B few-shot | 0.465 | 0.390 | 0.883 | 0.611 |
| Gemini 3.1 Flash Lite zero-shot | **0.624** [0.54, 0.70] | **0.647** | 0.625 | 0.420 |

* **Topics:** Gemini is the only system that clearly beats the TF-IDF baseline (micro-F1 +0.20, paired-bootstrap CI [+0.08, +0.33]). Neither Qwen run is distinguishable from TF-IDF.
* **Claims:** none of the LLMs is distinguishable from the 10-rule lexicon (paired CIs for macro-F1 differences all include 0). Accuracy is not informative here, because always answering "Neutral" scores 88.3%. Report macro-F1 and per-class F1.
* The Phase 9 LLM numbers are reproduced exactly (the script asserts this).

### Task 4: temporal robustness (2023–25 minus 2016–22, percentage points)

| Indicator | Crude | Shared families* | Fixed-weight standardised | ACL+EMNLP main only | Within-family: same sign / BH-sig. (of 10) |
|---|---:|---:|---:|---:|---|
| Language modeling | +40.3 | +41.1 | +38.3 | +46.4 | 10 / 10 |
| Evaluation & benchmarks | +12.0 | +11.7 | +9.5 | +12.8 | 10 / 9 |
| Reasoning | +10.5 | +11.0 | +9.9 | +13.3 | 10 / 10 |
| Hedging cues | +7.2 | +7.5 | +6.7 | +5.8 | 10 / 10 |
| Multimodal NLP | +4.8 | +5.1 | +4.7 | +5.9 | 10 / 10 |
| Machine translation | −4.2 | −4.4 | −3.8 | −5.9 | 8 / 6 |
| **Strong-claim cues** | **+10.3** | +8.9 | **+5.5** | **+1.7** | 10 / 8 |

\*Venue families harmonised across the pre-2020 Anthology ID change (P→acl, D→emnlp, …). The Phase 8 analysis treated ACL 2017–19 and ACL 2020+ as different families. Harmonising the IDs raises the shared-family subset from 45,109 to 53,413 papers.

* **Robust to venue composition:** the topic trends and the rise in hedging cues hold under all four treatments.
* **Not robust: strong-claim cues.** Holding venue weights fixed roughly halves the change. Inside ACL+EMNLP main volumes it almost vanishes (63.2% → 64.9%). LREC alone moves +26 pp; LREC 2024 was held jointly with COLING.
* **Abstract length:** abstracts grew from 6.0 to 6.7 sentences (136 → 153 words). Per sentence, strong cues rose only +1.5 pp (9.1% → 10.5%) and hedging cues +0.9 pp (3.9% → 4.9%). Standardising for length brings the paper-level changes to +7.1 pp (strong) and +5.6 pp (hedging).
* After BH correction, 13 of the 16 Phase 7 period tests stay significant. Summarization, QA and Speech do not.

### Task 3: topic × claim

See `topic_claim/topic_claim_findings.md`.
* With reviewed labels, no topic difference survives (all BH-adjusted p ≥ 0.72, and no topic × period cell has ≥ 10 sentences).
* With predicted labels at corpus scale, sentence-level strong-claim language barely moved overall (+0.28 pp). It fell in benchmark/evaluation and QA papers and rose in speech and multimodal papers. These are exploratory results.

### Task 1: what still needs people

`annotations/annotation_protocol.md` describes the full workflow. The v2 sheets hold:
* 236 pending random papers and 472 pending random sentences;
* a targeted rare-class pool of 60 Hedged and 40 Strong *candidates*, labelled as targeted and excluded from prevalence estimates;
* blind sheets for annotators A and B (B double-annotates 44 papers and 188 sentences).

The `agreement`, `finalize` and `freeze` commands are tested. Once the labels are frozen, `--reference v2` re-runs Tasks 2 and 3 on the expanded set and keeps the 64/128 results; the steps are in `annotations/annotation_protocol.md` §4. **Caution:** the Phase 3 "annotator A/B" files are identical, so they give no evidence of inter-annotator agreement.

## Integrity notes found during Phase 10

1. **Manifest hash mismatch was a line-ending effect only.** The raw SHA-256 of the frozen CSVs differs from `annotation_manifest.json`, but the CRLF-normalised hashes match exactly. `.gitattributes` now stops Git from rewriting CSV line endings.
2. One pilot training paper (`60277ea4b8c14c57`) is labelled "Multilingual / low-resource; Other", which breaks the "Other is exclusive" rule. For TF-IDF training, "Other" was dropped from that row; this is logged in `comparison/run_summary.json`.
3. Raw LLM text was not saved for outputs that failed schema validation. Fix this in any future run.
