# How the Language of NLP Research Changes Over Time

**CS 584 — Natural Language Processing | Stevens Institute of Technology**

A reproducible NLP research pipeline investigating how research topics, scientific claims, hedging, and technical language evolve across NLP publications using ACL Anthology data, statistical analysis, machine learning, and large language models.

## 1. Project Overview

The project investigates changes in NLP research literature between 2010 and 2025, with the primary longitudinal analysis focusing on 2016–2025.

The research combines:

- Large-scale academic corpus extraction and preprocessing
- Lexical and temporal trend analysis
- Multi-label research topic classification
- Sentence-level scientific claim classification
- Traditional machine learning baselines
- Zero-shot and few-shot LLM evaluation
- Topic–claim relationship analysis
- Venue-standardized statistical analysis
- Error analysis and reproducibility verification

**Project status:** Phases 1–10 computational experiments have been implemented. Historical Phase 9 and Phase 10 saved-results analyses have been reproduced successfully. The expanded AI-assisted, human-reviewed reference dataset, Qwen inference, matched evaluation, error analysis, and reproducibility documentation are complete. Expanded Gemini inference was discontinued due to API reliability issues. Final report validation and expanded fresh-clone verification remain pending.

## 2. Research Questions

1. How have NLP research topics evolved over time?
2. How has the use of hedging and strong-claim language changed?
3. How effectively can traditional machine learning and LLMs classify research topics and scientific claims?
4. How does scientific claim language vary across research topics?
5. Are observed temporal changes robust to publication venue composition and abstract length?
6. What limitations and failure patterns affect automated scientific language classification?

The study investigates descriptive associations rather than causal effects.

## 3. Dataset

The dataset is derived from the ACL Anthology.

| Dataset component | Count |
|---|---:|
| Original XML-derived records | 93,261 |
| Duplicate records removed | 197 |
| Missing or short abstracts removed | 23,890 |
| Non-English records removed | 1,886 |
| Cleaned papers, 2010–2025 | 67,288 |
| Primary corpus, 2016–2025 | 64,583 |
| Phase 8 shared-venue subset | 45,109 |
| Phase 10 harmonized shared-venue subset | 53,413 |
| Pilot annotation papers | 50 |
| Pilot annotation sentences | 100 |
| Frozen reviewed topic evaluation papers | 64 |
| Frozen reviewed claim evaluation sentences | 128 |

The primary analysis focuses on 2016–2025 because earlier years have uneven publication coverage.

### Classification Tasks

**Topic classification**

Multi-label classification using a taxonomy of 15 NLP research topics. The Other label is mutually exclusive with substantive topic labels.

**Claim classification**

- Hedged: Scientific statements expressing uncertainty or qualification.
- Neutral: Descriptive or factual scientific statements.
- Strong: Statements expressing strong assertions or conclusions.

The frozen claim reference contains 113 Neutral, 13 Strong, and 2 Hedged sentences.

## 4. Research Pipeline

```text
ACL Anthology XML
        |
        v
Corpus Extraction and Cleaning
        |
        v
Lexical and Exploratory Analysis
        |
        v
Topic Taxonomy and Annotation
        |
        +--------------------------+
        |                          |
        v                          v
Traditional Baselines       LLM Classification
TF-IDF + Logistic Reg.      Qwen / Gemini
Rule-based Claims           Zero-shot / Few-shot
        |                          |
        +------------+-------------+
                     |
                     v
          Frozen Reference Evaluation
                     |
                     v
           Temporal Trend Analysis
                     |
                     v
           Venue Sensitivity Analysis
                     |
                     v
          Independent Metric Verification
                     |
                     v
          Phase 10 Final-stage Analysis
          - Matched model comparison
          - Topic-claim relationships
          - Statistical robustness
          - Error analysis
          - Reproducibility
```

## 5. Project Phases

| Phase | Description |
|---|---|
| Phase 1 | Corpus extraction, cleaning, and coverage verification |
| Phase 2 | Lexical indicator extraction and exploratory analysis |
| Phase 3 | Pilot annotation and classification taxonomy |
| Phase 4 | Traditional machine learning and rule-based baselines |
| Phase 5 | Qwen and Gemini classification experiments |
| Phase 6 | Reference sampling, reviewed annotations, and frozen evaluation |
| Phase 7 | Annual trends and publication-period comparisons |
| Phase 8 | Publication venue sensitivity analysis |
| Phase 9 | Independent metric recalculation and integrity verification |
| Phase 10 | Matched evaluation, topic–claim analysis, temporal robustness, error analysis, and annotation expansion tooling |

## 6. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Statistical analysis | SciPy |
| Visualization | Matplotlib, Seaborn |
| NLP | Language detection, TF-IDF, lexical rules |
| Local LLM inference | Ollama, Qwen 2.5 3B |
| Cloud LLM inference | Google Gemini API |
| Supporting ML libraries | PyTorch, Transformers |
| Version control | Git, GitHub |
| Research documentation | LaTeX |

## 7. Repository Structure

```text
NLP-Research-Evolution/
|
|-- README.md
|-- requirements.txt
|-- requirements-full.txt
|-- .gitignore
|-- .gitattributes
|-- .env.example
|
|-- scripts/
|   |-- phase1_verify.py
|   |-- phase2_lexical.py
|   |-- phase3_pilot.py
|   |-- phase4_baselines.py
|   |-- phase5_llm.py
|   |-- phase5_gemini.py
|   |-- phase5_gemini_backup.py
|   |-- phase5_prepare_split.py
|   |-- phase5_recalculate.py
|   |-- phase6_annotation_subset.py
|   |-- phase6_freeze_labels.py
|   |-- phase6_sampling.py
|   |-- phase7_claim_trends.py
|   |-- phase7_coverage_audit.py
|   |-- phase7_period_comparison.py
|   |-- phase7_temporal.py
|   |-- phase8_venue_sensitivity.py
|   |-- phase9_final_verification.py
|   |-- phase9_recalculate_metrics.py
|   |-- phase10_annotation_review.py
|   |-- phase10_common.py
|   |-- phase10_matched_evaluation.py
|   |-- phase10_topic_claim_analysis.py
|   |-- phase10_temporal_robustness.py
|   |-- phase10_error_analysis.py
|   |-- phase10_plotstyle.py
|   |-- phase10_reproducibility.py
|   |-- capture_environment.py
|
|-- results/
|   |-- cleaned_corpus.csv
|   |-- counts.json
|   |-- phase2/
|   |-- phase3/
|   |-- phase4/
|   |-- phase5/
|   |-- phase6/
|   |-- phase7/
|   |-- phase8/
|   |-- phase9/
|   |-- phase10/
|   |   |-- annotations/
|   |   |-- comparison/
|   |   |-- topic_claim/
|   |   |-- temporal/
|   |   |-- error_analysis/
|   |   |-- README.md
|   |   |-- reproducibility_checklist.md
|   |-- environment/
|
|-- reports/
|   |-- final_report.tex
|   |-- final_report.pdf
|
|-- acl-anthology/
```

The raw ACL Anthology checkout is needed for rebuilding the corpus, but not for reproducing the computational analysis from existing saved files.

## 8. Installation

### Prerequisites

- Python 3
- Git
- Sufficient memory and storage for corpus analysis
- Ollama, only for new local LLM inference
- Gemini API key, only for new Gemini inference

The integrated computational pipeline was successfully reproduced using Python 3.13.7 on Windows 11.

### Clone the repository

```bash
git clone https://github.com/Laukik-Pawar/NLP-Research-Evolution.git
cd NLP-Research-Evolution
```

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

If PowerShell blocks virtual environment activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### macOS and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The requirements-full.txt file records the installed packages from the Windows reproduction environment. Platform-specific dependency differences may require adjustments.

## 9. Reproduce Existing Research Results

This is the recommended workflow for researchers, reviewers, and teammates.

The following commands reuse the saved corpus, annotations, and LLM predictions. No Gemini API key, GPU, or new LLM inference is required.

Run all commands from the repository root.

### Step 1: Verify Phase 9 results

```bash
python scripts/phase9_recalculate_metrics.py
```

Expected verification:

```text
Qwen zero-shot: MATCHES PREVIOUS: True
Qwen few-shot: MATCHES PREVIOUS: True
Gemini zero-shot: MATCHES PREVIOUS: True
All metrics match: True
```

### Step 2: Matched model evaluation

```bash
python scripts/phase10_matched_evaluation.py
```

### Step 3: Topic–claim relationship analysis

```bash
python scripts/phase10_topic_claim_analysis.py
```

### Step 4: Temporal and venue robustness

```bash
python scripts/phase10_temporal_robustness.py
```

### Step 5: Error analysis

```bash
python scripts/phase10_error_analysis.py
```

### Step 6: Capture the execution environment

```bash
python scripts/capture_environment.py
```

Review the generated environment file and remove machine-specific paths or other unnecessary identifying information before publishing it.

### Step 7: Generate reproducibility documentation

```bash
python scripts/phase10_reproducibility.py
```

This regenerates the reproducibility checklist, including input and output hashes.

These commands may regenerate CSV files, figures, and documentation. Use a separate working branch when reproducing experiments to preserve the original research artifacts.

## 10. Optional: New LLM Inference

### Qwen 2.5 3B

Install Ollama from:

https://ollama.com/

Download the model:

```bash
ollama pull qwen2.5:3b
```

Check the installed model:

```bash
ollama list
```

Inspect the inference script arguments:

```bash
python scripts/phase5_llm.py --help
```

The Qwen inference script supports zero-shot and few-shot evaluation. Specify the appropriate frozen evaluation files, separate few-shot development examples, and a new output directory.

### Gemini

Obtain an API key from Google AI Studio:

https://aistudio.google.com/

Windows PowerShell:

```powershell
$env:GEMINI_API_KEY = "your_api_key"
```

macOS/Linux:

```bash
export GEMINI_API_KEY="your_api_key"
```

Inspect the inference arguments:

```bash
python scripts/phase5_gemini.py --help
```

Never commit API keys or real environment credentials.

New inference may produce different outputs because of model revisions, inference settings, or API behavior. API requests may also incur charges.

The corrected Phase 9 evaluation rules must be applied when scoring new predictions.

### Rebuilding the original corpus

Corpus regeneration requires the ACL Anthology XML source.

The original project contains an ACL Anthology Git reference, but its submodule configuration requires correction before recursive cloning can be relied upon.

Inspect the corpus extraction arguments:

```bash
python scripts/phase1_verify.py --help
```

The extraction script accepts an XML directory and output directory.

For example, after obtaining the appropriate ACL Anthology XML checkout:

```bash
python scripts/phase1_verify.py --xml-dir acl-anthology/data/xml --out results
```

Confirm the XML directory exists before running. Exact historical corpus regeneration also requires the original source revision.

The saved-results workflow does not require this step.

## 11. Matched Model Evaluation

All systems below are evaluated using the same frozen reference set of 64 papers and 128 sentences.

| Model | Topic Micro-F1 | Topic Macro-F1 | Claim Accuracy | Claim Macro-F1 |
|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.4250 | 0.1901 | — | — |
| Rule-based claim classifier | — | — | 0.8750 | 0.6060 |
| Majority-class baseline | — | — | 0.8828 | 0.3126 |
| Qwen 2.5 3B zero-shot | 0.3926 | 0.2701 | 0.8359 | 0.6481 |
| Qwen 2.5 3B few-shot | 0.4654 | 0.3898 | 0.8828 | 0.6113 |
| Gemini 3.1 Flash Lite zero-shot | **0.6239** | **0.6471** | 0.6250 | 0.4203 |

The TF-IDF classifier was trained on 50 pilot papers and uses a top-1 fallback when no label meets the classification threshold.

### Main findings

- Gemini achieved the highest topic classification micro-F1 and macro-F1.
- Qwen zero-shot achieved the highest observed claim classification macro-F1.
- Gemini improved topic micro-F1 over the TF-IDF baseline by approximately 0.20, with a paired-bootstrap 95% confidence interval of approximately 0.08–0.33.
- Neither Qwen condition demonstrated a statistically distinguishable topic micro-F1 improvement over the TF-IDF baseline.
- No evaluated LLM demonstrated a statistically distinguishable claim macro-F1 improvement over the rule-based classifier.
- Majority-class accuracy demonstrates why accuracy alone is insufficient for imbalanced scientific claim classification.

Failed and invalid LLM predictions remain included in the evaluation.

![Matched Model Comparison](results/phase10/comparison/model_comparison.png)

![Claim Confusion Matrices](results/phase10/comparison/claim_confusion_matrices.png)

## 12. Temporal Research Trends

The primary temporal comparison uses two publication periods:

- Earlier period: 2016–2022
- Later period: 2023–2025

The 2023 boundary provides a descriptive comparison following the emergence of widely adopted conversational LLMs in late 2022.

It does not establish a causal relationship.

### Changes in lexical indicator prevalence

| Indicator | Change in Percentage Points |
|---|---:|
| Language modeling | +40.26 |
| Evaluation and benchmarks | +11.98 |
| Reasoning | +10.50 |
| Strong-claim cues | +10.32 |
| Hedging cues | +7.25 |
| Multimodal NLP | +4.78 |
| Machine translation | −4.21 |

These values represent absolute percentage-point changes in paper-level lexical indicator prevalence, rather than relative percentage changes or contextual topic classification rates.

![Annual Research Trends](results/phase10/temporal/annual_trends.png)

## 13. Venue and Temporal Robustness

Phase 10 extends the original temporal analysis by harmonizing publication venue identifiers, restricting comparisons to shared venue families, standardizing venue weights, and examining abstract length.

| Indicator | Crude Change | Shared Venues | Fixed Venue Weights | ACL + EMNLP Main |
|---|---:|---:|---:|---:|
| Language modeling | +40.26 | +41.09 | +38.29 | +46.35 |
| Evaluation and benchmarks | +11.98 | +11.70 | +9.48 | +12.80 |
| Reasoning | +10.50 | +10.95 | +9.89 | +13.27 |
| Hedging cues | +7.25 | +7.51 | +6.73 | +5.83 |
| Multimodal NLP | +4.78 | +5.13 | +4.72 | +5.87 |
| Machine translation | −4.21 | −4.38 | −3.80 | −5.87 |
| Strong-claim cues | +10.32 | +8.92 | +5.50 | +1.72 |

All changes are expressed in percentage points.

### Main findings

The direction of major topic trends and hedging-cue growth remains consistent across the evaluated venue treatments.

However, the increase in strong-claim cues is substantially attenuated when publication venue composition is considered.

The crude increase of 10.32 percentage points decreases to 5.50 percentage points after venue-weight standardization and 1.72 percentage points within ACL and EMNLP main conference volumes.

This demonstrates the importance of accounting for changes in publication composition.

### Abstract length analysis

Average abstract length increased from approximately:

- 6.03 to 6.69 sentences
- 136.34 to 152.67 words

At the sentence level:

- Strong-claim cue prevalence increased by approximately 1.46 percentage points.
- Hedging cue prevalence increased by approximately 0.93 percentage points.

Longer abstracts provide more opportunities for lexical indicator matches. Paper-level and sentence-level prevalence therefore represent different measurements.

### Multiple-testing correction

Benjamini–Hochberg correction was applied to the 16 period-comparison tests.

Thirteen remained statistically significant at the 0.05 threshold. Summarization, question answering, and speech did not.

![Venue-adjusted Trends](results/phase10/temporal/venue_adjusted_trends.png)

## 14. Topic–Claim Relationship Analysis

Phase 10 investigates whether scientific claim language differs across research topics.

Two complementary analyses are performed:

### Reviewed reference analysis

The frozen reviewed dataset contains 64 papers and 128 sentences.

No tested topic-related difference survives multiple-testing correction. The reference dataset is small, particularly for Hedged and Strong claims, limiting statistical power.

### Corpus-scale exploratory analysis

The corpus-scale analysis uses automated topic and claim assignments across 64,583 papers and 410,759 sentences.

The estimated sentence-level prevalence of strong claims increased by approximately 0.28 percentage points overall.

Different patterns were observed across research topics:

- Benchmark and evaluation research: decrease
- Question answering: decrease
- Speech research: increase
- Multimodal NLP: increase

These are exploratory results derived from automated assignments rather than independently verified human labels.

![Topic Claim Heatmap](results/phase10/topic_claim/topic_claim_heatmap.png)

![Topic Claim Period Comparison](results/phase10/topic_claim/topic_claim_period_comparison.png)

## 15. Error Analysis

The error analysis investigates:

- Incorrect topic assignments
- Invalid or out-of-taxonomy topic labels
- Violations of the mutually exclusive Other label
- Incorrect scientific claim classifications
- Technical and API failures
- Rare-class classification difficulties
- Differences between model predictions

### Observed LLM failures

| Model | Topic Failures | Claim Failures |
|---|---:|---:|
| Qwen zero-shot | 12 | 0 |
| Qwen few-shot | 17 | 0 |
| Gemini zero-shot | 4 | 10 |

Gemini frequently misclassified Neutral claims as Strong, while the rule-based classifier missed a substantial proportion of Strong reference claims.

The error analysis highlights the importance of class-specific metrics, structured-output validation, and consistent treatment of failed predictions.

Detailed error records are available in:

[results/phase10/error_analysis/](results/phase10/error_analysis/)

## 16. Evaluation and Reproducibility Rules

The project applies the following evaluation rules:

- All models are evaluated against the same frozen reference for matched comparisons.
- Invalid topic outputs are treated as empty prediction sets.
- Invalid claim outputs are counted as incorrect.
- Failed predictions are not silently excluded.
- Topic evaluation reports micro-F1 and macro-F1.
- Claim evaluation reports accuracy, macro-F1, and per-class F1.
- Paired-bootstrap confidence intervals quantify uncertainty in matched model comparisons.
- Benjamini–Hochberg correction addresses multiple statistical comparisons.
- SHA-256 hashes verify frozen annotation integrity.
- Original reviewed reference files are preserved.

The original Phase 4 pilot baseline metrics and the later matched Phase 10 metrics represent different evaluation protocols and should not be directly conflated.

### Frozen reference files

```text
results/phase6/independent_annotation/
    annotation_manifest.json
    papers_for_review_annotated.csv
    sentences_for_review_annotated.csv
```

### Verify reference integrity

```python
from pathlib import Path
import hashlib
import json

manifest_path = Path(
    "results/phase6/independent_annotation/"
    "annotation_manifest.json"
)

manifest = json.loads(
    manifest_path.read_text(encoding="utf-8")
)

for name, item in manifest["files"].items():
    path = Path(item["path"])
    actual = hashlib.sha256(path.read_bytes()).hexdigest()

    print(
        name,
        "PASS" if actual == item["sha256"] else "FAIL"
    )
```

If a raw hash differs, investigate file contents and line-ending normalization. Do not regenerate the frozen manifest simply to force a successful verification.

## 17. Verified Execution Environment

The integrated computational pipeline was successfully reproduced on November 27, 2026.

| Component | Version |
|---|---|
| Operating system | Windows 11 |
| Architecture | AMD64 |
| Python | 3.13.7 |
| Pandas | 3.1.1 |
| NumPy | 2.5.4 |
| Scikit-learn | 1.9.1 |
| SciPy | 1.18.1 |
| Matplotlib | 3.11.2 |
| Seaborn | 0.13.2 |
| Ollama | 0.40.18 |

### Verification results

- Phase 9 model metrics reproduced successfully.
- Phase 10 matched model evaluation reproduced successfully.
- Topic–claim analysis reproduced successfully.
- Temporal robustness analysis reproduced successfully.
- Error analysis reproduced successfully.
- Both frozen annotation SHA-256 hashes matched exactly.
- Python dependency verification passed.
- Windows subprocess encoding compatibility was corrected.

Regenerated research results differed primarily in line endings and negligible floating-point precision. The reported statistical decisions and conclusions remained unchanged.

Original committed research outputs were retained after verification.

This environment documents the integrated reproduction run, not necessarily the historical environment of every original experiment.

See:

- [Environment records](results/environment/)
- [Reproducibility checklist](results/phase10/reproducibility_checklist.md)

## 18. Expanded Annotation and Model Evaluation

Phase 10 extends the original frozen reference to a larger AI-assisted, human-reviewed evaluation benchmark.

### 18.1 Expanded dataset

| Dataset component | Count |
|---|---:|
| Topic-labelled papers | 400 |
| Claim-labelled sentences | 700 |
| Newly reviewed papers | 336 |
| Newly reviewed sentences | 572 |
| Stratified random sentences | 600 |
| Targeted rare-class sentences | 100 |
| Hedged sentences | 85 |
| Neutral sentences | 563 |
| Strong sentences | 52 |

The original frozen reference of 64 papers and 128 sentences remains unchanged.

New annotations were generated with AI assistance, reviewed by one human annotator, validated against the predefined taxonomy, and frozen before expanded model evaluation.

Independent double annotation was not completed. Consequently, the expanded reference is not presented as an independently annotated human gold standard.

### 18.2 Expanded topic classification results

All systems are evaluated on the same 400 papers.

| Model | Micro-F1 | Macro-F1 | Invalid or Empty Predictions |
|---|---:|---:|---:|
| TF-IDF + LR (strict threshold) | 0.1289 | 0.0722 | 356 |
| TF-IDF + LR (top-1 fallback) | 0.3505 | 0.2262 | 0 |
| Qwen 2.5 3B zero-shot | 0.3287 | 0.2983 | 68 |
| Qwen 2.5 3B few-shot | **0.4000** | **0.4087** | 101 |

Few-shot prompting improves topic micro-F1 by approximately 21.7% and macro-F1 by approximately 37.0% relative to zero-shot prompting.

However, its micro-F1 improvement over the TF-IDF top-1 baseline is not statistically significant under the implemented paired-bootstrap analysis.

### 18.3 Expanded claim classification results

All systems are evaluated on the same 700 sentences.

| Model | Accuracy | Macro-F1 | Hedged F1 | Neutral F1 | Strong F1 |
|---|---:|---:|---:|---:|---:|
| Rule-based lexicon | **0.9014** | **0.8039** | **0.8235** | **0.9391** | **0.6491** |
| Majority-class baseline | 0.8043 | 0.2972 | 0.0000 | 0.8915 | 0.0000 |
| Qwen zero-shot | 0.7343 | 0.5071 | 0.2936 | 0.8382 | 0.3895 |
| Qwen few-shot | 0.7886 | 0.5469 | 0.2459 | 0.8745 | 0.5203 |

The specialized rule-based classifier outperforms both Qwen configurations in claim macro-F1.

The results are conditional on the reference annotation methodology and should not be interpreted as evidence that rule-based classifiers universally outperform LLMs.

### 18.4 Random and targeted claim evaluation

| Model | Random Sample Macro-F1 (600) | Targeted Sample Macro-F1 (100) |
|---|---:|---:|
| Rule-based lexicon | **0.6678** | **0.5782** |
| Majority-class baseline | 0.3164 | 0.1157 |
| Qwen zero-shot | 0.4759 | 0.3682 |
| Qwen few-shot | 0.5050 | 0.3659 |

Targeted rare-class examples were selected using lexical cues and are not representative of natural corpus prevalence. This selection procedure may also favor the rule-based classifier.

### 18.5 Paired statistical comparisons

| Comparison | Metric | Difference | 95% Confidence Interval |
|---|---|---:|---|
| Qwen zero-shot vs. TF-IDF | Topic Micro-F1 | -0.0219 | [-0.0673, 0.0280] |
| Qwen few-shot vs. TF-IDF | Topic Micro-F1 | +0.0495 | [-0.0005, 0.1000] |
| Qwen zero-shot vs. rule-based | Claim Macro-F1 | -0.2968 | [-0.3543, -0.2393] |
| Qwen few-shot vs. rule-based | Claim Macro-F1 | -0.2570 | [-0.3151, -0.1985] |

Neither Qwen configuration demonstrates a statistically distinguishable topic micro-F1 improvement over the TF-IDF baseline.

Both Qwen configurations achieve significantly lower claim macro-F1 than the rule-based classifier under the implemented bootstrap methodology.

### 18.6 Expanded error analysis

| Error category | Qwen Zero-Shot | Qwen Few-Shot |
|---|---:|---:|
| Exact topic-label matches | 72 | 80 |
| Partially correct topic predictions | 87 | 101 |
| Incorrect nonempty topic predictions | 173 | 118 |
| Invalid or failed topic predictions | 68 | 101 |
| Correct claim predictions | 514 | 552 |
| Incorrect valid claim predictions | 185 | 148 |
| Failed claim predictions | 1 | 0 |

Few-shot prompting corrected 34 topic predictions and 60 claim predictions that were incorrect under zero-shot prompting. It also introduced 26 topic regressions and 22 claim regressions.

Neutral-to-Strong misclassifications decreased from 94 to 37, a reduction of approximately 60.6%.

Hedged claim recognition remains challenging, and few-shot prompting increases the number of invalid topic outputs.

### 18.7 Expanded topic–claim relationships

Among the 600 stratified random sentences:

- Neutral: 542 (90.3%)
- Hedged: 33 (5.5%)
- Strong: 25 (4.2%)

No tested topic-related claim-strength association survives Benjamini–Hochberg multiple-testing correction.

These findings do not establish the absence of topic-related differences; they indicate insufficient evidence under the current sample and methodology.

### 18.8 Gemini evaluation scope

Gemini 3.1 Flash Lite remains part of the original frozen 64-paper and 128-sentence comparison.

Expanded Gemini inference was discontinued following recurring API reliability issues. Its incomplete expanded predictions are excluded from the final expanded matched comparison.

The historical and expanded evaluation results are reported separately.

### 18.9 Reproduce expanded results

Run from the repository root:

```bash
python scripts/phase10_matched_evaluation.py --reference v2 --qwen-only
python scripts/phase10_topic_claim_analysis.py --reference v2
python scripts/phase10_error_analysis_v2.py
python scripts/phase10_reproducibility.py
```

These commands reuse frozen annotations and saved model predictions without requiring additional LLM inference, API credentials, or paid services.

### 18.10 Expanded research artifacts

- [Annotation protocol](results/phase10/annotations/annotation_protocol.md)
- [Expanded reference manifest](results/phase10/annotations/reference_v2_manifest.json)
- [Expanded model comparison](results/phase10/comparison_v2_qwen_only/)
- [Expanded error analysis](results/phase10/error_analysis_v2_qwen_only/)
- [Expanded topic–claim analysis](results/phase10/topic_claim_v2/)
- [Reproducibility checklist](results/phase10/reproducibility_checklist.md)

![Expanded Model Comparison](results/phase10/comparison_v2_qwen_only/model_comparison.png)

![Expanded Claim Confusion Matrices](results/phase10/comparison_v2_qwen_only/claim_confusion_matrices.png)

## 19. Research Outputs

| Output | Location |
|---|---|
| Cleaned research corpus | results/cleaned_corpus.csv |
| Frozen evaluation annotations | results/phase6/independent_annotation/ |
| Independently verified metrics | results/phase9/ |
| Matched model comparison | results/phase10/comparison/ |
| Topic–claim analysis | results/phase10/topic_claim/ |
| Temporal robustness | results/phase10/temporal/ |
| Error analysis | results/phase10/error_analysis/ |
| Expanded annotation tooling | results/phase10/annotations/ |
| Environment records | results/environment/ |
| Draft research report | reports/final_report.pdf |
| LaTeX report source | reports/final_report.tex |

## 20. Troubleshooting

| Problem | Recommended Action |
|---|---|
| Missing Python package | Activate the virtual environment and install requirements.txt |
| Broken dependencies | Run python -m pip check |
| PowerShell activation blocked | Use process-scoped execution policy |
| Missing input CSV | Confirm the required saved files exist and run from the repository root |
| Ollama unavailable | Install Ollama if new Qwen inference is required |
| Gemini API errors | Check credentials, quota, and model availability |
| Frozen hash mismatch | Inspect file contents and line-ending differences |
| Minor numerical differences | Compare values within appropriate floating-point tolerances |
| Regenerated plot differences | Check operating system, fonts, and visualization library versions |

## 21. Research Limitations
## 21. Research Limitations

- Earlier ACL Anthology publication coverage is uneven.
- Lexical indicators are imperfect proxies for contextual research topics and scientific claim strength.
- The reference datasets remain limited in size and contain substantial class imbalance.
- AI-assisted annotations may introduce annotation bias and anchoring effects.
- Independent inter-annotator agreement has not been established.
- Potential dependence between AI-assisted annotation and model evaluation cannot be ruled out.
- Lexical selection of targeted rare-class examples may favor the rule-based classifier.
- Sentence-level bootstrap resampling does not explicitly account for within-paper dependence.
- Venue standardization reduces but does not eliminate publication-composition confounding.
- Abstract length affects paper-level lexical prevalence.
- LLM schema failures and API errors influence measured performance.
- Expanded Gemini evaluation remains incomplete.
- Corpus-scale automated topic–claim findings remain exploratory.
- Temporal associations do not establish causation.
- Exact historical corpus regeneration and expanded fresh-clone reproduction remain unverified.

## 22. Future Work

- Conduct independent double annotation and measure inter-annotator agreement.
- Establish a larger independently annotated human reference dataset.
- Complete expanded Gemini evaluation when API reliability permits.
- Evaluate additional LLM architectures and model sizes.
- Improve contextual scientific claim classification.
- Improve structured-output validation and raw-response logging.
- Investigate paper-clustered bootstrap confidence intervals.
- Investigate alternative temporal boundaries.
- Explore additional publication venues and scientific domains.
- Evaluate annotation consistency across research topic categories.
- Complete final report validation and expanded fresh-clone testing.

## 23. Research Team

**Stevens Institute of Technology**

**Course:** CS 584 — Natural Language Processing

- Laukik Pawar
- Shree Shingre
- Mandar Bavdane
- Atharva Raut

## 24. References

- [ACL Anthology](https://aclanthology.org/)
- [Scikit-learn: Machine Learning in Python](https://jmlr.org/papers/v12/pedregosa11a.html)
- [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115)
- [Google Gemini API Documentation](https://ai.google.dev/gemini-api/docs)
- [Ollama](https://ollama.com/)
- [SciPy Documentation](https://docs.scipy.org/doc/scipy/)
- [Benjamini–Hochberg Procedure](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)

## 25. License and Data Usage

This repository contains academic research materials developed as part of CS 584 at Stevens Institute of Technology.

No software license is implied by this README. Consult the original ACL Anthology source terms and confirm redistribution permissions before redistributing research data, annotations, or publication materials.

API credentials and private environment configuration must not be committed.

---

**Academic Research Project | Natural Language Processing | Stevens Institute of Technology | 2026**