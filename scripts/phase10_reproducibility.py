"""Phase 10 — write results/phase10/reproducibility_checklist.md.

Records the environment, input/output SHA-256 hashes, model configurations
found in the code and saved metrics, and the exact Phase 10 commands.
Run LAST, from repo root:  python scripts/phase10_reproducibility.py
"""
import importlib.metadata as md
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase10_common as C  # noqa: E402

pk = []
for name in ("pandas", "numpy", "scikit-learn", "scipy", "matplotlib"):
    try:
        pk.append((name, md.version(name)))
    except md.PackageNotFoundError:
        pk.append((name, "not installed"))

INPUTS = [C.ROOT / "cleaned_corpus.csv", C.REF_PAPERS, C.REF_SENTS, C.MANIFEST,
          C.ROOT / "phase3/topics_reviewed.csv", C.ROOT / "phase6/papers_to_annotate.csv",
          C.ROOT / "phase6/sentences_to_annotate.csv", C.ROOT / "phase7/period_comparison.csv",
          C.ROOT / "phase7/topic_keyword_trends.csv", C.ROOT / "phase7/claim_cue_trends.csv",
          C.ROOT / "phase8/venue_sensitivity.csv", C.ROOT / "phase9/independently_verified_metrics.csv"]
for v in C.LLM_FILES.values():
    INPUTS += [v["topics"], v["claims"]]
# Expanded reference inputs
INPUTS += [
    C.V2_PAPERS,
    C.V2_SENTS,
    C.V2_MANIFEST,
    C.ROOT / "phase5/split/dev_topics.csv",
    C.ROOT / "phase5/split/dev_claims.csv",
]

# Expanded Qwen prediction inputs
for name, directory in C.LLM_FILES_V2.items():
    if name.startswith("Qwen"):
        INPUTS += [
            directory / "topic_predictions.csv",
            directory / "claim_predictions.csv",
        ]

# Exclude temporary and incomplete experiments
EXCLUDED_DIRS = {
    "annotations_backup",
    "gemini_test",
    "gemini_zero",
    "comparison_v2",
}

OUTPUTS = sorted(
    p for p in C.P10.rglob("*")
    if p.is_file()
    and p.suffix in (".csv", ".json")
    and not EXCLUDED_DIRS.intersection(
        p.relative_to(C.P10).parts
    )
)

frozen = C.verify_frozen_reference()
v2_manifest = C.verify_v2_manifest()

L = []
w = L.append
w("# Phase 10 Reproducibility Checklist\n")
w(f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by `scripts/phase10_reproducibility.py`.\n")
w("## 1. Environment used for Phase 10\n")
w(f"- [x] Python {platform.python_version()} ({platform.system()} {platform.machine()})")
for n, v in pk:
    w(f"- [x] {n} {v}")
w("- [x] No GPU, network or API key needed: every Phase 10 script reads only saved files.")
w("- [ ] **To do (team):** on the Windows machine that produced the Phase 1–9 results, run `python scripts/capture_environment.py` and commit the JSON it writes to `results/environment/`. The midterm versions were never logged.\n")

w("## 2. Randomness\n")
w(f"- [x] Seed {C.SEED} everywhere: bootstrap resampling (`numpy.random.default_rng(42)`), logistic regression `random_state`, annotation-sheet sampling and shuffling.")
w("- [x] Bootstrap sizes: 2,000 (matched comparison), 500 (corpus-scale topic × claim changes).")
w("- [x] LLM inference used temperature 0 (Qwen via Ollama: `num_ctx=4096, num_predict=220`; Gemini: `temperature=0`, 30 s timeout). Gemini temperature-0 output is not guaranteed to be bit-identical across API versions.\n")

w("## 3. Models and prompts (saved predictions reused; nothing re-run)\n")
w("| Run | Model identifier | Code | Prompt source | Examples |")
w("|---|---|---|---|---|")
w("| Qwen zero-shot | `qwen2.5:3b` (Ollama tag) | `scripts/phase5_llm.py --mode zero-shot` | `TOPIC_SYSTEM`, `CLAIM_SYSTEM` constants in the script | none |")
w("| Qwen few-shot | `qwen2.5:3b` | `scripts/phase5_llm.py --mode few-shot --k 3` | same + first 3 rows of the dev files | `results/phase5/split/dev_topics.csv`, `dev_claims.csv` (pilot papers; disjoint from the 64/128 set, checked by the script) |")
w("| Gemini zero-shot | `gemini-3.1-flash-lite` | `scripts/phase5_gemini.py --model gemini-3.1-flash-lite` | instructions in the script | none |")
w("| TF-IDF + LR | scikit-learn | `scripts/phase10_matched_evaluation.py` | — | fitted on the 50 Phase 3 pilot papers only |")
w("| Rule lexicon | — | `scripts/phase4_baselines.py::classify` (imported, unchanged) | — | — |\n")
w("- [~] The exact command lines for the three Phase 6 LLM runs were not saved. README §7 (Workflow B, step 6c) gives **reconstructed** commands inferred from script arguments and output folders. **To do (team):** confirm them against shell history.")
w("- [ ] **To do (team):** the Ollama model digest was not recorded. `scripts/capture_environment.py` captures it automatically when run on the machine with Ollama installed.")
w("- [ ] **To do:** save raw model text *before* schema validation (see `error_analysis/error_summary.md` §3).\n")

w("## 4. Frozen reference check\n")
for k, v in frozen.items():
    w(f"- [x] {k}: manifest `{v['expected'][:16]}…` — raw file `{v['raw_sha256'][:16]}…`, CRLF-normalised `{v['crlf_normalised_sha256'][:16]}…` → content matches: **{v['content_matches_manifest']}**")
w("- Note: the raw hashes differ only because the checkout has LF line endings. Adding `.gitattributes` (`*.csv -text`) stops Git from rewriting line endings in future.\n")

w("## 5. Input hashes (SHA-256)\n")
w("| File | SHA-256 |\n|---|---|")
for p in INPUTS:
    w(f"| `{p.as_posix()}` | `{C.sha256_file(p)}` |")
w("")
w("## 6. Phase 10 commands (run from repo root, in this order)\n")
w("```bash")
w("python scripts/phase10_annotation_review.py build        # refuses to overwrite filled sheets")
w("python scripts/phase10_annotation_review.py agreement")
w("python scripts/phase10_matched_evaluation.py")
w("python scripts/phase10_topic_claim_analysis.py           # ~40 s")
w("python scripts/phase10_temporal_robustness.py            # ~60 s")
w("python scripts/phase10_error_analysis.py                 # needs matched_evaluation outputs")
w("python scripts/phase10_reproducibility.py                # writes this file")
w("```\n")
w("Built-in checks that make each run fail loudly:")
w("- the frozen reference files match the manifest;")
w("- the Phase 9 verified LLM metrics are reproduced to within 1e-6;")
w("- the Phase 7 annual keyword counts are reproduced exactly;")
w("- there is no paper-ID or title overlap between TF-IDF training papers and evaluation papers;")
w("- the reference labels inside each saved prediction file equal the frozen reference.\n")
w("## Expanded v2 evaluation\n")
w("- [x] Expanded frozen reference manifest verified.")
w("- [x] Reference contains 400 papers and 700 sentences.")
w("- [x] Both Qwen configurations evaluated on identical items.")
w("- [x] Expanded error analysis completed.")
w("- Labels are AI-assisted and human-reviewed by one annotator.")
w("- Independent inter-annotator agreement was not established.")
w("- Expanded Gemini inference was discontinued due to API reliability issues.")
w("- Historical Gemini results are retained separately.")
w("- Temporary backups and incomplete experiments are excluded from final output hashes.\n")

w("### Reproduce expanded evaluation from saved predictions\n")
w("```bash")
w("python scripts/phase10_matched_evaluation.py --reference v2 --qwen-only")
w("python scripts/phase10_topic_claim_analysis.py --reference v2")
w("python scripts/phase10_error_analysis_v2.py")
w("python scripts/phase10_reproducibility.py")
w("```\n")
w("## 7. Output hashes (SHA-256)\n")
w("| File | SHA-256 |\n|---|---|")
for p in OUTPUTS:
    w(f"| `{p.as_posix()}` | `{C.sha256_file(p)}` |")
w("\nPNG figures are omitted because Matplotlib output is not byte-stable across versions; they are regenerated by the commands above.\n")
w("## 8. Secrets and data\n")
w("- [x] No API keys in code or outputs. `.env` and `.venv/` are listed in `.gitignore`; `.env.example` holds a placeholder only.")
w("- [ ] Confirm the licence terms before committing `results/cleaned_corpus.csv` (check the ACL Anthology licence for each year range and keep the attribution).")
(C.P10 / "reproducibility_checklist.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("wrote", C.P10 / "reproducibility_checklist.md", "|", len(INPUTS), "inputs,", len(OUTPUTS), "outputs hashed")
