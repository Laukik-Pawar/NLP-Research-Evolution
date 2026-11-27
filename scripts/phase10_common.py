"""Shared constants and helpers for Phase 10 scripts.

Run every Phase 10 script from the repository root, e.g.
    python scripts/phase10_matched_evaluation.py

Scoring conventions are identical to scripts/phase9_recalculate_metrics.py:
  * an invalid / empty topic prediction is scored as an empty label set
    (it stays in the denominator and is counted as a failure);
  * a failed / invalid claim prediction is mapped to a sentinel that can
    never match a reference label, so it counts as an error.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer

ROOT = Path("results")
P10 = ROOT / "phase10"
SEED = 42

TOPICS = [
    "Machine translation", "Summarization", "Question answering", "Reasoning",
    "Dialogue systems", "Information extraction", "Sentiment and opinion",
    "Syntax and parsing", "Language modeling", "Multilingual / low-resource",
    "Fairness, bias and ethics", "Evaluation and benchmarks", "Multimodal NLP",
    "Speech and spoken language", "Other",
]
CLAIMS = ["Hedged", "Neutral", "Strong"]
FAILED = "__FAILED__"

# Frozen midterm reference set (do not modify these files).
REF_PAPERS = ROOT / "phase6/independent_annotation/papers_for_review_annotated.csv"
REF_SENTS = ROOT / "phase6/independent_annotation/sentences_for_review_annotated.csv"
MANIFEST = ROOT / "phase6/independent_annotation/annotation_manifest.json"

LLM_FILES = {
    "Qwen 2.5 3B zero-shot": {
        "topics": ROOT / "phase6/qwen_zero/zero-shot/qwen2.5_3b/qwen_zero_topic_predictions.csv",
        "claims": ROOT / "phase6/qwen_zero/zero-shot/qwen2.5_3b/qwen_zero_claim_predictions.csv",
    },
    "Qwen 2.5 3B few-shot": {
        "topics": ROOT / "phase6/qwen_few/few-shot/qwen2.5_3b/qwen_few_topic_predictions.csv",
        "claims": ROOT / "phase6/qwen_few/few-shot/qwen2.5_3b/qwen_few_claim_predictions.csv",
    },
    "Gemini 3.1 Flash Lite zero-shot": {
        "topics": ROOT / "phase6/gemini_zero/gemini-3.1-flash-lite/gemini_zero_topic_predictions.csv",
        "claims": ROOT / "phase6/gemini_zero/gemini-3.1-flash-lite/gemini_zero_claim_predictions.csv",
    },
}


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_crlf(path) -> str:
    """Hash after normalising line endings to CRLF.

    The frozen manifest was written on Windows (CRLF). A GitHub checkout or
    zip download usually has LF endings, which changes the raw hash without
    changing the content. Normalising makes the check platform-independent.
    """
    b = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return hashlib.sha256(b).hexdigest()


def verify_frozen_reference() -> dict:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    out = {}
    for key, path in (("papers", REF_PAPERS), ("sentences", REF_SENTS)):
        expected = manifest["files"][key]["sha256"]
        raw, crlf = sha256_file(path), sha256_crlf(path)
        ok = expected in (raw, crlf)
        out[key] = {"expected": expected, "raw_sha256": raw,
                    "crlf_normalised_sha256": crlf, "content_matches_manifest": ok}
        if not ok:
            raise RuntimeError(f"Frozen reference {path} does not match manifest")
    return out


def parse_topics(value) -> list[str]:
    """Phase 9 rules: unknown, duplicate or 'Other'+X sets are invalid -> []."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or not str(value).strip():
        return []
    labels = [x.strip() for x in str(value).split(";") if x.strip()]
    if (any(l not in TOPICS for l in labels) or len(labels) != len(set(labels))
            or ("Other" in labels and len(labels) > 1)):
        return []
    return labels


def topic_matrix(label_lists):
    mlb = MultiLabelBinarizer(classes=TOPICS)
    mlb.fit([TOPICS])
    return mlb.transform(label_lists)


def clean_claim(x) -> str:
    return x if isinstance(x, str) and x in CLAIMS else FAILED


def claim_prf(gold, pred):
    rows = []
    for c in CLAIMS:
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        rows.append({"label": c, "support": sum(g == c for g in gold),
                     "predicted": sum(p == c for p in pred),
                     "precision": prec, "recall": rec, "f1": f1})
    return rows


def claim_scores(gold, pred):
    per = claim_prf(gold, pred)
    return {"accuracy": float(np.mean([g == p for g, p in zip(gold, pred)])),
            "macro_f1": float(np.mean([r["f1"] for r in per])),
            "failures": int(sum(p == FAILED for p in pred))}


def topic_scores(Y, P):
    from sklearn.metrics import f1_score
    return {"micro_f1": float(f1_score(Y, P, average="micro", zero_division=0)),
            "macro_f1": float(f1_score(Y, P, average="macro", zero_division=0))}


def load_phase4_rules():
    """Import the exact rule-based claim classifier used in Phase 4."""
    spec = importlib.util.spec_from_file_location(
        "phase4_baselines", Path("scripts/phase4_baselines.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_reference():
    papers = pd.read_csv(REF_PAPERS, keep_default_na=False)
    sents = pd.read_csv(REF_SENTS, keep_default_na=False)
    assert len(papers) == 64 and len(sents) == 128
    papers["gold_topics"] = papers["topic_labels"].apply(parse_topics)
    assert all(papers["gold_topics"]), "empty reference topic set"
    assert set(sents["claim_label"]) <= set(CLAIMS)
    return papers, sents


def period_of(year: int) -> str | None:
    if 2016 <= year <= 2022:
        return "2016-2022"
    if 2023 <= year <= 2025:
        return "2023-2025"
    return None


def wilson(x: int, n: int, z: float = 1.959964):
    """Wilson score interval for a binomial proportion (returns fractions)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = x / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def bh_adjust(pvals):
    """Benjamini-Hochberg FDR-adjusted p-values (same as statsmodels fdr_bh)."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(adj, 1.0)
    return out


# ------------------------------------------------------------------ v2 reference
V2_DIR = P10 / "annotations"
V2_PAPERS = V2_DIR / "reference_v2_papers.csv"
V2_SENTS = V2_DIR / "reference_v2_sentences.csv"
V2_MANIFEST = V2_DIR / "reference_v2_manifest.json"
LLM_V2_DIR = P10 / "llm_v2"
# Where new LLM predictions for v2 items are expected (layout written by
# scripts/phase5_llm.py and scripts/phase5_gemini.py with the commands in
# results/phase10/annotations/annotation_protocol.md, section 4).
LLM_FILES_V2 = {
    "Qwen 2.5 3B zero-shot": LLM_V2_DIR / "qwen_zero/zero-shot/qwen2.5_3b",
    "Qwen 2.5 3B few-shot": LLM_V2_DIR / "qwen_few/few-shot/qwen2.5_3b",
    "Gemini 3.1 Flash Lite zero-shot": LLM_V2_DIR / "gemini_zero/gemini-3.1-flash-lite",
}


def verify_v2_manifest():
    if not V2_MANIFEST.exists():
        raise SystemExit("No reference_v2_manifest.json — run "
                         "`python scripts/phase10_annotation_review.py freeze` first.")
    m = json.loads(V2_MANIFEST.read_text(encoding="utf-8"))
    for key, path in (("papers", V2_PAPERS), ("sentences", V2_SENTS)):
        if m["files"][key]["sha256"] not in (sha256_file(path), sha256_crlf(path)):
            raise SystemExit(f"{path} changed after it was frozen. Re-freeze deliberately or restore it.")
    return m


def load_reference_v2():
    """Finalised v2 reference: frozen 64/128 + new human-reviewed items.

    Keeps `selection_method` and `final_label_provenance` so callers can
    separate random-sample items from targeted rare-class candidates.
    """
    verify_v2_manifest()
    papers = pd.read_csv(V2_PAPERS, keep_default_na=False)
    sents = pd.read_csv(V2_SENTS, keep_default_na=False)
    papers["gold_topics"] = papers["topic_labels"].apply(parse_topics)
    bad = papers.loc[papers.gold_topics.str.len() == 0, "paper_id"].tolist()
    if bad:
        raise SystemExit(f"Invalid topic labels in v2 reference: {bad[:10]}")
    assert set(sents["claim_label"]) <= set(CLAIMS)
    return papers, sents


def load_llm_predictions(kind: str):
    """Return {system: (topic_df, claim_df)} with columns id, predicted, error.

    kind='frozen': the saved Phase 6 runs only.
    kind='v2'    : Phase 6 runs PLUS any new v2 runs found under results/phase10/llm_v2/.
                   For the same item, the Phase 6 prediction is kept (it is the
                   historical record).
    """
    out = {}
    for name, paths in LLM_FILES.items():
        t = pd.read_csv(paths["topics"])[["paper_id", "predicted_labels", "error"]]
        c = pd.read_csv(paths["claims"])[["sentence_id", "predicted_label", "error"]]
        t["source"] = "phase6_saved"; c["source"] = "phase6_saved"
        if kind == "v2":
            d = LLM_FILES_V2[name]
            for fn, df_name in (("topic_predictions.csv", "t"), ("claim_predictions.csv", "c")):
                f = d / fn
                if f.exists():
                    new = pd.read_csv(f)
                    if df_name == "t":
                        new = new[["paper_id", "predicted_labels", "error"]].assign(source="phase10_v2_run")
                        t = pd.concat([t, new[~new.paper_id.isin(t.paper_id)]], ignore_index=True)
                    else:
                        new = new[["sentence_id", "predicted_label", "error"]].assign(source="phase10_v2_run")
                        c = pd.concat([c, new[~new.sentence_id.isin(c.sentence_id)]], ignore_index=True)
        out[name] = (t, c)
    return out
