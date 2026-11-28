
"""Expanded Phase 10 error analysis — Qwen-only evaluation."""

import json
import pandas as pd
import phase10_common as C

OUT = C.P10 / "error_analysis_v2_qwen_only"
OUT.mkdir(parents=True, exist_ok=True)

# Verify frozen datasets
C.verify_frozen_reference()
C.verify_v2_manifest()

papers, sentences = C.load_reference_v2()

LLM = {
    name: predictions
    for name, predictions in C.load_llm_predictions("v2").items()
    if name.startswith("Qwen")
}

assert len(LLM) == 2
assert len(papers) == 400
assert len(sentences) == 700

topic_rows = []
claim_rows = []


def failure_type(error):
    error = str(error).strip().lower()

    if not error:
        return "invalid_or_empty"

    if any(x in error for x in [
        "503", "504", "429", "timeout",
        "connection", "unavailable", "deadline"
    ]):
        return "technical_failure"

    return "invalid_output_or_other_failure"


for name, (topics, claims) in LLM.items():

    # Verify full prediction coverage
    assert set(papers.paper_id) <= set(topics.paper_id)
    assert set(sentences.sentence_id) <= set(claims.sentence_id)

    # Topic classification
    merged_topics = papers.merge(
        topics,
        on="paper_id",
        how="left",
        validate="1:1"
    )

    for _, row in merged_topics.iterrows():

        gold = set(row["gold_topics"])
        pred = set(C.parse_topics(row["predicted_labels"]))

        error = (
            ""
            if pd.isna(row["error"])
            else str(row["error"])
        )

        if not pred:
            status = failure_type(error)
        elif gold == pred:
            status = "correct"
        elif gold & pred:
            status = "partially_correct"
        else:
            status = "classification_error"

        topic_rows.append({
            "system": name,
            "paper_id": row["paper_id"],
            "year": row["year"],
            "title": row["title"],
            "reference": "; ".join(sorted(gold)),
            "prediction": "; ".join(sorted(pred)),
            "missing_topics": "; ".join(sorted(gold - pred)),
            "extra_topics": "; ".join(sorted(pred - gold)),
            "exact_match": gold == pred,
            "status": status,
            "error": error,
            "source": row["source_y"]
                if "source_y" in row.index
                else row.get("source", "")
        })

    # Claim classification
    merged_claims = sentences.merge(
        claims,
        on="sentence_id",
        how="left",
        validate="1:1"
    )

    for _, row in merged_claims.iterrows():

        gold = row["claim_label"]
        pred = C.clean_claim(row["predicted_label"])

        error = (
            ""
            if pd.isna(row["error"])
            else str(row["error"])
        )

        if pred == C.FAILED:
            status = failure_type(error)
        elif gold == pred:
            status = "correct"
        else:
            status = "classification_error"

        claim_rows.append({
            "system": name,
            "sentence_id": row["sentence_id"],
            "paper_id": row["paper_id"],
            "year": row["year"],
            "sentence": row["sentence"],
            "selection_method": row["selection_method"],
            "reference": gold,
            "prediction": pred,
            "correct": gold == pred,
            "status": status,
            "error": error
        })


topic_df = pd.DataFrame(topic_rows)
claim_df = pd.DataFrame(claim_rows)

topic_df.to_csv(
    OUT / "topic_error_details.csv", index=False
)

claim_df.to_csv(
    OUT / "claim_error_details.csv", index=False
)

# Error summaries
topic_summary = pd.crosstab(
    topic_df["system"], topic_df["status"]
)

claim_summary = pd.crosstab(
    claim_df["system"], claim_df["status"]
)

topic_summary.to_csv(OUT / "topic_error_summary.csv")
claim_summary.to_csv(OUT / "claim_error_summary.csv")

# Claim confusion patterns
claim_errors = claim_df[~claim_df["correct"]]

confusion = (
    claim_errors
    .groupby(["system", "reference", "prediction"])
    .size()
    .reset_index(name="count")
    .sort_values(["system", "count"], ascending=[True, False])
)

confusion.to_csv(
    OUT / "claim_misclassification_patterns.csv",
    index=False
)

# Compare zero-shot and few-shot on identical items
ZERO = "Qwen 2.5 3B zero-shot"
FEW = "Qwen 2.5 3B few-shot"


def compare_modes(df, id_col, correct_col, task):

    pivot = df.pivot(
        index=id_col,
        columns="system",
        values=correct_col
    )

    zero = pivot[ZERO].astype(bool)
    few = pivot[FEW].astype(bool)

    summary = {
        "task": task,
        "both_correct": int((zero & few).sum()),
        "corrected_by_few_shot": int((~zero & few).sum()),
        "regressed_with_few_shot": int((zero & ~few).sum()),
        "both_wrong": int((~zero & ~few).sum())
    }

    both_wrong_ids = pivot.index[~zero & ~few]

    df[df[id_col].isin(both_wrong_ids)].to_csv(
        OUT / f"{task}_both_models_wrong.csv",
        index=False
    )

    return summary


mode_comparison = pd.DataFrame([
    compare_modes(
        topic_df, "paper_id", "exact_match", "topic"
    ),
    compare_modes(
        claim_df, "sentence_id", "correct", "claim"
    )
])

mode_comparison.to_csv(
    OUT / "few_shot_error_comparison.csv",
    index=False
)

# Final audit
summary = {
    "reference": "v2",
    "papers": len(papers),
    "sentences": len(sentences),
    "models": list(LLM),
    "topic_prediction_records": len(topic_df),
    "claim_prediction_records": len(claim_df),
    "gemini_included": False,
    "topic_correctness_definition": "Exact label-set match",
    "annotation_provenance": (
        "Human-reviewed AI-assisted labels; "
        "not independent human ground truth."
    )
}

assert len(topic_df) == 800
assert len(claim_df) == 1400

(OUT / "error_analysis_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n=== TOPIC ERROR SUMMARY ===")
print(topic_summary.to_string())

print("\n=== CLAIM ERROR SUMMARY ===")
print(claim_summary.to_string())

print("\n=== CLAIM MISCLASSIFICATION PATTERNS ===")
print(confusion.to_string(index=False))

print("\n=== FEW-SHOT ERROR COMPARISON ===")
print(mode_comparison.to_string(index=False))

print("\n=== VERIFICATION ===")
print(json.dumps(summary, indent=2))

print("\nSaved:", OUT.resolve())
