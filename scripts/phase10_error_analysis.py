"""Phase 10 / Task 5 — error analysis of saved predictions (no new model calls).

Every non-perfect prediction on the frozen 64/128 reference set is listed in
error_cases.csv with: reference label, predicted label, error type, whether it
is a TECHNICAL failure (API / parsing / schema) or a CLASSIFICATION mistake,
and an automatic `heuristic_reason`. The heuristic reasons are rule-generated
hypotheses (e.g. "booster word present") meant to speed up manual review;
`manual_reason` is left blank for the team to confirm or correct.

Also reports a SENSITIVITY score that drops technical failures. It is not a
replacement for the primary scores, where failures stay in the denominator.

Run from repo root (after phase10_matched_evaluation.py):
    python scripts/phase10_error_analysis.py
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase10_common as C  # noqa: E402

OUT = C.P10 / "error_analysis"
OUT.mkdir(parents=True, exist_ok=True)
CMP = C.P10 / "comparison"
papers, sents = C.load_reference()
p4 = C.load_phase4_rules()
HEDGE = [re.compile(x) for x in p4.HEDGES]
BOOST = [re.compile(x) for x in p4.BOOSTERS]
NUM = re.compile(r"\d+(\.\d+)?\s*(%|points?|bleu|f1|accuracy)|\bbest\b|\bfirst\b|\bimprov", re.I)


def tech_kind(err):
    e = str(err)
    if re.search(r"\b50[34]\b|UNAVAILABLE|DEADLINE", e):
        return "technical: API unavailable / timeout"
    if "Other" in e:
        return "schema: 'Other' combined with substantive label"
    if "Unknown topics" in e:
        return "schema: label outside taxonomy"
    if e and e != "nan":
        return "technical: other (" + e[:60] + ")"
    return ""


def claim_reason(sent, gold, pred):
    s = str(sent).lower()
    h = [r.pattern for r in HEDGE if r.search(s)]
    b = [r.pattern for r in BOOST if r.search(s)]
    if pred == "Strong" and gold == "Neutral":
        return ("booster word present but used descriptively" if b else
                "result/outcome description read as a claim" if NUM.search(s) else
                "over-reads confidence without explicit booster")
    if pred == "Neutral" and gold == "Strong":
        return ("missed booster-marked claim" if b else
                "implicit strong claim (improvement/ranking/'first') without booster word")
    if pred == "Hedged" and gold == "Neutral":
        return ("modal/hedge word used for ability or permission, not uncertainty" if h else
                "over-reads uncertainty without hedge word")
    if gold == "Hedged":
        return "missed hedge" + (" (hedge word present)" if h else "")
    return "other confusion"


rows = []
summary = {}
# ------------------------------------------------------------ LLM topic errors
for name, paths in C.LLM_FILES.items():
    t = papers[["paper_id", "year", "title", "gold_topics"]].merge(pd.read_csv(paths["topics"])[["paper_id", "predicted_labels", "error"]],
                                                                    on="paper_id", how="left")
    c = sents[["sentence_id", "paper_id", "year", "sentence", "claim_label"]].merge(
        pd.read_csv(paths["claims"])[["sentence_id", "predicted_label", "error"]], on="sentence_id", how="left")
    cnt = Counter()
    for r in t.itertuples():
        pred = C.parse_topics(r.predicted_labels)
        gold = r.gold_topics
        if not pred:
            kind = tech_kind(r.error) or "invalid/empty output"
            rows.append({"system": name, "task": "topic", "item_id": r.paper_id, "year": r.year,
                         "text": r.title, "reference": "; ".join(gold), "predicted": "",
                         "error_type": "invalid_prediction", "failure_class": "technical" if kind.startswith("technical") else "schema_violation",
                         "heuristic_reason": kind, "raw_error": str(r.error)[:200]})
            cnt[kind] += 1
            continue
        fn, fp = sorted(set(gold) - set(pred)), sorted(set(pred) - set(gold))
        if fn or fp:
            reason = []
            if fp == ["Other"] or fn == ["Other"]:
                reason.append("disagreement on whether any substantive topic applies")
            if fn and not fp:
                reason.append("under-labelling (missed secondary topic)")
            elif fp and not fn:
                reason.append("over-labelling (extra topic)")
            else:
                reason.append("wrong topic(s)")
            if any(x in ("Evaluation and benchmarks", "Multilingual / low-resource") for x in fn):
                reason.append("missed cross-cutting label")
            rows.append({"system": name, "task": "topic", "item_id": r.paper_id, "year": r.year, "text": r.title,
                         "reference": "; ".join(gold), "predicted": "; ".join(pred),
                         "error_type": "false_negative_and_positive" if fn and fp else "false_negative" if fn else "false_positive",
                         "failure_class": "classification", "heuristic_reason": "; ".join(reason),
                         "missed_labels": "; ".join(fn), "extra_labels": "; ".join(fp)})
            cnt["classification"] += 1
    ccnt = Counter()
    for r in c.itertuples():
        pred = C.clean_claim(r.predicted_label)
        if pred == C.FAILED:
            kind = tech_kind(r.error) or "invalid/empty output"
            rows.append({"system": name, "task": "claim", "item_id": r.sentence_id, "year": r.year, "text": r.sentence,
                         "reference": r.claim_label, "predicted": "", "error_type": "failed_prediction",
                         "failure_class": "technical", "heuristic_reason": kind, "raw_error": str(r.error)[:200]})
            ccnt["technical"] += 1
        elif pred != r.claim_label:
            rows.append({"system": name, "task": "claim", "item_id": r.sentence_id, "year": r.year, "text": r.sentence,
                         "reference": r.claim_label, "predicted": pred, "error_type": f"{r.claim_label}->{pred}",
                         "failure_class": "classification", "heuristic_reason": claim_reason(r.sentence, r.claim_label, pred),
                         "rare_class": r.claim_label in ("Hedged", "Strong")})
            ccnt[f"{r.claim_label}->{pred}"] += 1
    # sensitivity: drop technical failures only
    ok = [C.clean_claim(x) != C.FAILED or "50" not in str(e) for x, e in zip(c.predicted_label, c.error)]
    sub = c[ok]
    sens = C.claim_scores(sub.claim_label.tolist(), [C.clean_claim(x) for x in sub.predicted_label])
    summary[name] = {"topic_issue_counts": dict(cnt), "claim_issue_counts": dict(ccnt),
                     "claim_sensitivity_excluding_technical_failures": {**sens, "n": len(sub)},
                     "technical_failures_hit_rare_class": c[[C.clean_claim(x) == C.FAILED for x in c.predicted_label]].claim_label.value_counts().to_dict()}

# ------------------------------------------------------------ baseline errors
rp = pd.read_csv(CMP / "rule_claim_predictions.csv")
cc = Counter()
for r in rp.itertuples():
    if r.rule_prediction != r.claim_label:
        rows.append({"system": "Rule-based lexicon", "task": "claim", "item_id": r.sentence_id, "year": r.year,
                     "text": r.sentence, "reference": r.claim_label, "predicted": r.rule_prediction,
                     "error_type": f"{r.claim_label}->{r.rule_prediction}", "failure_class": "classification",
                     "heuristic_reason": claim_reason(r.sentence, r.claim_label, r.rule_prediction),
                     "rare_class": r.claim_label in ("Hedged", "Strong")})
        cc[f"{r.claim_label}->{r.rule_prediction}"] += 1
summary["Rule-based lexicon"] = {"claim_issue_counts": dict(cc)}
tf = pd.read_csv(CMP / "tfidf_topic_predictions.csv", keep_default_na=False)
col = "TF-IDF + LR (threshold 0.5, top-1 fallback)"
tc = Counter()
for r in tf.to_dict("records"):
    r = pd.Series(r)
    gold, pred = C.parse_topics(r.topic_labels), C.parse_topics(r[col])
    fn, fp = sorted(set(gold) - set(pred)), sorted(set(pred) - set(gold))
    if fn or fp or not pred:
        rows.append({"system": col, "task": "topic", "item_id": r.paper_id, "year": r.year, "text": r.title,
                     "reference": "; ".join(gold), "predicted": "; ".join(pred),
                     "error_type": "invalid_prediction" if not pred else "false_negative_and_positive" if fn and fp else "false_negative" if fn else "false_positive",
                     "failure_class": "schema_violation" if not pred else "classification",
                     "heuristic_reason": "trained on only 50 pilot papers; label sparsity" if pred else "'Other' combined with substantive label",
                     "missed_labels": "; ".join(fn), "extra_labels": "; ".join(fp)})
        tc["invalid" if not pred else "classification"] += 1
summary[col] = {"topic_issue_counts": dict(tc)}

err = pd.DataFrame(rows)
err["manual_reason"] = ""
err.to_csv(OUT / "error_cases.csv", index=False)

# shared hard cases: claim items every LLM got wrong
wrong = err[(err.task == "claim") & (err.system.isin(C.LLM_FILES)) & (err.failure_class == "classification")]
hard = wrong.groupby("item_id").system.nunique()
hard_ids = hard[hard == len(C.LLM_FILES)].index.tolist()
hard_df = sents[sents.sentence_id.isin(hard_ids)][["sentence_id", "year", "sentence", "claim_label"]]
hard_df.to_csv(OUT / "claim_items_all_llms_wrong.csv", index=False)
per_topic_miss = Counter(l for x in err[(err.task == "topic") & err.system.isin(C.LLM_FILES)].missed_labels.dropna()
                         for l in str(x).split("; ") if l)
summary["topic_labels_most_missed_by_llms"] = dict(per_topic_miss.most_common(8))
summary["claim_items_all_llms_wrong"] = len(hard_ids)
summary["raw_outputs_saved_for_invalid_items"] = False
(OUT / "error_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
print(json.dumps(summary, indent=2, default=str))
print(err.groupby(["system", "task", "failure_class"]).size().to_string())
print(hard_df.to_string(max_colwidth=140))
