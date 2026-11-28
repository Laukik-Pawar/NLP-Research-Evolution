"""Phase 10 / Task 2 — fair baseline vs. LLM comparison on ONE fixed evaluation set.

Evaluation set: the frozen midterm reference (64 papers / 128 sentences in
results/phase6/independent_annotation/). IDs are frozen to
results/phase10/comparison/eval_set_manifest.json before scoring.

Systems
  * TF-IDF + one-vs-rest logistic regression (topics). Fitted ONLY on the 50
    Phase 3 pilot papers (results/phase3/topics_reviewed.csv). The pilot was
    excluded from the Phase 6 sample; disjointness is asserted below by
    paper_id and by normalised title.
  * Rule-based claim classifier — the exact Phase 4 lexicon, imported from
    scripts/phase4_baselines.py (no training data needed).
  * Majority-class claim reference (always "Neutral"), for context only.
  * Qwen 2.5 3B zero-shot / few-shot and Gemini 3.1 Flash Lite zero-shot —
    saved predictions reused; no new API or model calls.

All failures stay in the denominator (Phase 9 conventions, see phase10_common).
95% CIs: percentile bootstrap over papers / sentences (2,000 resamples, seed 42).

Run from repo root:
    python scripts/phase10_matched_evaluation.py                   # frozen 64/128 (historical)
    python scripts/phase10_matched_evaluation.py --reference v2    # expanded reference

With --reference v2 (after `phase10_annotation_review.py finalize` and `freeze`):
  * outputs go to results/phase10/comparison_v2/ (the 64/128 results are kept);
  * saved Phase 6 predictions are reused, and new LLM predictions are read from
    results/phase10/llm_v2/ (see annotation_protocol.md, section 4);
  * every system is scored on the SAME items: the v2 items that all LLMs have
    a prediction for. Coverage is reported, and v2 items still lacking LLM
    predictions are exported to llm_inputs_v2_*.csv for the next run;
  * claim metrics are also reported separately for random-sample items and
    targeted rare-class items (targeted items are not representative).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase10_common as C  # noqa: E402
import phase10_plotstyle as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--reference", choices=["frozen", "v2"], default="frozen")
ap.add_argument(
    "--qwen-only",
    action="store_true",
    help="Exclude Gemini from the expanded evaluation"
)

ARGS = ap.parse_args()

if ARGS.qwen_only and ARGS.reference != "v2":
    ap.error("--qwen-only requires --reference v2")
V2 = ARGS.reference == "v2"
OUT = C.P10 / (
    "comparison_v2_qwen_only"
    if ARGS.qwen_only
    else ("comparison_v2" if V2 else "comparison")
)
OUT.mkdir(parents=True, exist_ok=True)
N_BOOT = 2000
rng = np.random.default_rng(C.SEED)

# ---------------------------------------------------------------- reference
frozen = C.verify_frozen_reference()
LLM = C.load_llm_predictions(ARGS.reference)

if ARGS.qwen_only:
    LLM = {
        name: predictions
        for name, predictions in LLM.items()
        if name.startswith("Qwen")
    }

    assert len(LLM) == 2, "Expected both Qwen configurations"
coverage = {}
if V2:
    v2_manifest = C.verify_v2_manifest()
    papers, sents = C.load_reference_v2()
    # matched set = items every LLM has a prediction for
    pid = set(papers.paper_id); sid = set(sents.sentence_id)
    for name, (t, c) in LLM.items():
        coverage[name] = {"papers_covered": int(len(pid & set(t.paper_id))),
                          "sentences_covered": int(len(sid & set(c.sentence_id)))}
        pid &= set(t.paper_id); sid &= set(c.sentence_id)
    missing_p = papers[~papers.paper_id.isin(pid)]
    missing_s = sents[~sents.sentence_id.isin(sid)]
    for f in ("llm_inputs_v2_papers.csv", "llm_inputs_v2_sentences.csv"):
        (OUT / f).unlink(missing_ok=True)          # never leave a stale to-do list behind
    if len(missing_p) or len(missing_s):
        # inputs in the format scripts/phase5_llm.py and phase5_gemini.py expect
        missing_p[["paper_id", "year", "title", "abstract", "topic_labels"]].to_csv(
            OUT / "llm_inputs_v2_papers.csv", index=False)
        ms = missing_s.merge(papers[["paper_id", "title"]], on="paper_id", how="left")
        ms[["sentence_id", "paper_id", "year", "title", "sentence", "claim_label"]].to_csv(
            OUT / "llm_inputs_v2_sentences.csv", index=False)
    coverage["v2_reference_papers"] = len(papers); coverage["v2_reference_sentences"] = len(sents)
    coverage["matched_papers"] = len(pid); coverage["matched_sentences"] = len(sid)
    papers_full, sents_full = papers.copy(), sents.copy()
    papers = papers[papers.paper_id.isin(pid)].reset_index(drop=True)
    sents = sents[sents.sentence_id.isin(sid)].reset_index(drop=True)
    print("Coverage:", json.dumps(coverage))
else:
    papers, sents = C.load_reference()
Y = C.topic_matrix(papers["gold_topics"])
gold_c = sents["claim_label"].tolist()

manifest = {
    "evaluation_set": "expanded v2 reference, matched subset" if V2 else "frozen midterm reference (Phase 6)",
    "coverage": coverage,
    "papers": len(papers), "sentences": len(sents),
    "paper_ids": papers["paper_id"].tolist(),
    "sentence_ids": sents["sentence_id"].tolist(),
    "claim_distribution": sents["claim_label"].value_counts().to_dict(),
    "frozen_file_check": frozen,
    "note": "Frozen before any Phase 10 scoring. Original 64/128 results kept as the historical set.",
}
(OUT / "eval_set_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

# ------------------------------------------------------- TF-IDF topic baseline
train = pd.read_csv(C.ROOT / "phase3/topics_reviewed.csv", keep_default_na=False)
norm = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()
assert not set(train.paper_id) & set(papers.paper_id), "LEAKAGE: id overlap"
assert not {norm(t) for t in train.title} & {norm(t) for t in papers.title}, "LEAKAGE: title overlap"
# Training-side cleaning only: one pilot row (60277ea4b8c14c57) is labelled
# "Multilingual / low-resource; Other", which violates the "Other is exclusive"
# rule. Drop "Other" when combined with a substantive label. Logged below.
def train_labels(v):
    labs = [x.strip() for x in str(v).split(";") if x.strip()]
    assert set(labs) <= set(C.TOPICS), v
    return [l for l in labs if l != "Other"] if len(labs) > 1 else labs
train["gold_topics"] = train["topic_labels"].apply(train_labels)
training_fixes = train.loc[train.topic_labels.str.contains("Other") & (train.gold_topics.str.len() > 0)
                           & train.topic_labels.str.contains(";"), "paper_id"].tolist()
assert all(train["gold_topics"])
Ytr = C.topic_matrix(train["gold_topics"])
txt = lambda d: (d.title.astype(str) + " " + d.abstract.astype(str)).tolist()
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)  # Phase 4 settings
Xtr = vec.fit_transform(txt(train))          # fitted on training papers only
Xte = vec.transform(txt(papers))
proba = np.zeros(Y.shape)
untrainable = []
CLFS = {}
for k, lab in enumerate(C.TOPICS):
    y = Ytr[:, k]
    if len(np.unique(y)) < 2:                  # label absent from training data
        proba[:, k] = float(y[0]); untrainable.append(lab); continue
    clf = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=C.SEED)
    clf.fit(Xtr, y)
    CLFS[k] = clf
    proba[:, k] = clf.predict_proba(Xte)[:, 1]


def to_valid_sets(P):
    """Apply Phase 9 validity rules to a binary matrix (Other+X -> invalid)."""
    sets = [[C.TOPICS[j] for j in np.flatnonzero(r)] for r in P]
    return [C.parse_topics("; ".join(s)) for s in sets]


P_thr = (proba >= 0.5).astype(int)
P_top1 = P_thr.copy()
for i in np.flatnonzero(P_top1.sum(1) == 0):   # pre-specified fallback: best label
    P_top1[i, int(np.argmax(proba[i]))] = 1

topic_systems = {
    "TF-IDF + LR (threshold 0.5)": to_valid_sets(P_thr),
    "TF-IDF + LR (threshold 0.5, top-1 fallback)": to_valid_sets(P_top1),
}
base_pred = papers[["paper_id", "year", "title", "topic_labels"]].copy()
for name, sets in topic_systems.items():
    base_pred[name] = ["; ".join(s) for s in sets]
for k, lab in enumerate(C.TOPICS):
    base_pred[f"p::{lab}"] = proba[:, k].round(4)
base_pred.to_csv(OUT / "tfidf_topic_predictions.csv", index=False)

# --------------------------------------------------------- rule claim baseline
p4 = C.load_phase4_rules()
rule = [p4.classify(s) for s in sents.sentence]
claim_systems = {
    "Rule-based lexicon": [r[0] for r in rule],
    "Majority class (Neutral)": ["Neutral"] * len(sents),
}
rp = sents[["sentence_id", "paper_id", "year", "sentence", "claim_label"]].copy()
rp["rule_prediction"] = [r[0] for r in rule]
rp["hedge_matches"] = [r[1] for r in rule]
rp["booster_matches"] = [r[2] for r in rule]
rp.to_csv(OUT / "rule_claim_predictions.csv", index=False)

# ------------------------------------------------------------ saved LLM runs
for name, (t, c) in LLM.items():
    t = papers[["paper_id"]].merge(t, on="paper_id", how="left", validate="1:1")
    c = sents[["sentence_id"]].merge(c, on="sentence_id", how="left", validate="1:1")
    if not V2:
        # the reference stored inside each Phase 6 prediction file must equal the frozen reference
        saved_t = pd.read_csv(C.LLM_FILES[name]["topics"]).set_index("paper_id").loc[papers.paper_id]
        saved_c = pd.read_csv(C.LLM_FILES[name]["claims"]).set_index("sentence_id").loc[sents.sentence_id]
        assert [C.parse_topics(x) for x in saved_t.topic_labels] == list(papers.gold_topics), name
        assert saved_c.claim_label.tolist() == gold_c, name
    topic_systems[name] = [C.parse_topics(x) for x in t.predicted_labels]
    claim_systems[name] = [C.clean_claim(x) for x in c.predicted_label]

# ------------------------------------------------------------------- scoring
def boot_topic(P):
    n = len(Y); res = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        res.append(list(C.topic_scores(Y[idx], P[idx]).values()))
    return np.percentile(np.array(res), [2.5, 97.5], axis=0)


def boot_claim(pred):
    g = np.array(gold_c); p = np.array(pred); n = len(g); res = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        s = C.claim_scores(g[idx].tolist(), p[idx].tolist())
        res.append([s["accuracy"], s["macro_f1"]])
    return np.percentile(np.array(res), [2.5, 97.5], axis=0)


rows, topic_rows, claim_rows = [], [], []
for name, sets in topic_systems.items():
    P = C.topic_matrix(sets)
    s = C.topic_scores(Y, P); ci = boot_topic(P)
    rows.append({"task": "topic", "system": name, "n": len(Y),
                 "micro_f1": s["micro_f1"], "micro_f1_ci_low": ci[0, 0], "micro_f1_ci_high": ci[1, 0],
                 "macro_f1": s["macro_f1"], "macro_f1_ci_low": ci[0, 1], "macro_f1_ci_high": ci[1, 1],
                 "invalid_or_empty_predictions": int(sum(not x for x in sets))})
    pr, rc, f1, sup = precision_recall_fscore_support(Y, P, average=None, zero_division=0)
    for k, lab in enumerate(C.TOPICS):
        topic_rows.append({"system": name, "topic": lab, "support": int(sup[k]),
                           "predicted_positive": int(P[:, k].sum()), "precision": pr[k],
                           "recall": rc[k], "f1": f1[k],
                           "untrainable_in_baseline": name.startswith("TF-IDF") and lab in untrainable})

for name, pred in claim_systems.items():
    s = C.claim_scores(gold_c, pred); ci = boot_claim(pred)
    per = C.claim_prf(gold_c, pred)
    rows.append({"task": "claim", "system": name, "n": len(gold_c),
                 "accuracy": s["accuracy"], "accuracy_ci_low": ci[0, 0], "accuracy_ci_high": ci[1, 0],
                 "macro_f1": s["macro_f1"], "macro_f1_ci_low": ci[0, 1], "macro_f1_ci_high": ci[1, 1],
                 "failed_predictions": s["failures"],
                 **{f"f1_{r['label'].lower()}": r["f1"] for r in per}})
    for r in per:
        claim_rows.append({"system": name, "subset": "all", **r})

if V2:
    # Separate random-sample items (representative) from targeted rare-class candidates.
    sel = sents["selection_method"].astype(str)
    for subset, mask in (("random_sample", sel == "random_stratified_phase6"),
                         ("targeted_rare_class", sel.str.startswith("targeted_keyword"))):
        idx = np.flatnonzero(mask.to_numpy())
        if len(idx) == 0:
            continue
        g_sub = [gold_c[i] for i in idx]
        for name, pred in claim_systems.items():
            p_sub = [pred[i] for i in idx]
            s_ = C.claim_scores(g_sub, p_sub)
            bs = []
            for _ in range(N_BOOT):
                b = rng.integers(0, len(idx), len(idx))
                sc = C.claim_scores([g_sub[i] for i in b], [p_sub[i] for i in b])
                bs.append([sc["accuracy"], sc["macro_f1"]])
            ci = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
            per = C.claim_prf(g_sub, p_sub)
            rows.append({"task": "claim", "subset": subset, "system": name, "n": len(idx),
                         "accuracy": s_["accuracy"], "accuracy_ci_low": ci[0, 0], "accuracy_ci_high": ci[1, 0],
                         "macro_f1": s_["macro_f1"], "macro_f1_ci_low": ci[0, 1], "macro_f1_ci_high": ci[1, 1],
                         "failed_predictions": s_["failures"],
                         **{f"f1_{r['label'].lower()}": r["f1"] for r in per}})
            for r in per:
                claim_rows.append({"system": name, "subset": subset, **r})

comp = pd.DataFrame(rows)
comp["subset"] = comp["subset"].fillna("all") if "subset" in comp else "all"
comp = comp[["task", "subset"] + [c for c in comp.columns if c not in ("task", "subset")]]
comp.to_csv(OUT / "final_model_comparison.csv", index=False)
pd.DataFrame(topic_rows).to_csv(OUT / "topic_per_class_metrics.csv", index=False)
pd.DataFrame(claim_rows).to_csv(OUT / "claim_per_class_metrics.csv", index=False)

# Paired bootstrap: each LLM minus the rule baseline (claims) / TF-IDF top-1 (topics)
paired = []
g = np.array(gold_c)
for name in LLM:
    a = np.array(claim_systems[name]); b = np.array(claim_systems["Rule-based lexicon"])
    diffs = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(g), len(g))
        diffs.append(C.claim_scores(g[idx].tolist(), a[idx].tolist())["macro_f1"]
                     - C.claim_scores(g[idx].tolist(), b[idx].tolist())["macro_f1"])
    obs = C.claim_scores(gold_c, a.tolist())["macro_f1"] - C.claim_scores(gold_c, b.tolist())["macro_f1"]
    paired.append({"task": "claim", "metric": "macro_f1", "system": name, "vs": "Rule-based lexicon",
                   "difference": obs, "ci_low": np.percentile(diffs, 2.5), "ci_high": np.percentile(diffs, 97.5)})
    Pa = C.topic_matrix(topic_systems[name]); Pb = C.topic_matrix(topic_systems["TF-IDF + LR (threshold 0.5, top-1 fallback)"])
    diffs = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(Y), len(Y))
        diffs.append(C.topic_scores(Y[idx], Pa[idx])["micro_f1"] - C.topic_scores(Y[idx], Pb[idx])["micro_f1"])
    obs = C.topic_scores(Y, Pa)["micro_f1"] - C.topic_scores(Y, Pb)["micro_f1"]
    paired.append({"task": "topic", "metric": "micro_f1", "system": name, "vs": "TF-IDF + LR (top-1 fallback)",
                   "difference": obs, "ci_low": np.percentile(diffs, 2.5), "ci_high": np.percentile(diffs, 97.5)})
pd.DataFrame(paired).to_csv(OUT / "paired_bootstrap_differences.csv", index=False)

# Check: reproduced LLM numbers must equal the Phase 9 verified numbers (frozen mode only).
ver = pd.read_csv(C.ROOT / "phase9/independently_verified_metrics.csv") if not V2 else pd.DataFrame(columns=["model"])
alias = {"Qwen zero-shot": "Qwen 2.5 3B zero-shot", "Qwen few-shot": "Qwen 2.5 3B few-shot",
         "Gemini zero-shot": "Gemini 3.1 Flash Lite zero-shot"}
for _, r in ver.iterrows():
    t = comp[(comp.task == "topic") & (comp.system == alias[r.model])].iloc[0]
    c = comp[(comp.task == "claim") & (comp.subset == "all") & (comp.system == alias[r.model])].iloc[0]
    assert abs(t.micro_f1 - r.topic_micro_f1) < 1e-6 and abs(t.macro_f1 - r.topic_macro_f1) < 1e-6
    assert abs(c.accuracy - r.claim_accuracy) < 1e-6 and abs(c.macro_f1 - r.claim_macro_f1) < 1e-6

# ------------------------------------------------------------------- figures
S.apply()
import matplotlib.pyplot as plt  # noqa: E402

claim_names = list(claim_systems)
fig, axes = plt.subplots(2, 3, figsize=(12.5, 8))
for ax, name in zip(axes.flat, claim_names):
    labels_x = C.CLAIMS + ([C.FAILED] if C.FAILED in claim_systems[name] else [])
    cm = confusion_matrix(gold_c, claim_systems[name], labels=C.CLAIMS + [C.FAILED])[:3, :len(labels_x)]
    ax.imshow(cm, cmap=S.SEQ_CMAP, vmin=0, vmax=len(gold_c) * 0.9)
    ax.grid(False)
    ax.set_xticks(range(len(labels_x)), [x if x != C.FAILED else "Failed" for x in labels_x])
    ax.set_yticks(range(3), C.CLAIMS)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > 60 else S.TEXT, fontsize=10)
    s = C.claim_scores(gold_c, claim_systems[name])
    ax.set_title(f"{name}\nacc {s['accuracy']:.3f} · macro-F1 {s['macro_f1']:.3f}", fontsize=10)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Reference")
for ax in axes.flat[len(claim_names):]:
    ax.axis("off")
_dist = sents.claim_label.value_counts()
fig.suptitle(f"Claim-strength confusion matrices — same {len(sents)} reference sentences "
             f"({_dist.get('Neutral', 0)} Neutral / {_dist.get('Strong', 0)} Strong / {_dist.get('Hedged', 0)} Hedged)",
             fontsize=11.5, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "claim_confusion_matrices.png"); plt.close(fig)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
tp = comp[comp.task == "topic"].reset_index(drop=True)
yy = np.arange(len(tp))
for off, met, col in ((-0.18, "micro_f1", S.SERIES[0]), (0.18, "macro_f1", S.SERIES[1])):
    a1.barh(yy + off, tp[met], height=0.34, color=col, label=met.replace("_", "-").replace("f1", "F1"))
    a1.errorbar(tp[met], yy + off, xerr=[tp[met] - tp[met + "_ci_low"], tp[met + "_ci_high"] - tp[met]],
                fmt="none", ecolor=S.TEXT2, elinewidth=1, capsize=2)
a1.set_yticks(yy, tp.system); a1.invert_yaxis(); a1.set_xlim(0, 1)
a1.set_title(f"Topic classification ({len(papers)} papers)"); a1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=2)
cp = comp[(comp.task == "claim") & (comp.subset == "all")].reset_index(drop=True)
yy = np.arange(len(cp))
for off, met, col in ((-0.18, "accuracy", S.SERIES[0]), (0.18, "macro_f1", S.SERIES[1])):
    a2.barh(yy + off, cp[met], height=0.34, color=col, label=met.replace("_", "-").replace("f1", "F1"))
    a2.errorbar(cp[met], yy + off, xerr=[cp[met] - cp[met + "_ci_low"], cp[met + "_ci_high"] - cp[met]],
                fmt="none", ecolor=S.TEXT2, elinewidth=1, capsize=2)
a2.set_yticks(yy, cp.system); a2.invert_yaxis(); a2.set_xlim(0, 1)
a2.set_title(f"Claim strength ({len(sents)} sentences)"); a2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=2)
fig.suptitle(("Matched comparison on the v2 reference (matched subset)" if V2 else "Matched comparison on the frozen reference set") + " — bars are point estimates, whiskers 95% bootstrap CIs",
             fontsize=11.5, fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "model_comparison.png"); plt.close(fig)

# v2: the two baselines need no API, so also score them on the WHOLE v2 reference.
if V2:
    Pf = np.zeros((len(papers_full), len(C.TOPICS)))
    Xf = vec.transform(txt(papers_full))
    for k in range(len(C.TOPICS)):
        Pf[:, k] = CLFS[k].predict_proba(Xf)[:, 1] if k in CLFS else float(Ytr[0, k])
    Bf = (Pf >= 0.5).astype(int)
    for i in np.flatnonzero(Bf.sum(1) == 0):
        Bf[i, int(np.argmax(Pf[i]))] = 1
    Yf = C.topic_matrix(papers_full.gold_topics)
    base_rows = [{"task": "topic", "subset": "all_v2", "system": "TF-IDF + LR (threshold 0.5, top-1 fallback)",
                  "n": len(Yf), **C.topic_scores(Yf, C.topic_matrix(to_valid_sets(Bf)))}]
    rule_full = [p4.classify(x)[0] for x in sents_full.sentence]
    selm = sents_full.selection_method.astype(str)
    for subset, mask in (("all_v2", np.ones(len(sents_full), bool)),
                         ("random_sample", (selm == "random_stratified_phase6").to_numpy()),
                         ("targeted_rare_class", selm.str.startswith("targeted_keyword").to_numpy())):
        g_ = sents_full.claim_label[mask].tolist(); p_ = [rule_full[i] for i in np.flatnonzero(mask)]
        if g_:
            base_rows.append({"task": "claim", "subset": subset, "system": "Rule-based lexicon", "n": len(g_),
                              **C.claim_scores(g_, p_),
                              **{f"f1_{r['label'].lower()}": r["f1"] for r in C.claim_prf(g_, p_)}})
    pd.DataFrame(base_rows).to_csv(OUT / "baselines_full_v2.csv", index=False)
    print(pd.DataFrame(base_rows).round(4).to_string(index=False))

summary = {"untrainable_topic_labels_in_tfidf": untrainable,
           "tfidf_training_papers": len(train),
           "training_label_fixes_other_dropped": training_fixes,
           "reference": ARGS.reference, "coverage": coverage,
           "phase9_numbers_reproduced": (not V2) or "not applicable (v2)"}
(OUT / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
pd.set_option("display.width", 200)
print(comp.round(4).to_string(index=False))
print(pd.DataFrame(paired).round(4).to_string(index=False))
print(summary)
