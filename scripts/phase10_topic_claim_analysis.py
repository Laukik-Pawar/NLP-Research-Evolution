"""Phase 10 / Task 3 — contextual topic x claim-strength relationship.

Part A (REFERENCE LABELS ONLY): joins the frozen reviewed topic labels (64
papers) with the frozen reviewed claim labels (128 sentences) on paper_id.
A sentence inherits ALL topic labels of its paper, so one sentence can count
toward several topic groups; topic rows therefore do not sum to 128.

Part B (MODEL-PREDICTED LABELS, EXPLORATORY): applies the Phase 4 rule-based
claim classifier to every abstract sentence of the 2016-2025 corpus and the
Phase 7 keyword topic indicators to every paper. These labels are predictions,
kept in separate files with a `label_source` column, and are never mixed with
the reviewed reference labels.

Run from repo root:
    python scripts/phase10_topic_claim_analysis.py                  # frozen 64/128 + Part B
    python scripts/phase10_topic_claim_analysis.py --reference v2   # Part A on the expanded reference

With --reference v2, only RANDOM-SAMPLE sentences (selection_method =
random_stratified_phase6) are used, because targeted rare-class candidates
would inflate Strong/Hedged prevalence. Outputs go to results/phase10/topic_claim_v2/.
Part B does not depend on the reference labels and runs only in frozen mode.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase10_common as C  # noqa: E402
import phase10_plotstyle as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--reference", choices=["frozen", "v2"], default="frozen")
V2 = ap.parse_args().reference == "v2"
OUT = C.P10 / ("topic_claim_v2" if V2 else "topic_claim")
OUT.mkdir(parents=True, exist_ok=True)
SRC = "reviewed_reference_v2_random_sample" if V2 else "reviewed_reference_phase6"
MIN_N = 10          # minimum reviewed sentences for a non-exploratory cell
S.apply()
import matplotlib.pyplot as plt  # noqa: E402

# =========================================================== Part A: reference
C.verify_frozen_reference()
if V2:
    papers, sents = C.load_reference_v2()
    n_all = len(sents)
    sents = sents[sents.selection_method == "random_stratified_phase6"].reset_index(drop=True)
    no_topic = sorted(set(sents.paper_id) - set(papers.paper_id))
    sents = sents[~sents.paper_id.isin(no_topic)].reset_index(drop=True)
    print(f"v2: {n_all} reviewed sentences, {len(sents)} random-sample sentences with paper topics used; "
          f"{len(no_topic)} papers lacked final topic labels")
else:
    papers, sents = C.load_reference()
j = sents.merge(papers[["paper_id", "gold_topics"]], on="paper_id", how="left", validate="m:1")
assert j.gold_topics.notna().all()
j["topic_labels"] = j.gold_topics.apply("; ".join)
j["period"] = j.year.apply(C.period_of)
j["label_source"] = SRC
joined = j[["paper_id", "year", "period", "topic_labels", "sentence_id", "sentence",
            "claim_label", "label_source"]]
joined.to_csv(OUT / "topic_claim_joined.csv", index=False)

long = j.explode("gold_topics").rename(columns={"gold_topics": "topic"})


def dist(df, keys):
    rows = []
    for k, g in df.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        n = len(g)
        rec = dict(zip(keys, k))
        rec.update({"papers": g.paper_id.nunique(), "sentences": n})
        for c in C.CLAIMS:
            x = int((g.claim_label == c).sum())
            lo, hi = C.wilson(x, n)
            rec.update({f"n_{c.lower()}": x, f"pct_{c.lower()}": 100 * x / n,
                        f"pct_{c.lower()}_ci_low": 100 * lo, f"pct_{c.lower()}_ci_high": 100 * hi})
        nn = n - rec["n_neutral"]
        rec["pct_non_neutral"] = 100 * nn / n
        rec["reliability"] = "detailed" if n >= MIN_N else "exploratory (n<%d)" % MIN_N
        rows.append(rec)
    return pd.DataFrame(rows)


overall = dist(j.assign(topic="ALL REVIEWED SENTENCES"), ["topic"])
by_topic = dist(long, ["topic"])
by_topic = pd.concat([overall, by_topic.sort_values("sentences", ascending=False)])
by_topic.insert(0, "scope", "all years 2010-2025")

lp = long[long.period.notna()]
by_tp = dist(lp, ["topic", "period"])
by_p = dist(j[j.period.notna()].assign(topic="ALL REVIEWED SENTENCES"), ["topic", "period"])
by_tp = pd.concat([by_p, by_tp.sort_values(["topic", "period"])])
by_tp.insert(0, "scope", "by period (2016-2025 subset)")
distribution = pd.concat([by_topic, by_tp], ignore_index=True)
distribution.insert(1, "label_source", SRC)
distribution.to_csv(OUT / "topic_claim_distribution.csv", index=False)

# Fisher exact tests (exploratory): non-neutral share, topic vs all other sentences
tests = []
for t in C.TOPICS:
    inn = j.gold_topics.apply(lambda s: t in s)
    if inn.sum() == 0:
        continue
    a = int((inn & (j.claim_label != "Neutral")).sum()); b = int(inn.sum()) - a
    c = int((~inn & (j.claim_label != "Neutral")).sum()); d = int((~inn).sum()) - c
    _, p = fisher_exact([[a, b], [c, d]])
    tests.append({"comparison": f"{t} vs rest", "non_neutral_in": a, "n_in": a + b,
                  "non_neutral_out": c, "n_out": c + d, "p_value": p})
jp = j[j.period.notna()]
a = int(((jp.period == "2023-2025") & (jp.claim_label != "Neutral")).sum()); b = int((jp.period == "2023-2025").sum()) - a
c = int(((jp.period == "2016-2022") & (jp.claim_label != "Neutral")).sum()); d = int((jp.period == "2016-2022").sum()) - c
_, p = fisher_exact([[a, b], [c, d]])
tests.append({"comparison": "2023-2025 vs 2016-2022 (all topics)", "non_neutral_in": a, "n_in": a + b,
              "non_neutral_out": c, "n_out": c + d, "p_value": p})
tests = pd.DataFrame(tests)
tests["p_bh"] = C.bh_adjust(tests.p_value)
tests.to_csv(OUT / "reference_exploratory_tests.csv", index=False)

# ----------------------------------------------------------- Part A figures
bt = by_topic[by_topic.topic != "ALL REVIEWED SENTENCES"].copy()
order = bt.sort_values(["pct_neutral", "sentences"], ascending=[True, False]).topic.tolist()
bt = bt.set_index("topic").loc[order]

fig, ax = plt.subplots(figsize=(7.6, 6.2))
mat = bt[["pct_hedged", "pct_neutral", "pct_strong"]].to_numpy()
ax.imshow(mat, cmap=S.SEQ_CMAP, vmin=0, vmax=100, aspect="auto"); ax.grid(False)
ax.set_xticks(range(3), C.CLAIMS)
ax.set_yticks(range(len(bt)), [f"{t}  (n={n})" + (" *" if n < MIN_N else "") for t, n in zip(bt.index, bt.sentences)])
for i in range(mat.shape[0]):
    for k, c in enumerate(C.CLAIMS):
        cnt = int(bt.iloc[i][f"n_{c.lower()}"])
        ax.text(k, i, f"{mat[i, k]:.0f}%\n({cnt})", ha="center", va="center", fontsize=8,
                color="white" if mat[i, k] > 60 else S.TEXT)
ax.set_title(f"Claim label by topic — reviewed reference ({len(sents)} sentences, {sents.paper_id.nunique()} papers)", loc="left")
fig.text(0.01, -0.02, "Row % of the topic's sentences; count in brackets. A sentence counts once for every topic of its paper.\n"
         f"* fewer than {MIN_N} sentences — exploratory only.", fontsize=8.5, color=S.TEXT2)
fig.tight_layout(); fig.savefig(OUT / "topic_claim_heatmap.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(8.5, 6))
left = np.zeros(len(bt))
for c in C.CLAIMS:
    v = bt[f"pct_{c.lower()}"].to_numpy()
    ax.barh(range(len(bt)), v, left=left, color=S.CLAIM_COLORS[c], label=c, edgecolor="white", linewidth=1.5)
    left += v
ax.set_yticks(range(len(bt)), [f"{t} (n={n})" for t, n in zip(bt.index, bt.sentences)])
ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("% of reviewed sentences")
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
ax.set_title("Claim categories by topic — reviewed reference", loc="left", pad=28)
fig.tight_layout(); fig.savefig(OUT / "topic_claim_stacked.png"); plt.close(fig)

if V2:
    by_tp.to_csv(OUT / "topic_claim_period_distribution.csv", index=False)
    (OUT / "run_summary.json").write_text(json.dumps({
        "reference": "v2 (random-sample items only)", "sentences_used": len(sents),
        "papers_used": int(sents.paper_id.nunique()),
        "claim_distribution": sents.claim_label.value_counts().to_dict(),
        "min_n_for_detailed": MIN_N}, indent=2), encoding="utf-8")
    print(by_topic[["topic", "papers", "sentences", "pct_hedged", "pct_neutral", "pct_strong", "reliability"]].round(1).to_string(index=False))
    print(tests.round(4).to_string(index=False))
    sys.exit(0)

# =================================================== Part B: corpus predictions
p4 = C.load_phase4_rules()
corpus = pd.read_csv(C.ROOT / "cleaned_corpus.csv", keep_default_na=False, low_memory=False)
corpus["year"] = pd.to_numeric(corpus.year, errors="coerce")
corpus = corpus[corpus.year.between(2016, 2025)].copy()
corpus["year"] = corpus.year.astype(int)
corpus["period"] = corpus.year.apply(C.period_of)
corpus["doc_id"] = np.arange(len(corpus))
assert len(corpus) == 64583, len(corpus)

# Phase 7 topic keyword indicators (title + abstract) — imported verbatim
src = Path("scripts/phase7_temporal.py").read_text(encoding="utf-8")
ns = {}
exec(src[src.index("TOPIC_PATTERNS = {"): src.index("# \"Other\" is intentionally")], ns)
TP = ns["TOPIC_PATTERNS"]
text = corpus.title.astype(str) + " " + corpus.abstract.astype(str)
for t, pats in TP.items():
    corpus[f"kw::{t}"] = text.str.contains("(?:" + "|".join(re.sub(r"\((?!\?)", "(?:", q) for q in pats) + ")", case=False, regex=True)

SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")
sent_rows = []
for did, abs_ in zip(corpus.doc_id, corpus.abstract.astype(str)):
    for s in SPLIT.split(abs_.strip()):
        if len(s) >= 15:
            sent_rows.append((did, s))
sd = pd.DataFrame(sent_rows, columns=["doc_id", "sentence"])
lab = [p4.classify(s)[0] for s in sd.sentence]
sd["pred"] = lab
sd = sd.merge(corpus[["doc_id", "period"] + [f"kw::{t}" for t in TP]], on="doc_id")

rows = []
for t in ["ALL PAPERS"] + list(TP):
    sub = sd if t == "ALL PAPERS" else sd[sd[f"kw::{t}"]]
    for per, g in sub.groupby("period"):
        n = len(g)
        r = {"topic": t, "period": per, "papers": g.doc_id.nunique(), "sentences": n}
        for c in C.CLAIMS:
            x = int((g.pred == c).sum())
            r[f"pct_{c.lower()}"] = 100 * x / n
        rows.append(r)
pred = pd.DataFrame(rows)
pred.insert(0, "label_source", "predicted: phase4 rule classifier x phase7 keyword topics")
wide = pred.pivot(index="topic", columns="period", values=["pct_strong", "pct_hedged", "sentences", "papers"])
chg = pd.DataFrame({
    "topic": wide.index,
    "papers_2016_2022": wide[("papers", "2016-2022")].astype(int).values,
    "papers_2023_2025": wide[("papers", "2023-2025")].astype(int).values,
    "strong_2016_2022": wide[("pct_strong", "2016-2022")].values,
    "strong_2023_2025": wide[("pct_strong", "2023-2025")].values,
    "hedged_2016_2022": wide[("pct_hedged", "2016-2022")].values,
    "hedged_2023_2025": wide[("pct_hedged", "2023-2025")].values,
})
chg["strong_change_pp"] = chg.strong_2023_2025 - chg.strong_2016_2022
chg["hedged_change_pp"] = chg.hedged_2023_2025 - chg.hedged_2016_2022

# paper-clustered bootstrap CI for each change (papers resampled within period)
rng = np.random.default_rng(C.SEED)
agg = sd.assign(st=(sd.pred == "Strong").astype(int), hd=(sd.pred == "Hedged").astype(int), one=1)
per_doc = agg.groupby("doc_id")[["st", "hd", "one"]].sum().join(corpus.set_index("doc_id")[["period"] + [f"kw::{t}" for t in TP]])
cis = {}
for t in ["ALL PAPERS"] + list(TP):
    sub = per_doc if t == "ALL PAPERS" else per_doc[per_doc[f"kw::{t}"]]
    arrs = {p: sub[sub.period == p][["st", "hd", "one"]].to_numpy() for p in ("2016-2022", "2023-2025")}
    bs = []
    for _ in range(500):
        rates = {}
        for p, a in arrs.items():
            s = a[rng.integers(0, len(a), len(a))].sum(0)
            rates[p] = 100 * s[:2] / s[2]
        bs.append(rates["2023-2025"] - rates["2016-2022"])
    bs = np.array(bs)
    cis[t] = np.percentile(bs, [2.5, 97.5], axis=0)
chg["strong_change_ci_low"] = [cis[t][0, 0] for t in chg.topic]
chg["strong_change_ci_high"] = [cis[t][1, 0] for t in chg.topic]
chg["hedged_change_ci_low"] = [cis[t][0, 1] for t in chg.topic]
chg["hedged_change_ci_high"] = [cis[t][1, 1] for t in chg.topic]
chg["strong_change_vs_corpus_pp"] = chg.strong_change_pp - float(chg.loc[chg.topic == "ALL PAPERS", "strong_change_pp"].iloc[0])
chg = chg.sort_values("strong_change_pp", ascending=False)
chg.insert(0, "label_source", "predicted: phase4 rule classifier x phase7 keyword topics")
pred.to_csv(OUT / "predicted_topic_claim_distribution.csv", index=False)
chg.to_csv(OUT / "topic_claim_largest_changes.csv", index=False)

# Rule classifier error profile on the reference set (needed to interpret Part B)
rule_ref = [p4.classify(s)[0] for s in sents.sentence]
rule_prf = pd.DataFrame(C.claim_prf(sents.claim_label.tolist(), rule_ref))

# ---------------------------------------------------- period comparison figure
fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.3), gridspec_kw={"width_ratios": [1, 1.35]})
ax = axes[0]
ref_p = by_tp[(by_tp.topic == "ALL REVIEWED SENTENCES")].set_index("period")
grp = by_tp[(by_tp.topic != "ALL REVIEWED SENTENCES")].groupby("topic")
big = grp.sentences.min().where(grp.period.nunique() == 2, 0)
keep = [t for t in big.sort_values(ascending=False).index if big[t] >= 4]
labels_ = ["All reviewed"] + keep
yy = 0
yt = []
for t in labels_:
    for per in ("2016-2022", "2023-2025"):
        r = ref_p.loc[per] if t == "All reviewed" else by_tp[(by_tp.topic == t) & (by_tp.period == per)].iloc[0]
        lft = 0
        for c in C.CLAIMS:
            v = r[f"pct_{c.lower()}"]
            ax.barh(yy, v, left=lft, color=S.CLAIM_COLORS[c], edgecolor="white", linewidth=1.2,
                    label=c if yy == 0 else None)
            lft += v
        yt.append((yy, f"{t} · {per} (n={int(r.sentences)})"))
        yy += 1
    yy += 0.6
ax.set_yticks([a for a, _ in yt], [b for _, b in yt], fontsize=8.5); ax.invert_yaxis()
ax.set_xlim(0, 100); ax.set_xlabel("% of reviewed sentences")
ax.set_title("A. Reviewed reference — by period\n(every cell is exploratory: n ≤ 80)", loc="left", fontsize=10.5)
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.2))

ax = axes[1]
c2 = chg.sort_values("strong_change_pp")
yy = np.arange(len(c2))
for off, col, nm, lo, hi, colr in ((-0.18, "strong_change_pp", "Strong (predicted)", "strong_change_ci_low", "strong_change_ci_high", S.CLAIM_COLORS["Strong"]),
                                   (0.18, "hedged_change_pp", "Hedged (predicted)", "hedged_change_ci_low", "hedged_change_ci_high", S.CLAIM_COLORS["Hedged"])):
    ax.barh(yy + off, c2[col], height=0.34, color=colr, label=nm)
    ax.errorbar(c2[col], yy + off, xerr=[c2[col] - c2[lo], c2[hi] - c2[col]], fmt="none", ecolor=S.TEXT2, elinewidth=1, capsize=2)
ax.axvline(0, color=S.TEXT2, lw=1)
ax.set_yticks(yy, [f"{t} ({a:,}→{b:,} papers)" for t, a, b in zip(c2.topic, c2.papers_2016_2022, c2.papers_2023_2025)], fontsize=8.5)
ax.set_xlabel("Change in share of abstract sentences, 2023–25 minus 2016–22 (percentage points)")
ax.set_title("B. Corpus-scale, MODEL-PREDICTED labels (rule classifier × keyword topics)\nwhiskers: 95% paper-bootstrap CI", loc="left", fontsize=10.5)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=2)
fig.tight_layout(); fig.savefig(OUT / "topic_claim_period_comparison.png"); plt.close(fig)

summary = {
    "reference": {"papers": len(papers), "sentences": len(sents),
                  "sentences_2016_2025": int(j.period.notna().sum()),
                  "claim_distribution": sents.claim_label.value_counts().to_dict(),
                  "min_n_for_detailed": MIN_N},
    "predicted": {"papers": int(corpus.shape[0]), "sentences": int(len(sd)),
                  "sentences_by_period": sd.period.value_counts().to_dict()},
    "rule_classifier_on_reference": rule_prf.to_dict("records"),
}
(OUT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
pd.set_option("display.width", 220)
print(by_topic[["topic", "papers", "sentences", "pct_hedged", "pct_neutral", "pct_strong", "reliability"]].round(1).to_string(index=False))
print(by_tp[["topic", "period", "sentences", "pct_hedged", "pct_strong"]].round(1).to_string(index=False))
print(tests.round(4).to_string(index=False))
print(chg.drop(columns="label_source").round(2).to_string(index=False))
print(json.dumps(summary, indent=1, default=float)[:1500])
