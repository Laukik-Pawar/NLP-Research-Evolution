"""Phase 10 / Task 4 — annual trends, venue-composition and abstract-length robustness.

Re-uses the Phase 7 keyword definitions verbatim (no new corpus extraction):
  * topic indicators  : scripts/phase7_temporal.py TOPIC_PATTERNS, title + abstract
  * claim-cue lexicons: scripts/phase7_claim_trends.py HEDGED / STRONG, abstract only
Annual numbers are asserted to equal results/phase7/*.csv before anything else.

Venue families come from the source XML filename (as in Phase 8), with ONE fix:
Phase 8 left legacy pre-2020 Anthology IDs as letters (P19 -> "p", D19 -> "d"),
so ACL 2017-2019 and ACL 2020+ were treated as different families. Here legacy
letters are harmonised (P->acl, D->emnlp, N->naacl, C->coling, L->lrec, E->eacl,
Q->tacl, K->conll, S->semeval, R->ranlp, I->ijcnlp, J->cl, U->alta). Legacy W*
volumes (all workshops pooled) cannot be split by filename and are kept as
"legacy-workshops", which has no post-2022 counterpart.

Robustness checks
  1. annual prevalence 2016-2025, full corpus and a consistent-venue core
     (ACL + EMNLP main volumes, 2017-2025);
  2. period change under direct standardisation to FIXED venue-family weights;
  3. within-family period changes (BH-corrected across all tests);
  4. abstract-length control for claim cues (per-sentence rates and
     length-stratum standardisation), because a longer abstract has more
     chances to contain any cue word.

Run from repo root:  python scripts/phase10_temporal_robustness.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase10_common as C  # noqa: E402
import phase10_plotstyle as S  # noqa: E402

OUT = C.P10 / "temporal"
OUT.mkdir(parents=True, exist_ok=True)
S.apply()
import matplotlib.pyplot as plt  # noqa: E402


def grab(path, start, end):
    src = Path(path).read_text(encoding="utf-8")
    ns = {}
    exec(src[src.index(start):src.index(end)], ns)
    return ns


TP = grab("scripts/phase7_temporal.py", "TOPIC_PATTERNS = {", '# "Other" is intentionally')["TOPIC_PATTERNS"]
CL = grab("scripts/phase7_claim_trends.py", "HEDGED = [", "df = pd.read_csv")
nocap = lambda p: re.sub(r"\((?!\?)", "(?:", p)
INDICATORS = {t: ("title_abstract", "(?:" + "|".join(nocap(p) for p in v) + ")") for t, v in TP.items()}
INDICATORS["Hedging cues"] = ("abstract", "(?:" + "|".join(nocap(p) for p in CL["HEDGED"]) + ")")
INDICATORS["Strong-claim cues"] = ("abstract", "(?:" + "|".join(nocap(p) for p in CL["STRONG"]) + ")")
FOCUS = ["Language modeling", "Reasoning", "Machine translation", "Strong-claim cues", "Hedging cues"]
MILESTONES = [(2018, "BERT", "center"), (2020, "GPT-3", "center"), (2022, "ChatGPT ", "right"), (2023, " GPT-4", "left")]

LEGACY = {"p": "acl", "d": "emnlp", "n": "naacl", "c": "coling", "l": "lrec", "e": "eacl",
          "q": "tacl", "k": "conll", "s": "semeval", "r": "ranlp", "i": "ijcnlp", "j": "cl",
          "u": "alta", "w": "legacy-workshops"}


def venue_family(source):
    stem = re.sub(r"\.xml$", "", str(source).replace("\\", "/").split("/")[-1].lower())
    m = re.match(r"^\d{4}\.([a-z0-9_-]+)$", stem)
    if m:
        return m.group(1)
    m = re.match(r"^([a-z]+)\d{2}$", stem)
    if m:
        return LEGACY.get(m.group(1), m.group(1))
    return stem


# ------------------------------------------------------------------ corpus
df = pd.read_csv(C.ROOT / "cleaned_corpus.csv", keep_default_na=False, low_memory=False)
df["year"] = pd.to_numeric(df.year, errors="coerce")
df = df[df.year.between(2016, 2025)].copy()
df["year"] = df.year.astype(int)
df["period"] = df.year.apply(C.period_of)
df["family"] = df.source.apply(venue_family)
df["is_main_volume"] = ~df.venue.str.contains(r"workshop|shared task|student research|demonstration|tutorial|findings",
                                              case=False, regex=True)
ta = df.title.astype(str) + " " + df.abstract.astype(str)
ab = df.abstract.astype(str)
for name, (field, pat) in INDICATORS.items():
    df[name] = (ta if field == "title_abstract" else ab).str.contains(pat, case=False, regex=True)
assert len(df) == 64583

# --- consistency check against the verified Phase 7 outputs
p7t = pd.read_csv(C.ROOT / "phase7/topic_keyword_trends.csv")
p7c = pd.read_csv(C.ROOT / "phase7/claim_cue_trends.csv")
yr = df.groupby("year")
for t in TP:
    got = yr[t].sum()
    exp = p7t[(p7t.topic == t) & p7t.year.between(2016, 2025)].set_index("year").matched_papers
    assert (got == exp).all(), t
assert (yr["Hedging cues"].sum() == p7c[p7c.year >= 2016].set_index("year").hedged_papers).all()
assert (yr["Strong-claim cues"].sum() == p7c[p7c.year >= 2016].set_index("year").strong_papers).all()


# ------------------------------------------------------------ 1. annual
def annual(data, sample):
    rows = []
    for y, g in data.groupby("year"):
        for ind in INDICATORS:
            x, n = int(g[ind].sum()), len(g)
            lo, hi = C.wilson(x, n)
            rows.append({"sample": sample, "year": y, "indicator": ind, "papers": n, "matched": x,
                         "prevalence_pct": 100 * x / n, "ci_low_pct": 100 * lo, "ci_high_pct": 100 * hi})
    return rows


core = df[df.family.isin(["acl", "emnlp"]) & df.is_main_volume & (df.year >= 2017)]
ann = pd.DataFrame(annual(df, "Full corpus") + annual(core, "ACL+EMNLP main volumes (2017-2025)"))
ann.to_csv(OUT / "annual_trends.csv", index=False)


# ---------------------------------------------- 2/3. venue composition
def two_prop(x1, n1, x2, n2):
    p1, p2 = x1 / n1, x2 / n2
    pp = (x1 + x2) / (n1 + n2)
    se0 = np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z = (p2 - p1) / se0 if se0 else 0.0
    return 100 * (p2 - p1), 100 * (p2 - p1 - 1.96 * se), 100 * (p2 - p1 + 1.96 * se), 2 * norm.sf(abs(z))


cov = df.groupby(["family", "period"]).size().unstack(fill_value=0)
shared = cov[(cov["2016-2022"] >= 30) & (cov["2023-2025"] >= 30)].index.tolist()
sub = df[df.family.isin(shared)]
w = sub.groupby("family").size() / len(sub)           # fixed, pooled-over-periods weights
major = cov[(cov["2016-2022"] >= 300) & (cov["2023-2025"] >= 300)].index.tolist()

rows, within = [], []
for ind in INDICATORS:
    pre, post = df[df.period == "2016-2022"], df[df.period == "2023-2025"]
    d, lo, hi, p = two_prop(pre[ind].sum(), len(pre), post[ind].sum(), len(post))
    rows.append({"indicator": ind, "method": "Crude (full corpus)", "pre_pct": 100 * pre[ind].mean(),
                 "post_pct": 100 * post[ind].mean(), "difference_pp": d, "ci_low_pp": lo, "ci_high_pp": hi,
                 "papers": len(df), "families": df.family.nunique()})
    sp, so = sub[sub.period == "2016-2022"], sub[sub.period == "2023-2025"]
    d, lo, hi, p = two_prop(sp[ind].sum(), len(sp), so[ind].sum(), len(so))
    rows.append({"indicator": ind, "method": "Crude (shared families, harmonised IDs)", "pre_pct": 100 * sp[ind].mean(),
                 "post_pct": 100 * so[ind].mean(), "difference_pp": d, "ci_low_pp": lo, "ci_high_pp": hi,
                 "papers": len(sub), "families": len(shared)})
    cp, co = core[core.period == "2016-2022"], core[core.period == "2023-2025"]
    d, lo, hi, p = two_prop(cp[ind].sum(), len(cp), co[ind].sum(), len(co))
    rows.append({"indicator": ind, "method": "Crude (ACL+EMNLP main volumes, 2017-2025)", "pre_pct": 100 * cp[ind].mean(),
                 "post_pct": 100 * co[ind].mean(), "difference_pp": d, "ci_low_pp": lo, "ci_high_pp": hi,
                 "papers": len(core), "families": 2})
    rates = sub.groupby(["family", "period"])[ind].agg(["mean", "size"]).unstack()
    std_pre = float((rates[("mean", "2016-2022")] * w).sum())
    std_post = float((rates[("mean", "2023-2025")] * w).sum())
    var = lambda per: float((w ** 2 * rates[("mean", per)] * (1 - rates[("mean", per)]) / rates[("size", per)]).sum())
    se = np.sqrt(var("2016-2022") + var("2023-2025"))
    rows.append({"indicator": ind, "method": "Direct standardisation (fixed family weights)",
                 "pre_pct": 100 * std_pre, "post_pct": 100 * std_post,
                 "difference_pp": 100 * (std_post - std_pre), "ci_low_pp": 100 * (std_post - std_pre - 1.96 * se),
                 "ci_high_pp": 100 * (std_post - std_pre + 1.96 * se), "papers": len(sub), "families": len(shared)})
    for fam in major:
        g = df[df.family == fam]
        a, b = g[g.period == "2016-2022"], g[g.period == "2023-2025"]
        d, lo, hi, p = two_prop(a[ind].sum(), len(a), b[ind].sum(), len(b))
        within.append({"indicator": ind, "family": fam, "pre_n": len(a), "post_n": len(b),
                       "pre_pct": 100 * a[ind].mean(), "post_pct": 100 * b[ind].mean(),
                       "difference_pp": d, "ci_low_pp": lo, "ci_high_pp": hi, "p_value": p})
adj = pd.DataFrame(rows)
within = pd.DataFrame(within)
within["p_bh"] = C.bh_adjust(within.p_value)
within["same_sign_as_crude"] = [
    np.sign(r.difference_pp) == np.sign(adj[(adj.indicator == r.indicator) & (adj.method == "Crude (full corpus)")].difference_pp.iloc[0])
    for r in within.itertuples()]
cons = within.groupby("indicator").agg(within_family_tests=("family", "size"), within_same_sign=("same_sign_as_crude", "sum"),
                                       within_same_sign_and_bh_sig=("p_bh", lambda s: 0))
for ind in cons.index:
    w_ = within[within.indicator == ind]
    cons.loc[ind, "within_same_sign_and_bh_sig"] = int((w_.same_sign_as_crude & (w_.p_bh < 0.05)).sum())
adj = adj.merge(cons.reset_index(), on="indicator", how="left")
adj.to_csv(OUT / "venue_adjusted_trends.csv", index=False)
within.to_csv(OUT / "within_family_changes.csv", index=False)
pd.DataFrame({"family": w.index, "fixed_weight": w.values,
              "papers_2016_2022": cov.loc[w.index, "2016-2022"].values,
              "papers_2023_2025": cov.loc[w.index, "2023-2025"].values}).sort_values(
    "fixed_weight", ascending=False).to_csv(OUT / "venue_family_weights.csv", index=False)

# ---------------------------------------------------- 4. abstract length
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")
sent = [[s for s in SPLIT.split(a.strip()) if len(s) >= 15] for a in ab]
df["n_sent"] = [max(1, len(s)) for s in sent]
df["n_words"] = ab.str.split().str.len()
lens = []
for ind in ("Hedging cues", "Strong-claim cues"):
    pat = re.compile(INDICATORS[ind][1], re.I)
    df[f"{ind}::sent_hits"] = [sum(bool(pat.search(x)) for x in s) for s in sent]
    df[f"{ind}::sent_n"] = [len(s) for s in sent]
bins = [0, 3, 4, 5, 6, 7, 8, 9, 1000]
df["len_stratum"] = pd.cut(df.n_sent, bins=bins, labels=["1-3", "4", "5", "6", "7", "8", "9", "10+"])
lw = df.len_stratum.value_counts(normalize=True)
for ind in ("Hedging cues", "Strong-claim cues"):
    rec = {"indicator": ind}
    for per in ("2016-2022", "2023-2025"):
        g = df[df.period == per]
        k = per[:4]
        rec[f"mean_sentences_{k}"] = g.n_sent.mean()
        rec[f"mean_words_{k}"] = g.n_words.mean()
        rec[f"paper_level_pct_{k}"] = 100 * g[ind].mean()
        rec[f"per_sentence_pct_{k}"] = 100 * g[f"{ind}::sent_hits"].sum() / g[f"{ind}::sent_n"].sum()
        rec[f"length_standardised_paper_pct_{k}"] = 100 * float((g.groupby("len_stratum", observed=False)[ind].mean() * lw).sum())
    for m in ("paper_level_pct", "per_sentence_pct", "length_standardised_paper_pct"):
        rec[f"{m}_change_pp"] = rec[f"{m}_2023"] - rec[f"{m}_2016"]
    lens.append(rec)
lens = pd.DataFrame(lens)
lens.to_csv(OUT / "length_adjusted_claim_cues.csv", index=False)

# per-sentence annual series for the figure
ps = []
for y, g in df.groupby("year"):
    for ind in ("Hedging cues", "Strong-claim cues"):
        ps.append({"year": y, "indicator": ind, "per_sentence_pct": 100 * g[f"{ind}::sent_hits"].sum() / g[f"{ind}::sent_n"].sum(),
                   "mean_sentences": g.n_sent.mean()})
ps = pd.DataFrame(ps)
ps.to_csv(OUT / "annual_per_sentence_claim_cues.csv", index=False)

# ------------------------------------------- 5. BH on the Phase 7 tests
p7 = pd.read_csv(C.ROOT / "phase7/period_comparison.csv")
p7["p_bh"] = C.bh_adjust(p7.p_value)
p7["significant_bh_0.05"] = p7.p_bh < 0.05
p7.to_csv(OUT / "period_comparison_bh.csv", index=False)

# ------------------------------------------------------------- figures
col = dict(zip(FOCUS, [S.SERIES[0], S.SERIES[6], S.SERIES[2], S.CLAIM_COLORS["Strong"], S.SERIES[4]]))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True)
for ax, inds, ttl in ((axes[0], FOCUS[:3], "Topic indicators (title + abstract)"),
                      (axes[1], FOCUS[3:], "Claim-cue indicators (abstract)")):
    for ind in inds:
        a = ann[(ann["sample"] == "Full corpus") & (ann.indicator == ind)]
        ax.fill_between(a.year, a.ci_low_pct, a.ci_high_pct, color=col[ind], alpha=0.15, lw=0)
        ax.plot(a.year, a.prevalence_pct, color=col[ind], marker="o", ms=4, label=ind)
        ax.text(2025.2, a.prevalence_pct.iloc[-1], ind, color=S.TEXT, va="center", fontsize=9)
    ax.set_title(ttl, loc="left"); ax.set_ylabel("% of papers matching"); ax.set_xlim(2015.6, 2027.6)
    ax.set_xticks(range(2016, 2026)); ax.set_ylim(0, None)
    ax.legend(loc="upper left", fontsize=8.5)
fig.suptitle("Annual keyword-indicator prevalence, full 2016–2025 corpus (shaded: 95% Wilson CI)",
             fontsize=11.5, fontweight="bold", x=0.01, ha="left")
fig.text(0.01, -0.03, "Keyword prevalence is a descriptive proxy, not a contextual classification. "
         "Note uneven venue coverage by year (e.g. LREC only in even years).", fontsize=8.5, color=S.TEXT2)
fig.tight_layout(); fig.savefig(OUT / "annual_trends.png"); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
for ax, inds, ttl in ((axes[0], FOCUS[:3], "Topic indicators"), (axes[1], FOCUS[3:], "Claim cues — per paper")):
    for ind in inds:
        a = ann[(ann["sample"] == "Full corpus") & (ann.indicator == ind)]
        b = ann[(ann["sample"].str.startswith("ACL")) & (ann.indicator == ind)]
        ax.plot(a.year, a.prevalence_pct, color=col[ind], marker="o", ms=4, label=f"{ind} — full corpus")
        ax.plot(b.year, b.prevalence_pct, color=col[ind], ls="--", lw=1.6, label=f"{ind} — ACL+EMNLP main")
    ax.set_title(ttl, loc="left", pad=18); ax.set_ylabel("% of papers"); ax.set_ylim(0, None)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
ax = axes[2]
for ind in FOCUS[3:]:
    a = ps[ps.indicator == ind]
    ax.plot(a.year, a.per_sentence_pct, color=col[ind], marker="o", ms=4, label=f"{ind} — per sentence")
ax.set_title("Claim cues — per sentence (length-neutral)", loc="left", pad=18); ax.set_ylabel("% of abstract sentences")
ax.set_ylim(0, None); ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
for ax in axes:
    ax.set_xticks(range(2016, 2026)); ax.tick_params(axis="x", labelsize=8)
    for yv, lab, ha in MILESTONES:
        ax.axvline(yv, color=S.TEXT2, lw=0.8, ls=":")
        ax.text(yv, 1.01, lab, fontsize=7.5, color=S.TEXT2, va="bottom", ha=ha,
                transform=ax.get_xaxis_transform())
fig.suptitle("Annual indicators with model-release milestones (context only — no causal claim)",
             fontsize=11.5, fontweight="bold", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(OUT / "release_milestones.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 6.5))
meths = ["Crude (full corpus)", "Crude (shared families, harmonised IDs)", "Direct standardisation (fixed family weights)",
         "Crude (ACL+EMNLP main volumes, 2017-2025)"]
inds = adj[adj.method == meths[0]].sort_values("difference_pp").indicator.tolist()
yy = np.arange(len(inds))
for k, m in enumerate(meths):
    a = adj[adj.method == m].set_index("indicator").loc[inds]
    off = (k - 1.5) * 0.2
    ax.barh(yy + off, a.difference_pp, height=0.19, color=S.SERIES[k], label=m)
    ax.errorbar(a.difference_pp, yy + off, xerr=[a.difference_pp - a.ci_low_pp, a.ci_high_pp - a.difference_pp],
                fmt="none", ecolor=S.TEXT2, elinewidth=0.8, capsize=1.5)
ax.axvline(0, color=S.TEXT2, lw=1)
ax.set_yticks(yy, inds, fontsize=8.5); ax.set_xlabel("Change 2023–25 minus 2016–22 (percentage points)")
ax.legend(loc="lower right", fontsize=8.5)
ax.set_title("Period change under four venue-composition treatments (95% CIs)", loc="left")
fig.tight_layout(); fig.savefig(OUT / "venue_adjusted_trends.png"); plt.close(fig)

summary = {"papers": len(df), "shared_families": shared, "major_families_within_tests": major,
           "acl_emnlp_core_papers": int(len(core)),
           "phase7_annual_counts_reproduced": True}
(OUT / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
pd.set_option("display.width", 250)
print(adj[adj.indicator.isin(FOCUS + ["Evaluation and benchmarks", "Multimodal NLP"])].round(2).to_string(index=False))
print(within[within.indicator.isin(FOCUS)].round(3).to_string(index=False))
print(lens.round(2).T.to_string())
print(summary)
