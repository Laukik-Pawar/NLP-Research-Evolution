"""Phase 10 / Task 1 — annotation expansion workflow.

This script NEVER invents labels. It prepares sheets for human annotators,
measures agreement once two people have labelled the same items, and builds
an adjudicated reference only from human decisions.

Sub-commands (run from repo root):

  python scripts/phase10_annotation_review.py build      [--force]
      Creates results/phase10/annotations/papers_reviewed_v2.csv and
      sentences_reviewed_v2.csv:
        * the frozen 64 papers / 128 sentences, copied with their reviewed
          labels (status = reviewed_phase6_frozen);
        * the remaining 236 papers / 472 sentences of the Phase 6 random
          sample (status = pending, selection = random_stratified_phase6);
        * a TARGETED rare-class pool of candidate Hedged / Strong sentences
          found by keyword search in 2016-2025 papers outside every existing
          sample (selection = targeted_keyword_hedge / targeted_keyword_strong).
          Keywords only FIND candidates; the human label is final.
      Also writes blind sheets for annotator A and B (shuffled, no selection
      method shown, no existing labels). Refuses to overwrite existing v2
      files unless --force is given, so filled-in work is never lost.

  python scripts/phase10_annotation_review.py agreement
      Reads the annotator_A / annotator_B columns of the v2 sheets and writes
      annotation_agreement.csv (Cohen's kappa + confusion matrix for claims;
      per-label agreement, per-label kappa and mean Jaccard for topics).
      Also reports the Phase 3 pilot A/B files for transparency.

  python scripts/phase10_annotation_review.py finalize
      Fills final_* columns: agreed items take the shared label; disagreements
      require a non-empty adjudicated_* value, otherwise the item stays
      unresolved. Writes reference_v2_papers.csv / reference_v2_sentences.csv
      containing only finalised rows, with provenance columns.

  python scripts/phase10_annotation_review.py freeze
      Hashes reference_v2_papers.csv / reference_v2_sentences.csv into
      reference_v2_manifest.json. Run once, BEFORE any model is scored on v2.
      Phase 10 scripts refuse to use v2 if the files change afterwards.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase10_common as C  # noqa: E402

OUT = C.P10 / "annotations"
PAPERS_V2 = OUT / "papers_reviewed_v2.csv"
SENTS_V2 = OUT / "sentences_reviewed_v2.csv"
N_TARGET = {"targeted_keyword_hedge": 60, "targeted_keyword_strong": 40}
DOUBLE_RANDOM_PAPERS = 40          # pending random papers double-annotated by A and B
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")


def norm_title(s):
    return re.sub(r"\W+", " ", str(s).lower()).strip()


# --------------------------------------------------------------------- build
def build(force: bool):
    OUT.mkdir(parents=True, exist_ok=True)
    if (PAPERS_V2.exists() or SENTS_V2.exists()) and not force:
        sys.exit(f"{PAPERS_V2} already exists — refusing to overwrite annotation work. Use --force deliberately.")
    C.verify_frozen_reference()
    rng = np.random.default_rng(C.SEED)

    allp = pd.read_csv(C.ROOT / "phase6/papers_to_annotate.csv", keep_default_na=False, encoding="utf-8-sig")
    alls = pd.read_csv(C.ROOT / "phase6/sentences_to_annotate.csv", keep_default_na=False, encoding="utf-8-sig")
    refp = pd.read_csv(C.REF_PAPERS, keep_default_na=False)
    refs = pd.read_csv(C.REF_SENTS, keep_default_na=False)
    assert set(refp.paper_id) <= set(allp.paper_id) and set(refs.sentence_id) <= set(alls.sentence_id)

    # ---- papers: frozen + pending random
    p = allp[["paper_id", "year", "title", "abstract", "venue", "source"]].copy()
    frozen = p.paper_id.isin(refp.paper_id)
    p["selection_method"] = "random_stratified_phase6"
    p["review_status"] = np.where(frozen, "reviewed_phase6_frozen", "pending")
    p["topic_required"] = True
    p["frozen_topic_labels"] = p.paper_id.map(refp.set_index("paper_id").topic_labels).fillna("")
    pending_ids = p.loc[~frozen, "paper_id"].tolist()
    # double-annotation subset: random pending papers stratified across years
    pend = p[~frozen]
    dbl = (pend.groupby("year", group_keys=False)
           .apply(lambda g: g.sample(n=min(len(g), max(1, round(DOUBLE_RANDOM_PAPERS * len(g) / len(pend)))),
                                     random_state=C.SEED)))
    p["double_annotate"] = p.paper_id.isin(dbl.paper_id)

    # ---- sentences: frozen + pending random
    s = alls[["sentence_id", "paper_id", "year", "sentence"]].copy()
    sfrozen = s.sentence_id.isin(refs.sentence_id)
    s["selection_method"] = "random_stratified_phase6"
    s["review_status"] = np.where(sfrozen, "reviewed_phase6_frozen", "pending")
    s["frozen_claim_label"] = s.sentence_id.map(refs.set_index("sentence_id").claim_label).fillna("")
    s["candidate_cues"] = ""
    s["double_annotate"] = s.paper_id.isin(dbl.paper_id)

    # ---- targeted rare-class pool from 2016-2025 papers outside every sample
    p4 = C.load_phase4_rules()
    corpus = pd.read_csv(C.ROOT / "cleaned_corpus.csv", keep_default_na=False, low_memory=False)
    corpus["year"] = pd.to_numeric(corpus.year, errors="coerce")
    corpus = corpus[corpus.year.between(2016, 2025)].copy()
    corpus["year"] = corpus.year.astype(int)
    used = {norm_title(t) for t in allp.title} | {norm_title(t) for t in
                                                 pd.read_csv(C.ROOT / "phase3/topics_reviewed.csv").title}
    corpus = corpus[~corpus.title.apply(norm_title).isin(used)].reset_index(drop=True)
    hedge_re = [re.compile(x) for x in p4.HEDGES]
    boost_re = [re.compile(x) for x in p4.BOOSTERS]
    cand = []
    for i, ab in enumerate(corpus.abstract.astype(str)):
        for k, sent in enumerate(SPLIT.split(ab.strip())):
            if len(sent) < 15:
                continue
            low = sent.lower()
            h = [r.pattern for r in hedge_re if r.search(low)]
            b = [r.pattern for r in boost_re if r.search(low)]
            if h and not b:
                cand.append((i, k, sent, "targeted_keyword_hedge", "; ".join(h)))
            elif b and not h:
                cand.append((i, k, sent, "targeted_keyword_strong", "; ".join(b)))
    cand = pd.DataFrame(cand, columns=["row", "k", "sentence", "selection_method", "candidate_cues"])
    cand["year"] = corpus.year.to_numpy()[cand.row]
    cand["period"] = cand.year.apply(C.period_of)
    picks = []
    for meth, n in N_TARGET.items():
        for per in ("2016-2022", "2023-2025"):
            pool = cand[(cand.selection_method == meth) & (cand.period == per)]
            pool = pool.drop_duplicates("row")                  # at most one sentence per paper
            picks.append(pool.sample(n=n // 2, random_state=C.SEED))
    picks = pd.concat(picks).reset_index(drop=True)
    picks["paper_id"] = [f"P10T_{i + 1:04d}" for i in range(len(picks))]
    picks["sentence_id"] = picks.paper_id + "_S1"
    tp = corpus.iloc[picks.row][["year", "title", "abstract", "venue", "source"]].reset_index(drop=True)
    tp.insert(0, "paper_id", picks.paper_id)
    tp["selection_method"] = "targeted_parent_paper"
    tp["review_status"] = "pending"
    tp["topic_required"] = False      # optional: only needed for topic x claim on the targeted pool
    tp["frozen_topic_labels"] = ""
    tp["double_annotate"] = False     # topics for targeted parents: single annotator is enough
    ts = picks[["sentence_id", "paper_id", "year", "sentence", "selection_method", "candidate_cues"]].copy()
    ts["review_status"] = "pending"
    ts["frozen_claim_label"] = ""
    ts["double_annotate"] = True       # rare-class items are always double-annotated

    papers = pd.concat([p, tp], ignore_index=True)
    sents = pd.concat([s, ts], ignore_index=True)
    for col in ("annotator_A_topics", "annotator_B_topics", "adjudicated_topics", "final_topic_labels",
                "final_label_provenance", "notes"):
        papers[col] = ""
    for col in ("annotator_A_claim", "annotator_B_claim", "adjudicated_claim", "final_claim_label",
                "final_label_provenance", "notes"):
        sents[col] = ""
    papers.loc[papers.review_status == "reviewed_phase6_frozen", "final_topic_labels"] = papers.frozen_topic_labels
    papers.loc[papers.review_status == "reviewed_phase6_frozen", "final_label_provenance"] = "phase6_frozen_reference"
    sents.loc[sents.review_status == "reviewed_phase6_frozen", "final_claim_label"] = sents.frozen_claim_label
    sents.loc[sents.review_status == "reviewed_phase6_frozen", "final_label_provenance"] = "phase6_frozen_reference"
    papers.to_csv(PAPERS_V2, index=False, encoding="utf-8")
    sents.to_csv(SENTS_V2, index=False, encoding="utf-8")

    # ---- blind annotator sheets (no selection method, no labels, shuffled)
    pend_p = papers[papers.review_status == "pending"]
    pend_s = sents[sents.review_status == "pending"]
    for who in ("A", "B"):
        pp = pend_p if who == "A" else pend_p[pend_p.double_annotate]
        ss = pend_s if who == "A" else pend_s[pend_s.double_annotate]
        pp = pp.sample(frac=1, random_state=C.SEED + (who == "B"))[["paper_id", "title", "abstract", "topic_required"]].copy()
        pp["topic_labels"] = ""
        pp["notes"] = ""
        abstracts = papers.set_index("paper_id").abstract
        ss = ss.sample(frac=1, random_state=C.SEED + (who == "B"))[["sentence_id", "paper_id", "sentence"]].copy()
        ss["paper_abstract_for_context"] = ss.paper_id.map(abstracts)
        ss["claim_label"] = ""
        ss["notes"] = ""
        pp.to_csv(OUT / f"annotator_{who}_papers_blind.csv", index=False, encoding="utf-8")
        ss.to_csv(OUT / f"annotator_{who}_sentences_blind.csv", index=False, encoding="utf-8")

    summary = {
        "papers_total": len(papers), "sentences_total": len(sents),
        "papers_by_status": papers.review_status.value_counts().to_dict(),
        "sentences_by_status": sents.review_status.value_counts().to_dict(),
        "sentences_by_selection": sents.selection_method.value_counts().to_dict(),
        "double_annotate_papers": int(papers.double_annotate.sum()),
        "double_annotate_sentences": int(sents.double_annotate.sum()),
        "targeted_candidate_pool_sizes": cand.groupby(["selection_method", "period"]).size().rename("n").reset_index().to_dict("records"),
        "seed": C.SEED,
    }
    (OUT / "build_summary.json").write_text(json.dumps(summary, indent=2, default=int), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=int))


# ----------------------------------------------------------------- agreement
def kappa(a, b, labels):
    a, b = list(a), list(b)
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def topic_agreement(A, B, source):
    rows = []
    jac = [len(set(x) & set(y)) / len(set(x) | set(y)) if (x or y) else 1.0 for x, y in zip(A, B)]
    rows.append({"source": source, "task": "topic", "measure": "mean_jaccard", "label": "ALL",
                 "n_items": len(A), "value": float(np.mean(jac)) if jac else np.nan})
    rows.append({"source": source, "task": "topic", "measure": "exact_set_match", "label": "ALL",
                 "n_items": len(A), "value": float(np.mean([set(x) == set(y) for x, y in zip(A, B)])) if A else np.nan})
    for t in C.TOPICS:
        a = [int(t in x) for x in A]; b = [int(t in y) for y in B]
        rows.append({"source": source, "task": "topic", "measure": "percent_agreement", "label": t,
                     "n_items": len(A), "positives_A": sum(a), "positives_B": sum(b),
                     "value": float(np.mean([x == y for x, y in zip(a, b)])) if a else np.nan})
        rows.append({"source": source, "task": "topic", "measure": "cohens_kappa", "label": t,
                     "n_items": len(A), "positives_A": sum(a), "positives_B": sum(b), "value": kappa(a, b, [0, 1])})
    return rows


def claim_agreement(a, b, source):
    rows = [{"source": source, "task": "claim", "measure": "cohens_kappa", "label": "ALL",
             "n_items": len(a), "value": kappa(a, b, C.CLAIMS)},
            {"source": source, "task": "claim", "measure": "percent_agreement", "label": "ALL",
             "n_items": len(a), "value": float(np.mean([x == y for x, y in zip(a, b)])) if a else np.nan}]
    for ra in C.CLAIMS:
        for rb in C.CLAIMS:
            rows.append({"source": source, "task": "claim", "measure": "confusion_count",
                         "label": f"A={ra} | B={rb}", "n_items": len(a),
                         "value": sum(x == ra and y == rb for x, y in zip(a, b))})
    return rows


def agreement():
    rows = []
    # Phase 3 pilot files, reported for transparency
    ta = pd.read_csv(C.ROOT / "phase3/topics_annotator_A.csv", keep_default_na=False)
    tb = pd.read_csv(C.ROOT / "phase3/topics_annotator_B.csv", keep_default_na=False)
    ca = pd.read_csv(C.ROOT / "phase3/claims_annotator_A.csv", keep_default_na=False)
    cb = pd.read_csv(C.ROOT / "phase3/claims_annotator_B.csv", keep_default_na=False)
    tb = ta[["paper_id"]].merge(tb, on="paper_id"); cb = ca[["sentence_id"]].merge(cb, on="sentence_id")
    sp = lambda v: [x.strip() for x in str(v).split(";") if x.strip()]
    pilot_src = "phase3_pilot_files (A and B are byte-identical in label content — NOT evidence of independent agreement)"
    rows += topic_agreement([sp(x) for x in ta.topic_labels], [sp(x) for x in tb.topic_labels], pilot_src)
    rows += claim_agreement(ca.claim_label.tolist(), cb.claim_label.tolist(), pilot_src)

    status = {"phase3_identical_files": bool((ta.topic_labels.values == tb.topic_labels.values).all()
                                              and (ca.claim_label.values == cb.claim_label.values).all())}
    if PAPERS_V2.exists():
        p = pd.read_csv(PAPERS_V2, keep_default_na=False)
        s = pd.read_csv(SENTS_V2, keep_default_na=False)
        pb = p[(p.annotator_A_topics != "") & (p.annotator_B_topics != "")]
        sb = s[(s.annotator_A_claim != "") & (s.annotator_B_claim != "")]
        status.update({"v2_double_annotated_papers": len(pb), "v2_double_annotated_sentences": len(sb)})
        if len(pb):
            rows += topic_agreement([sp(x) for x in pb.annotator_A_topics], [sp(x) for x in pb.annotator_B_topics],
                                    "phase10_v2_double_annotation")
        if len(sb):
            for subset, g in [("all", sb), ("random_only", sb[sb.selection_method == "random_stratified_phase6"]),
                              ("targeted_only", sb[sb.selection_method.str.startswith("targeted_keyword")])]:
                if len(g):
                    rows += claim_agreement(g.annotator_A_claim.str.strip().str.title().tolist(),
                                            g.annotator_B_claim.str.strip().str.title().tolist(),
                                            f"phase10_v2_double_annotation[{subset}]")
        if not len(pb) and not len(sb):
            rows.append({"source": "phase10_v2_double_annotation", "task": "status", "measure": "not_computed",
                         "label": "No item has both annotator_A and annotator_B filled in yet", "n_items": 0,
                         "value": np.nan})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "annotation_agreement.csv", index=False)
    print(json.dumps(status, indent=2))
    print(out[out.measure.isin(["cohens_kappa", "mean_jaccard", "percent_agreement", "not_computed"]) & (out.label.isin(["ALL"]) | (out.task == "status"))].to_string(index=False))


# ------------------------------------------------------------------ finalize
def finalize(allow_single=False):
    p = pd.read_csv(PAPERS_V2, keep_default_na=False)
    s = pd.read_csv(SENTS_V2, keep_default_na=False)
    sp = lambda v: sorted({x.strip() for x in str(v).split(";") if x.strip()})
    bad = []
    for i, r in p[p.review_status != "reviewed_phase6_frozen"].iterrows():
        a, b, adj = sp(r.annotator_A_topics), sp(r.annotator_B_topics), sp(r.adjudicated_topics)
        for lab in a + b + adj:
            if lab not in C.TOPICS:
                bad.append(f"{r.paper_id}: unknown topic '{lab}'")
        if adj:
            p.at[i, "final_topic_labels"] = "; ".join(adj); p.at[i, "final_label_provenance"] = "adjudicated"
        elif a and b and a == b:
            p.at[i, "final_topic_labels"] = "; ".join(a); p.at[i, "final_label_provenance"] = "double_annotated_agreed"
        elif a and (not r.double_annotate or allow_single):
            p.at[i, "final_topic_labels"] = "; ".join(a)
            p.at[i, "final_label_provenance"] = (
                "ai_assisted_human_reviewed_A"
                if allow_single else "single_annotator_A"
            )
    for i, r in s[s.review_status != "reviewed_phase6_frozen"].iterrows():
        a, b, adj = (str(x).strip().title() for x in (r.annotator_A_claim, r.annotator_B_claim, r.adjudicated_claim))
        for lab in (a, b, adj):
            if lab and lab not in C.CLAIMS:
                bad.append(f"{r.sentence_id}: unknown claim '{lab}'")
        if adj:
            s.at[i, "final_claim_label"] = adj; s.at[i, "final_label_provenance"] = "adjudicated"
        elif a and b and a == b:
            s.at[i, "final_claim_label"] = a; s.at[i, "final_label_provenance"] = "double_annotated_agreed"
        elif a and (not r.double_annotate or allow_single):
            s.at[i, "final_claim_label"] = a
            s.at[i, "final_label_provenance"] = (
                "ai_assisted_human_reviewed_A"
                if allow_single else "single_annotator_A"
            )
    if bad:
        sys.exit("Fix these before finalising:\n" + "\n".join(bad[:50]))
    p.loc[p.final_topic_labels != "", "review_status"] = np.where(
        p.loc[p.final_topic_labels != "", "review_status"] == "reviewed_phase6_frozen", "reviewed_phase6_frozen", "reviewed_v2")
    s.loc[s.final_claim_label != "", "review_status"] = np.where(
        s.loc[s.final_claim_label != "", "review_status"] == "reviewed_phase6_frozen", "reviewed_phase6_frozen", "reviewed_v2")
    p.to_csv(PAPERS_V2, index=False); s.to_csv(SENTS_V2, index=False)
    rp = p[p.final_topic_labels != ""][["paper_id", "year", "title", "abstract", "venue", "source", "selection_method",
                                         "final_label_provenance", "final_topic_labels"]].rename(columns={"final_topic_labels": "topic_labels"})
    rs = s[s.final_claim_label != ""][["sentence_id", "paper_id", "year", "sentence", "selection_method",
                                       "final_label_provenance", "final_claim_label"]].rename(columns={"final_claim_label": "claim_label"})
    rp.to_csv(OUT / "reference_v2_papers.csv", index=False); rs.to_csv(OUT / "reference_v2_sentences.csv", index=False)
    unresolved = int(((s.annotator_A_claim != "") & (s.final_claim_label == "")).sum())
    print(f"Finalised papers: {len(rp)} | sentences: {len(rs)} | sentences awaiting adjudication: {unresolved}")
    print(rs.groupby(["selection_method", "claim_label"]).size().to_string())


# -------------------------------------------------------------------- freeze
def freeze(force: bool):
    from datetime import datetime, timezone
    rp, rs = OUT / "reference_v2_papers.csv", OUT / "reference_v2_sentences.csv"
    man = OUT / "reference_v2_manifest.json"
    if not (rp.exists() and rs.exists()):
        sys.exit("Run `finalize` first.")
    if man.exists() and not force:
        sys.exit(f"{man} exists — the v2 reference is already frozen. Use --force only for a deliberate re-freeze.")
    p, s = pd.read_csv(rp, keep_default_na=False), pd.read_csv(rs, keep_default_na=False)
    m = {"frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "papers": len(p), "sentences": len(s),
         "sentences_by_selection": s.selection_method.value_counts().to_dict(),
         "claim_distribution_random_sample": s[s.selection_method == "random_stratified_phase6"].claim_label.value_counts().to_dict(),
         "claim_distribution_targeted": s[s.selection_method.str.startswith("targeted")].claim_label.value_counts().to_dict(),
         "label_provenance": s.final_label_provenance.value_counts().to_dict(),
         "files": {"papers": {"path": rp.as_posix(), "sha256": C.sha256_file(rp)},
                   "sentences": {"path": rs.as_posix(), "sha256": C.sha256_file(rs)}}}
    man.write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "command",
        choices=["build", "agreement", "finalize", "freeze"]
    )

    ap.add_argument("--force", action="store_true")

    ap.add_argument(
        "--allow-single",
        action="store_true",
        help="Allow AI-assisted, human-reviewed Annotator A labels"
    )

    a = ap.parse_args()

    {
        "build": lambda: build(a.force),
        "agreement": agreement,
        "finalize": lambda: finalize(a.allow_single),
        "freeze": lambda: freeze(a.force)
    }[a.command]()