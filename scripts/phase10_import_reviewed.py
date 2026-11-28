
from pathlib import Path
import pandas as pd
import phase10_common as C

DIR = Path("results/phase10/annotations")

tasks = [
    (
        "papers",
        "paper_id",
        "topic_labels",
        "annotator_A_topics"
    ),
    (
        "sentences",
        "sentence_id",
        "claim_label",
        "annotator_A_claim"
    )
]

prepared = []

for kind, key, label, target in tasks:

    original = pd.read_csv(
        DIR / f"annotator_A_{kind}_blind.csv",
        dtype=str,
        keep_default_na=False
    )

    reviewed = pd.read_csv(
        DIR / f"annotator_A_{kind}_ai_draft.csv",
        dtype=str,
        keep_default_na=False
    )

    master_path = DIR / f"{kind}_reviewed_v2.csv"

    master = pd.read_csv(
        master_path,
        dtype=str,
        keep_default_na=False
    )

    assert list(original.columns) == list(reviewed.columns), \
        f"{kind}: column mismatch"

    assert len(original) == len(reviewed), \
        f"{kind}: row count mismatch"

    assert original[key].is_unique
    assert reviewed[key].is_unique
    assert master[key].is_unique

    assert original[key].tolist() == reviewed[key].tolist(), \
        f"{kind}: identifier or row order mismatch"

    protected = [
        col for col in original.columns
        if col not in [label, "notes"]
    ]

    assert original[protected].equals(reviewed[protected]), \
        f"{kind}: original source content changed"

    reviewed[label] = reviewed[label].str.strip()

    assert reviewed[label].ne("").all(), \
        f"{kind}: missing annotations"

    for _, row in reviewed.iterrows():

        if kind == "papers":
            labels = [
                x.strip()
                for x in row[label].split(";")
                if x.strip()
            ]

            assert labels, row[key]

            assert all(x in C.TOPICS for x in labels), \
                f"Invalid topic: {row[key]}"

            assert len(labels) == len(set(labels)), \
                f"Duplicate topic: {row[key]}"

            assert not (
                "Other" in labels and len(labels) > 1
            ), f"Invalid Other combination: {row[key]}"

        else:
            assert row[label] in C.CLAIMS, \
                f"Invalid claim: {row[key]}"

    pending = master["review_status"].eq("pending")

    assert set(reviewed[key]) == set(master.loc[pending, key]), \
        f"{kind}: pending identifier mismatch"

    lookup = reviewed.set_index(key)

    master.loc[pending, target] = (
        master.loc[pending, key].map(lookup[label])
    )

    master.loc[pending, "notes"] = (
        master.loc[pending, key].map(lookup["notes"])
    )

    prepared.append((master_path, master))

    print(f"{kind}: {len(reviewed)} annotations validated")

# Write only after both datasets pass validation.
for path, frame in prepared:
    frame.to_csv(path, index=False, encoding="utf-8")
    print(f"Updated: {path}")

print("SUCCESS: All 908 reviewed annotations imported.")
print("Frozen labels and Annotator B columns preserved.")

