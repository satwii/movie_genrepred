import pandas as pd

from cinesense.data.clean import duplicate_group_ids
from cinesense.data.split import grouped_multilabel_split, validate_splits


def test_grouped_split_has_no_duplicate_leakage():
    rows = []
    genres = ["Drama", "Comedy", "Action"]
    for idx in range(60):
        rows.append({
            "id": idx,
            "title": "duplicate" if idx in (0, 1) else f"title {idx}",
            "overview": f"plot {idx}",
            "genres_list": str([genres[idx % 3]]),
        })
    df = pd.DataFrame(rows)
    df["duplicate_group"] = duplicate_group_ids(df)
    df["split"] = grouped_multilabel_split(df, seed=42)
    summary = validate_splits(df)
    assert summary["duplicate_group_leakage"] == 0
    assert df.loc[df["id"].isin([0, 1]), "split"].nunique() == 1
