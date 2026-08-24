from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from cinesense.config import load_config, project_path
from cinesense.data.clean import duplicate_group_ids, genre_vocabulary, parse_genres


def grouped_multilabel_split(
    df: pd.DataFrame,
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> np.ndarray:
    """Greedy group-preserving iterative allocation for multi-label data.

    Exact duplicate groups are indivisible. Groups containing rare labels are placed
    first; each placement minimizes normalized size and per-label target deficits.
    """
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("Split fractions must sum to one.")
    names = np.array(["train", "validation", "test"])
    genres = genre_vocabulary(df["genres_list"])
    genre_to_idx = {g: i for i, g in enumerate(genres)}
    labels = np.zeros((len(df), len(genres)), dtype=np.int32)
    for row_idx, raw in enumerate(df["genres_list"]):
        for genre in parse_genres(raw):
            labels[row_idx, genre_to_idx[genre]] = 1

    groups = df.groupby("duplicate_group", sort=False).indices
    group_items = []
    total_labels = labels.sum(axis=0).astype(float)
    rarity_weights = 1.0 / np.maximum(total_labels, 1.0)
    for group_id, indices in groups.items():
        idx = np.asarray(indices, dtype=np.int64)
        group_labels = labels[idx].sum(axis=0)
        rarity = float((group_labels > 0) @ rarity_weights)
        group_items.append((group_id, idx, group_labels, rarity))

    rng = random.Random(seed)
    rng.shuffle(group_items)
    group_items.sort(key=lambda x: (x[3], len(x[1])), reverse=True)

    target_sizes = np.asarray(fractions) * len(df)
    target_labels = np.outer(np.asarray(fractions), total_labels)
    sizes = np.zeros(3, dtype=float)
    counts = np.zeros((3, len(genres)), dtype=float)
    assignment = np.empty(len(df), dtype=object)

    for _, indices, group_labels, _ in group_items:
        scores = []
        for split_idx in range(3):
            next_size = sizes[split_idx] + len(indices)
            size_over = max(0.0, next_size - target_sizes[split_idx]) / max(target_sizes[split_idx], 1)
            size_deficit = max(0.0, target_sizes[split_idx] - sizes[split_idx]) / max(target_sizes[split_idx], 1)
            before = np.abs(target_labels[split_idx] - counts[split_idx])
            after = np.abs(target_labels[split_idx] - (counts[split_idx] + group_labels))
            label_gain = float(((before - after) * rarity_weights).sum())
            scores.append(3.0 * size_over - size_deficit - 8.0 * label_gain)
        chosen = int(np.argmin(scores))
        assignment[indices] = names[chosen]
        sizes[chosen] += len(indices)
        counts[chosen] += group_labels
    return assignment


def validate_splits(df: pd.DataFrame) -> dict:
    group_leakage = int((df.groupby("duplicate_group")["split"].nunique() > 1).sum())
    id_overlap = 0
    split_sets = {name: set(df.loc[df["split"] == name, "id"]) for name in ("train", "validation", "test")}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        id_overlap += len(split_sets[left] & split_sets[right])
    if group_leakage or id_overlap:
        raise AssertionError(f"Invalid splits: group_leakage={group_leakage}, id_overlap={id_overlap}")
    summary = {"rows": len(df), "duplicate_group_leakage": group_leakage, "id_overlap": id_overlap, "splits": {}}
    all_genres = genre_vocabulary(df["genres_list"])
    for name in ("train", "validation", "test"):
        part = df[df["split"] == name]
        counts = Counter(g for raw in part["genres_list"] for g in parse_genres(raw))
        summary["splits"][name] = {
            "rows": len(part),
            "fraction": len(part) / len(df),
            "genre_counts": {g: counts[g] for g in all_genres},
        }
    return summary


def create_splits(metadata_csv: Path, output_dir: Path, seed: int, fractions: tuple[float, float, float]) -> dict:
    df = pd.read_csv(metadata_csv)
    required = {"id", "title", "overview", "genres_list"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df["duplicate_group"] = duplicate_group_ids(df)
    df["split"] = grouped_multilabel_split(df, fractions=fractions, seed=seed)
    summary = validate_splits(df)
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = ["id", "duplicate_group"]
    for name in ("train", "validation", "test"):
        df.loc[df["split"] == name, columns].to_csv(output_dir / f"{name}_ids.csv", index=False)
    df[["id", "duplicate_group", "split"]].to_csv(output_dir / "split_manifest.csv", index=False)
    (output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Create permanent duplicate-safe CineSense splits.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data = cfg["data"]
    fractions = (float(data["train_fraction"]), float(data["validation_fraction"]), float(data["test_fraction"]))
    summary = create_splits(
        project_path(args.config, data["metadata_csv"]),
        project_path(args.config, data["splits_dir"]),
        int(cfg["project"]["seed"]),
        fractions,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

