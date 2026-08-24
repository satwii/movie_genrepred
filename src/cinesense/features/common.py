from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cinesense.data.clean import genre_vocabulary, parse_genres, structured_text


def metadata_and_labels(csv_path: Path, output_dir: Path):
    df = pd.read_csv(csv_path)
    genres = genre_vocabulary(df["genres_list"])
    lookup = {genre: idx for idx, genre in enumerate(genres)}
    labels = np.zeros((len(df), len(genres)), dtype=np.float32)
    for row_idx, raw in enumerate(df["genres_list"]):
        for genre in parse_genres(raw):
            labels[row_idx, lookup[genre]] = 1.0
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "labels.npy", labels)
    (output_dir / "genres.json").write_text(json.dumps(genres, indent=2), encoding="utf-8")
    df[["id"]].to_csv(output_dir / "row_ids.csv", index=False)
    return df, labels, genres


def l2_normalize(array: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.maximum(denom, 1e-12)

