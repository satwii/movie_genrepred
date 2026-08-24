from __future__ import annotations

from pathlib import Path

import numpy as np


class EmbeddingDataset:
    """PyTorch-compatible dataset over precomputed features."""

    def __init__(self, image_features: np.ndarray, text_features: np.ndarray, labels: np.ndarray, indices: np.ndarray):
        self.image_features = image_features
        self.text_features = text_features
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        import torch

        idx = int(self.indices[item])
        return (
            torch.from_numpy(np.array(self.image_features[idx], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(self.text_features[idx], dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(self.labels[idx], dtype=np.float32, copy=True)),
        )


def load_embeddings(processed_dir: str | Path):
    root = Path(processed_dir)
    image = np.load(root / "clip_image_embeddings.npy", mmap_mode="r")
    text = np.load(root / "sbert_text_embeddings.npy", mmap_mode="r")
    labels = np.load(root / "labels.npy", mmap_mode="r")
    if not (len(image) == len(text) == len(labels)):
        raise ValueError("Image, text, and label arrays must have the same row count.")
    return image, text, labels
