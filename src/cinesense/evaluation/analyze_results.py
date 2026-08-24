from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cinesense.config import load_config, project_path
from cinesense.data.clean import parse_genres
from cinesense.data.dataset import EmbeddingDataset, load_embeddings
from cinesense.evaluation.metrics import multilabel_metrics
from cinesense.models.fusion import build_model
from cinesense.training.thresholds import load_thresholds
from cinesense.training.train import predict, split_indices


COLORS = {"low": "#D95F59", "medium": "#E6A33A", "high": "#3A7CA5"}


def load_model(checkpoint_path: Path, device):
    import torch

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = state["model_config"]
    model = build_model(
        state["architecture"],
        state["image_dim"],
        state["text_dim"],
        state["num_labels"],
        int(cfg["projection_dim"]),
        int(cfg["hidden_dim"]),
        float(cfg["dropout"]),
    )
    model.load_state_dict(state["state_dict"])
    return model.to(device), state


def metric_subset(targets, probabilities, thresholds, mask):
    if int(mask.sum()) == 0:
        return {"rows": 0}
    result = multilabel_metrics(targets[mask], probabilities[mask], thresholds)
    return {
        "rows": int(mask.sum()),
        "micro_f1": result["micro_f1"],
        "macro_f1": result["macro_f1"],
        "mean_average_precision": result["mean_average_precision"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate frozen-result CineSense error analysis.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    args = parser.parse_args()

    import torch
    from torch.utils.data import DataLoader

    cfg = load_config(args.config)
    processed = project_path(args.config, cfg["data"]["processed_dir"])
    split_dir = project_path(args.config, cfg["data"]["splits_dir"])
    model_dir = project_path(args.config, cfg["outputs"]["models_dir"])
    result_dir = project_path(args.config, cfg["outputs"]["results_dir"])
    plot_dir = result_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    image, text, labels = load_embeddings(processed)
    indices = split_indices(processed / "row_ids.csv", split_dir / "split_manifest.csv")
    row_ids = pd.read_csv(processed / "row_ids.csv")["id"].to_numpy()
    metadata = pd.read_csv(project_path(args.config, cfg["data"]["metadata_csv"])).set_index("id")
    genres = json.loads((processed / "genres.json").read_text(encoding="utf-8"))
    thresholds = load_thresholds(model_dir / "gated_asymmetric_thresholds.json", genres)

    test_data = np.load(result_dir / "gated_asymmetric_test.npz")
    test_probabilities = test_data["probabilities"]
    test_targets = test_data["targets"]
    test_gates = test_data["gates"]
    test_ids = row_ids[indices["test"]]
    test_meta = metadata.loc[test_ids].reset_index()

    test_metrics = json.loads((result_dir / "gated_asymmetric_test.json").read_text(encoding="utf-8"))
    supports = np.asarray(test_metrics["support"])
    per_class_f1 = np.asarray(test_metrics["per_class_f1"])
    frequency_order = np.argsort(supports)
    bands = {}
    for name, band_indices in zip(("low", "medium", "high"), np.array_split(frequency_order, 3)):
        bands[name] = band_indices

    class_rows = []
    for idx, genre in enumerate(genres):
        band = next(name for name, members in bands.items() if idx in members)
        class_rows.append({
            "genre": genre,
            "support": int(supports[idx]),
            "f1": float(per_class_f1[idx]),
            "threshold": float(thresholds[idx]),
            "frequency_band": band,
        })
    class_frame = pd.DataFrame(class_rows).sort_values("f1", ascending=False)
    class_frame.to_csv(result_dir / "test_per_genre.csv", index=False)

    ordered = class_frame.sort_values("f1")
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(
        ordered["genre"],
        ordered["f1"],
        color=[COLORS[value] for value in ordered["frequency_band"]],
    )
    ax.axvline(test_metrics["macro_f1"], color="#263238", linestyle="--", label="Macro-F1")
    ax.set(xlabel="Test F1", title="CineSense per-genre test performance")
    ax.set_xlim(0, 0.85)
    ax.grid(axis="x", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "test_per_genre_f1.png", dpi=180)
    plt.close(fig)

    band_rows = []
    for name, members in bands.items():
        band_rows.append({
            "frequency_band": name,
            "genres": len(members),
            "mean_support": float(supports[members].mean()),
            "mean_f1": float(per_class_f1[members].mean()),
        })
    band_frame = pd.DataFrame(band_rows)
    band_frame.to_csv(result_dir / "test_frequency_bands.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(band_frame["frequency_band"], band_frame["mean_f1"], color=[COLORS[x] for x in band_frame["frequency_band"]])
    ax.set(xlabel="Training-frequency band", ylabel="Mean test F1", title="Long-tail performance by frequency band")
    ax.set_ylim(0, 0.7)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(plot_dir / "test_frequency_bands.png", dpi=180)
    plt.close(fig)

    overview_missing = test_meta["overview"].isna() | test_meta["overview"].fillna("").str.strip().eq("")
    tagline_missing = test_meta["tagline"].isna() | test_meta["tagline"].fillna("").str.strip().eq("")
    missingness = {
        "overview_present": metric_subset(test_targets, test_probabilities, thresholds, ~overview_missing.to_numpy()),
        "overview_missing": metric_subset(test_targets, test_probabilities, thresholds, overview_missing.to_numpy()),
        "tagline_present": metric_subset(test_targets, test_probabilities, thresholds, ~tagline_missing.to_numpy()),
        "tagline_missing": metric_subset(test_targets, test_probabilities, thresholds, tagline_missing.to_numpy()),
    }
    (result_dir / "test_missingness_analysis.json").write_text(json.dumps(missingness, indent=2), encoding="utf-8")

    pair_counts = Counter()
    for raw in test_meta["genres_list"]:
        items = sorted(parse_genres(raw))
        for left in range(len(items)):
            for right in range(left + 1, len(items)):
                pair_counts[(items[left], items[right])] += 1
    pair_rows = []
    test_pred = test_probabilities >= thresholds
    genre_lookup = {genre: idx for idx, genre in enumerate(genres)}
    for (left, right), support in pair_counts.most_common(10):
        actual_mask = np.logical_and(test_targets[:, genre_lookup[left]] == 1, test_targets[:, genre_lookup[right]] == 1)
        both_predicted = np.logical_and(test_pred[:, genre_lookup[left]], test_pred[:, genre_lookup[right]])
        pair_rows.append({
            "genre_1": left,
            "genre_2": right,
            "support": support,
            "both_labels_recalled": float(both_predicted[actual_mask].mean()),
        })
    pd.DataFrame(pair_rows).to_csv(result_dir / "test_top_genre_pairs.csv", index=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    validation_loader = DataLoader(
        EmbeddingDataset(image, text, labels, indices["validation"]),
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
    )
    validation_outputs = {}
    for run in ("text_bce", "image_bce", "gated_asymmetric"):
        model, state = load_model(model_dir / f"{run}.pt", device)
        probs, targets, gates = predict(model, validation_loader, state["architecture"], device)
        validation_outputs[run] = {"probabilities": probs, "targets": targets, "gates": gates}
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    text_thresholds = load_thresholds(model_dir / "text_bce_thresholds.json", genres)
    image_thresholds = load_thresholds(model_dir / "image_bce_thresholds.json", genres)
    truth = validation_outputs["gated_asymmetric"]["targets"].astype(bool)
    text_pred = validation_outputs["text_bce"]["probabilities"] >= text_thresholds
    image_pred = validation_outputs["image_bce"]["probabilities"] >= image_thresholds
    fusion_pred = validation_outputs["gated_asymmetric"]["probabilities"] >= thresholds
    text_sample_f1 = np.array([
        multilabel_metrics(t[None, :], p[None, :].astype(float), 0.5)["micro_f1"]
        for t, p in zip(truth, text_pred)
    ])
    image_sample_f1 = np.array([
        multilabel_metrics(t[None, :], p[None, :].astype(float), 0.5)["micro_f1"]
        for t, p in zip(truth, image_pred)
    ])
    fusion_sample_f1 = np.array([
        multilabel_metrics(t[None, :], p[None, :].astype(float), 0.5)["micro_f1"]
        for t, p in zip(truth, fusion_pred)
    ])
    disagreement = {
        "text_better_than_image": int((text_sample_f1 > image_sample_f1).sum()),
        "image_better_than_text": int((image_sample_f1 > text_sample_f1).sum()),
        "equal_text_image": int((image_sample_f1 == text_sample_f1).sum()),
        "fusion_improves_over_both": int(((fusion_sample_f1 > text_sample_f1) & (fusion_sample_f1 > image_sample_f1)).sum()),
        "fusion_worse_than_best_unimodal": int((fusion_sample_f1 < np.maximum(text_sample_f1, image_sample_f1)).sum()),
    }
    (result_dir / "validation_modality_disagreement.json").write_text(json.dumps(disagreement, indent=2), encoding="utf-8")

    validation_ids = row_ids[indices["validation"]]
    validation_meta = metadata.loc[validation_ids].reset_index()
    gate_mean = validation_outputs["gated_asymmetric"]["gates"].mean(axis=1)
    qualitative = []
    selected_indices = np.unique(np.concatenate([
        np.argsort(gate_mean)[:4],
        np.argsort(gate_mean)[-4:],
        np.argsort(fusion_sample_f1 - np.maximum(text_sample_f1, image_sample_f1))[-4:],
    ]))
    for idx in selected_indices:
        actual = [genres[i] for i in np.flatnonzero(truth[idx])]
        predicted = [genres[i] for i in np.flatnonzero(fusion_pred[idx])]
        qualitative.append({
            "id": int(validation_meta.iloc[idx]["id"]),
            "title": validation_meta.iloc[idx]["title"],
            "actual_genres": " | ".join(actual),
            "predicted_genres": " | ".join(predicted),
            "visual_gate": float(gate_mean[idx]),
            "text_gate": float(1 - gate_mean[idx]),
            "fusion_sample_f1": float(fusion_sample_f1[idx]),
        })
    pd.DataFrame(qualitative).to_csv(result_dir / "validation_qualitative_examples.csv", index=False)

    gate_flat = test_gates.mean(axis=1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(gate_flat, bins=24, color="#3A7CA5", alpha=0.85)
    ax.axvline(gate_flat.mean(), color="#D95F59", linestyle="--", label=f"Mean={gate_flat.mean():.3f}")
    ax.set(xlabel="Visual gate contribution", ylabel="Movies", title="Test-set modality contribution distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "test_gate_distribution.png", dpi=180)
    plt.close(fig)

    print(json.dumps({
        "per_genre_csv": str(result_dir / "test_per_genre.csv"),
        "frequency_bands": band_rows,
        "missingness": missingness,
        "modality_disagreement": disagreement,
        "plots": [str(path) for path in sorted(plot_dir.glob("*.png"))],
    }, indent=2))


if __name__ == "__main__":
    main()
