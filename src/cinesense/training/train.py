from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from cinesense.config import load_config, project_path
from cinesense.data.dataset import EmbeddingDataset, load_embeddings
from cinesense.evaluation.metrics import multilabel_metrics
from cinesense.models.fusion import build_model
from cinesense.training.losses import build_loss
from cinesense.training.thresholds import optimize_per_class_thresholds, save_thresholds


def split_indices(row_ids_path: Path, manifest_path: Path) -> dict[str, np.ndarray]:
    row_ids = pd.read_csv(row_ids_path)["id"].tolist()
    position = {value: idx for idx, value in enumerate(row_ids)}
    manifest = pd.read_csv(manifest_path)
    return {
        name: np.asarray([position[value] for value in manifest.loc[manifest["split"] == name, "id"]], dtype=np.int64)
        for name in ("train", "validation", "test")
    }


def forward(model, architecture, image, text, return_gate=False):
    if architecture == "text":
        return model(None, text)
    if architecture == "image":
        return model(image, None)
    if architecture == "gated" and return_gate:
        return model(image, text, return_gate=True)
    return model(image, text)


def predict(model, loader, architecture, device):
    import torch

    model.eval()
    probabilities, targets, gates = [], [], []
    with torch.inference_mode():
        for image, text, labels in loader:
            image, text = image.to(device), text.to(device)
            if architecture == "gated":
                logits, gate = forward(model, architecture, image, text, return_gate=True)
                gates.append(gate.cpu().numpy())
            else:
                logits = forward(model, architecture, image, text)
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
            targets.append(labels.numpy())
    gate_array = np.concatenate(gates) if gates else None
    return np.concatenate(probabilities), np.concatenate(targets), gate_array


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CineSense on precomputed CLIP and SBERT embeddings.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--architecture", choices=["text", "image", "concat", "gated"], default=None)
    parser.add_argument("--loss", choices=["bce", "focal", "asymmetric"], default=None)
    args = parser.parse_args()
    try:
        import torch
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise RuntimeError("Install PyTorch before training.") from exc

    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processed = project_path(args.config, cfg["data"]["processed_dir"])
    splits_dir = project_path(args.config, cfg["data"]["splits_dir"])
    image, text, labels = load_embeddings(processed)
    indices = split_indices(processed / "row_ids.csv", splits_dir / "split_manifest.csv")
    architecture = args.architecture or cfg["model"]["architecture"]
    loss_name = args.loss or cfg["training"]["loss"]
    batch_size = int(cfg["training"]["batch_size"])
    loaders = {
        name: DataLoader(EmbeddingDataset(image, text, labels, idx), batch_size=batch_size, shuffle=(name == "train"))
        for name, idx in indices.items()
    }
    model_cfg = cfg["model"]
    model = build_model(
        architecture, image.shape[1], text.shape[1], labels.shape[1],
        int(model_cfg["projection_dim"]), int(model_cfg["hidden_dim"]), float(model_cfg["dropout"]),
    ).to(device)
    train_cfg = cfg["training"]
    criterion = build_loss(loss_name, float(train_cfg["gamma_positive"]), float(train_cfg["gamma_negative"]), float(train_cfg["clip"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(train_cfg["learning_rate"]), weight_decay=float(train_cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_state, best_score, patience_left = None, -1.0, int(train_cfg["patience"])
    history = []
    for epoch in range(1, int(train_cfg["epochs"]) + 1):
        model.train()
        losses = []
        for image_batch, text_batch, target_batch in loaders["train"]:
            image_batch, text_batch, target_batch = image_batch.to(device), text_batch.to(device), target_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = forward(model, architecture, image_batch, text_batch)
            loss = criterion(logits, target_batch)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_probs, val_targets, _ = predict(model, loaders["validation"], architecture, device)
        score = multilabel_metrics(val_targets, val_probs, 0.5)["micro_f1"]
        scheduler.step(score)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_micro_f1_at_0.5": score})
        print(history[-1])
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience_left = int(train_cfg["patience"])
        else:
            patience_left -= 1
            if patience_left == 0:
                break

    model.load_state_dict(best_state)
    val_probs, val_targets, val_gates = predict(model, loaders["validation"], architecture, device)
    grid_cfg = train_cfg["threshold_grid"]
    grid = np.arange(float(grid_cfg["start"]), float(grid_cfg["stop"]) + 1e-9, float(grid_cfg["step"]))
    thresholds = optimize_per_class_thresholds(val_targets, val_probs, grid)
    genres = json.loads((processed / "genres.json").read_text(encoding="utf-8"))
    models_dir = project_path(args.config, cfg["outputs"]["models_dir"])
    results_dir = project_path(args.config, cfg["outputs"]["results_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"{architecture}_{loss_name}"
    checkpoint = {
        "state_dict": best_state,
        "architecture": architecture,
        "loss": loss_name,
        "image_dim": image.shape[1],
        "text_dim": text.shape[1],
        "num_labels": labels.shape[1],
        "model_config": model_cfg,
        "genres": genres,
    }
    torch.save(checkpoint, models_dir / f"{run_name}.pt")
    save_thresholds(models_dir / f"{run_name}_thresholds.json", genres, thresholds)
    result = {
        "run": run_name,
        "device": str(device),
        "best_validation_micro_f1_at_0.5": best_score,
        "validation_metrics_class_thresholds": multilabel_metrics(val_targets, val_probs, thresholds),
        "history": history,
    }
    if val_gates is not None:
        result["validation_gate_mean_visual"] = float(val_gates.mean())
        result["validation_gate_mean_text"] = float(1 - val_gates.mean())
    (results_dir / f"{run_name}_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved {models_dir / f'{run_name}.pt'}")
    print("Test split remains untouched. Run cinesense-evaluate once after model selection.")


if __name__ == "__main__":
    main()

