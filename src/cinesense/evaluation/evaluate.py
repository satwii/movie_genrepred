from __future__ import annotations

import argparse
import json

import numpy as np

from cinesense.config import load_config, project_path
from cinesense.data.dataset import EmbeddingDataset, load_embeddings
from cinesense.evaluation.metrics import multilabel_metrics
from cinesense.models.fusion import build_model
from cinesense.training.thresholds import load_thresholds
from cinesense.training.train import predict, split_indices


def main() -> None:
    parser = argparse.ArgumentParser(description="One-time evaluation on the untouched test split.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--thresholds", required=True)
    parser.add_argument("--confirm-test-evaluation", action="store_true")
    args = parser.parse_args()
    if not args.confirm_test_evaluation:
        raise SystemExit("Refusing to inspect the test set without --confirm-test-evaluation.")
    import torch
    from torch.utils.data import DataLoader

    cfg = load_config(args.config)
    processed = project_path(args.config, cfg["data"]["processed_dir"])
    splits = project_path(args.config, cfg["data"]["splits_dir"])
    image, text, labels = load_embeddings(processed)
    indices = split_indices(processed / "row_ids.csv", splits / "split_manifest.csv")
    checkpoint_path = project_path(args.config, args.checkpoint)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_cfg = state["model_config"]
    model = build_model(
        state["architecture"], state["image_dim"], state["text_dim"], state["num_labels"],
        int(model_cfg["projection_dim"]), int(model_cfg["hidden_dim"]), float(model_cfg["dropout"]),
    )
    model.load_state_dict(state["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    loader = DataLoader(EmbeddingDataset(image, text, labels, indices["test"]), batch_size=int(cfg["training"]["batch_size"]))
    probabilities, targets, gates = predict(model, loader, state["architecture"], device)
    thresholds = load_thresholds(project_path(args.config, args.thresholds), state["genres"])
    metrics = multilabel_metrics(targets, probabilities, thresholds)
    metrics["genres"] = state["genres"]
    if gates is not None:
        metrics["test_gate_mean_visual"] = float(gates.mean())
        metrics["test_gate_mean_text"] = float(1 - gates.mean())
    output = project_path(args.config, cfg["outputs"]["results_dir"]) / f"{checkpoint_path.stem}_test.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    np.savez_compressed(output.with_suffix(".npz"), probabilities=probabilities, targets=targets, gates=gates)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

