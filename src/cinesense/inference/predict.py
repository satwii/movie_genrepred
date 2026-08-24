from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from cinesense.config import load_config, project_path
from cinesense.models.fusion import build_model
from cinesense.training.thresholds import load_thresholds


class CineSensePredictor:
    def __init__(self, config_path: str, checkpoint_path: str, thresholds_path: str, device: str | None = None):
        import os
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.config_path = config_path
        self.cfg = load_config(config_path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        state = torch.load(project_path(config_path, checkpoint_path), map_location="cpu", weights_only=False)
        self.architecture = state["architecture"]
        self.genres = state["genres"]
        model_cfg = state["model_config"]
        self.model = build_model(
            self.architecture, state["image_dim"], state["text_dim"], state["num_labels"],
            int(model_cfg["projection_dim"]), int(model_cfg["hidden_dim"]), float(model_cfg["dropout"]),
        )
        self.model.load_state_dict(state["state_dict"])
        self.model.to(self.device).eval()
        self.thresholds = load_thresholds(project_path(config_path, thresholds_path), self.genres)
        self.clip_processor = CLIPProcessor.from_pretrained(
            self.cfg["features"]["clip_model"], local_files_only=True, use_fast=False
        )
        self.clip_model = CLIPModel.from_pretrained(
            self.cfg["features"]["clip_model"], local_files_only=True
        ).to(self.device).eval()
        self.sbert = SentenceTransformer(
            self.cfg["features"]["sbert_model"], device="cpu", local_files_only=True
        )

    @staticmethod
    def build_text(title: str, overview: str, tagline: str) -> str:
        overview = overview.strip() or "[NO_OVERVIEW]"
        tagline = tagline.strip() or "[NO_TAGLINE]"
        return f"Title: {title.strip()}. Overview: {overview}. Tagline: {tagline}."

    def predict(self, poster: Image.Image, title: str, overview: str, tagline: str) -> dict:
        torch = self.torch
        poster = poster.convert("RGB")
        inputs = self.clip_processor(images=[poster], return_tensors="pt")
        with torch.inference_mode():
            image = self.clip_model.get_image_features(pixel_values=inputs["pixel_values"].to(self.device))
            image = torch.nn.functional.normalize(image, dim=1)
        text_np = self.sbert.encode([self.build_text(title, overview, tagline)], normalize_embeddings=True).astype(np.float32)
        text = torch.from_numpy(text_np).to(self.device)
        with torch.inference_mode():
            if self.architecture == "gated":
                logits, gate = self.model(image, text, return_gate=True)
                visual_contribution = float(gate.mean().cpu())
            elif self.architecture == "text":
                logits = self.model(None, text)
                visual_contribution = 0.0
            elif self.architecture == "image":
                logits = self.model(image, None)
                visual_contribution = 1.0
            else:
                logits = self.model(image, text)
                visual_contribution = None
            probabilities = torch.sigmoid(logits).cpu().numpy()[0]
        rows = []
        for genre, probability, threshold in zip(self.genres, probabilities, self.thresholds):
            rows.append({
                "genre": genre,
                "probability": float(probability),
                "threshold": float(threshold),
                "selected": bool(probability >= threshold),
            })
        rows.sort(key=lambda item: item["probability"], reverse=True)
        return {
            "predictions": rows,
            "visual_contribution": visual_contribution,
            "text_contribution": None if visual_contribution is None else 1.0 - visual_contribution,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict movie genres from a poster and text.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--thresholds", required=True)
    parser.add_argument("--poster", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--overview", default="")
    parser.add_argument("--tagline", default="")
    args = parser.parse_args()
    predictor = CineSensePredictor(args.config, args.checkpoint, args.thresholds)
    with Image.open(args.poster) as poster:
        result = predictor.predict(poster, args.title, args.overview, args.tagline)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
