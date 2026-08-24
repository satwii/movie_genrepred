from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from cinesense.config import load_config, project_path
from cinesense.features.common import l2_normalize, metadata_and_labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute float32 CLIP poster embeddings.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--device", default=None, help="cpu, cuda, or omit for auto")
    args = parser.parse_args()
    cfg = load_config(args.config)
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as exc:
        raise RuntimeError("Install torch and transformers before extracting CLIP features.") from exc

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    metadata = project_path(args.config, cfg["data"]["metadata_csv"])
    posters = project_path(args.config, cfg["data"]["posters_dir"])
    output = project_path(args.config, cfg["data"]["processed_dir"])
    df, _, _ = metadata_and_labels(metadata, output)
    model_name = cfg["features"]["clip_model"]
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    batch_size = int(cfg["features"]["batch_size"])
    all_features = []
    with torch.inference_mode():
        for start in range(0, len(df), batch_size):
            paths = [posters / str(x) for x in df.iloc[start : start + batch_size]["filename"]]
            missing = [str(p) for p in paths if not p.exists()]
            if missing:
                raise FileNotFoundError(f"Missing posters, first examples: {missing[:5]}")
            images = []
            for path in paths:
                with Image.open(path) as image:
                    images.append(image.convert("RGB").copy())
            inputs = processor(images=images, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device)
            features = model.get_image_features(pixel_values=pixel_values)
            features = torch.nn.functional.normalize(features, dim=1)
            all_features.append(features.cpu().numpy().astype(np.float32))
    embeddings = np.concatenate(all_features, axis=0)
    np.save(output / "clip_image_embeddings.npy", embeddings)
    metadata_out = {"model": model_name, "shape": list(embeddings.shape), "dtype": str(embeddings.dtype), "device": device}
    (output / "clip_metadata.json").write_text(json.dumps(metadata_out, indent=2), encoding="utf-8")
    print(metadata_out)


if __name__ == "__main__":
    main()
