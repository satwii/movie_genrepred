from __future__ import annotations

import argparse
import json

import numpy as np

from cinesense.config import load_config, project_path
from cinesense.data.clean import structured_text
from cinesense.features.common import l2_normalize, metadata_and_labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute float32 SBERT text embeddings.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--device", default=None, help="cpu, cuda, or omit for auto")
    args = parser.parse_args()
    cfg = load_config(args.config)
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Install sentence-transformers before extracting SBERT features.") from exc
    metadata = project_path(args.config, cfg["data"]["metadata_csv"])
    output = project_path(args.config, cfg["data"]["processed_dir"])
    df, _, _ = metadata_and_labels(metadata, output)
    texts = [structured_text(row) for _, row in df.iterrows()]
    model = SentenceTransformer(cfg["features"]["sbert_model"], device=args.device)
    embeddings = model.encode(
        texts,
        batch_size=int(cfg["features"]["batch_size"]),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)
    np.save(output / "sbert_text_embeddings.npy", embeddings)
    metadata_out = {"model": cfg["features"]["sbert_model"], "shape": list(embeddings.shape), "dtype": str(embeddings.dtype)}
    (output / "sbert_metadata.json").write_text(json.dumps(metadata_out, indent=2), encoding="utf-8")
    print(metadata_out)


if __name__ == "__main__":
    main()

