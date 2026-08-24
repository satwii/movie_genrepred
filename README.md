# CineSense

Efficient Multimodal and Long-Tail Aware Movie Genre Prediction Using Visual-Language Representations

CineSense predicts all applicable genres for a movie from its poster, title, plot summary, and tagline. The final pipeline combines frozen CLIP poster embeddings and frozen SBERT text embeddings through learned gated fusion, then handles imbalance with Asymmetric Loss and validation-selected per-genre thresholds.

The existing notebooks, datasets, and Keras champions remain intact as historical baselines. Their strongest recorded result, BiLSTM + SBERT ensemble micro-F1 0.6333, is treated as an optimized validation result rather than a final test result.

## Evaluation protocol

- Exact normalized-title and normalized-overview duplicates are grouped transitively before splitting.
- Every duplicate group stays wholly within one split.
- Permanent approximate 70/15/15 train, validation, and test splits live under data/splits.
- Hyperparameters, early stopping, losses, fusion choice, and all 20 thresholds use training/validation only.
- Test evaluation requires an explicit confirmation flag and should run once after model selection.

## Architecture

    poster -> CLIP embedding -> Dense(256) ----\
                                                gate -> Dense(128) -> 20 logits
    structured text -> SBERT -> Dense(256) ----/

The mean gate is reported only as a modality-contribution indicator, not as a complete explanation.

## Layout

    configs/experiment.yaml       Reproducible configuration
    data/splits/                  Permanent duplicate-safe splits
    data/processed/               Generated CLIP/SBERT features
    src/cinesense/data/           Cleaning, splitting, datasets
    src/cinesense/features/       Frozen feature extraction
    src/cinesense/models/         Four ablation architectures
    src/cinesense/training/       Losses, thresholds, training
    src/cinesense/evaluation/     Metrics and error analysis
    src/cinesense/inference/      Prediction pipeline
    app/app.py                    Streamlit interface
    tests/                        Correctness tests

## Setup

Python 3.10-3.12 is supported. Because this repository is stored under a deep
OneDrive path, use a short external environment path on Windows to avoid the
legacy 260-character path limit while installing PyTorch.

    python -m venv C:\Users\YOUR_NAME\.venvs\cinesense
    C:\Users\YOUR_NAME\.venvs\cinesense\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -e ".[dev]"

For NVIDIA hardware, install the matching PyTorch CUDA wheel first if necessary.

## Execution order

### 1. Create permanent splits

    cinesense-split --config configs/experiment.yaml

Outputs:

    data/splits/train_ids.csv
    data/splits/validation_ids.csv
    data/splits/test_ids.csv
    data/splits/split_manifest.csv
    data/splits/split_summary.json

Commit these small files and do not regenerate them during development.

### 2. Precompute frozen features

    cinesense-sbert --config configs/experiment.yaml --device cpu
    cinesense-clip --config configs/experiment.yaml

Generated float32 arrays:

    data/processed/sbert_text_embeddings.npy
    data/processed/clip_image_embeddings.npy
    data/processed/labels.npy

Poster JPEGs use the official CLIP processor. The legacy 2.25 GB float64 image tensor is not used.

### 3. Run the focused ablation

    cinesense-train --architecture text --loss bce
    cinesense-train --architecture image --loss bce
    cinesense-train --architecture concat --loss bce
    cinesense-train --architecture gated --loss bce
    cinesense-train --architecture gated --loss focal
    cinesense-train --architecture gated --loss asymmetric

Each run trains on train, selects epochs and thresholds on validation, saves its artifacts, and leaves test untouched.

### 4. One-time final evaluation

After selecting the final model from validation results:

    cinesense-evaluate --checkpoint artifacts/models/gated_asymmetric.pt --thresholds artifacts/models/gated_asymmetric_thresholds.json --confirm-test-evaluation

Reported metrics include micro/macro precision, recall and F1; weighted F1; mean average precision; Hamming loss; label-ranking average precision; precision@3; recall@3; per-class metrics; and gate summaries.

## Inference

    cinesense-predict --checkpoint artifacts/models/gated_asymmetric.pt --thresholds artifacts/models/gated_asymmetric_thresholds.json --poster poster.jpg --title "Interstellar" --overview "A team travels through a wormhole" --tagline "Mankind was born on Earth"

## Streamlit application

    $env:CINESENSE_CHECKPOINT="artifacts/models/gated_asymmetric.pt"
    $env:CINESENSE_THRESHOLDS="artifacts/models/gated_asymmetric_thresholds.json"
    streamlit run app/app.py

The UI displays ranked probabilities, thresholds, selected labels, and image/text contribution indicators.

## Tests

    pytest

Tests cover normalization, transitive duplicate grouping, leakage prevention, threshold optimization, and metric correctness.

## Verified results

The final model was selected from validation performance using a long-tail-aware
trade-off: gated Asymmetric Loss had the best validation macro-F1 and best
untuned micro-F1, while remaining close to gated BCE after class thresholds.
Its 20 validation-selected thresholds were then frozen and applied once to the
859-movie untouched test split.

Final test metrics:

- micro-F1: 0.5705
- macro-F1: 0.5108
- weighted-F1: 0.5857
- mean average precision: 0.5331
- label-ranking average precision: 0.7599
- precision@3: 0.4719
- recall@3: 0.7139
- Hamming loss: 0.1028
- mean gate contribution: 45.5% poster, 54.5% text

The historical BiLSTM + SBERT result of 0.6333 remains an optimized validation
result and is not directly comparable with this untouched test result.

## Status

Implemented:

- duplicate-safe permanent splitting;
- CLIP and SBERT feature extraction;
- text-only, image-only, concatenation, and gated models;
- BCE, focal, and Asymmetric Loss;
- validation-only class threshold optimization;
- comprehensive multi-label metrics;
- frequency-band and modality-disagreement helpers;
- guarded test evaluation;
- CLI inference and Streamlit UI.

Completed computational execution:

- CUDA 12.8 Torch environment on the RTX 3050;
- 5,731 SBERT text embeddings and 5,731 CLIP poster embeddings;
- all six focused ablation runs;
- validation-only model and threshold selection;
- one-time untouched test evaluation;
- offline command-line inference smoke test.

Remaining work is presentation-oriented error-analysis reporting, plots, and
updating the formal project report/resume with the verified test result.
