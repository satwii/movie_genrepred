# CineSense — Verified Resume Wording

## One-line project description

Built CineSense, a reproducible multimodal movie-genre classifier that combines DistilBERT plot embeddings and EfficientNet-B0 poster features through learned gated fusion for long-tail multilabel prediction.

## Resume bullets

- Designed an end-to-end PyTorch training and evaluation pipeline with permanent train/validation/test partitions, duplicate-leakage checks, frozen pretrained encoders, gated fusion, class-wise threshold tuning, and checkpointed inference.
- Improved validation micro-F1 from 0.4467 for the text-only baseline and 0.4671 for the image-only baseline to 0.5806 with the selected multimodal asymmetric-loss model after class-wise threshold calibration.
- Achieved 0.5705 micro-F1, 0.5108 macro-F1, 0.5331 mean average precision, and 0.7599 label-ranking average precision on a held-out test set of 859 movies evaluated once after model selection.
- Implemented structured error analysis across 19 genres, label-frequency bands, missing-text conditions, modality disagreement, and learned gate distributions; identified rare genres and absent plot summaries as the primary failure modes.
- Delivered a Streamlit prediction interface, reusable CLI inference, saved thresholds and prediction artifacts, reproducibility documentation, and automated semantic UI verification.

## Interview-ready result statement

The key result is not the historical 0.6333 validation score from the earlier experimental setup. The defensible final claim is 0.5705 micro-F1 and 0.5108 macro-F1 on the locked 859-example test set, with multimodal fusion outperforming both unimodal baselines on the permanent validation split.
