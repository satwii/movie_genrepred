from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cinesense.inference.predict import CineSensePredictor

st.set_page_config(page_title="CineSense", page_icon="🎬", layout="wide")
st.title("CineSense")
st.caption("Efficient multimodal and long-tail aware movie genre prediction")

checkpoint = os.getenv("CINESENSE_CHECKPOINT", "artifacts/models/gated_asymmetric.pt")
thresholds = os.getenv("CINESENSE_THRESHOLDS", "artifacts/models/gated_asymmetric_thresholds.json")


@st.cache_resource
def load_predictor():
    return CineSensePredictor("configs/experiment.yaml", checkpoint, thresholds)


poster_file = st.file_uploader("Movie poster", type=["jpg", "jpeg", "png"])
title = st.text_input("Movie title")
overview = st.text_area("Plot summary", height=160)
tagline = st.text_input("Tagline")

if st.button("Predict genres", type="primary", disabled=poster_file is None or not title.strip()):
    try:
        predictor = load_predictor()
        poster = Image.open(poster_file).convert("RGB")
        result = predictor.predict(poster, title, overview, tagline)
        left, right = st.columns([1, 2])
        left.image(poster, caption=title, use_container_width=True)
        frame = pd.DataFrame(result["predictions"])
        selected = frame[frame["selected"]].copy()
        right.subheader("Predicted genres")
        right.dataframe(selected[["genre", "probability", "threshold"]], hide_index=True, use_container_width=True)
        right.subheader("All genre scores")
        right.bar_chart(frame.set_index("genre")["probability"])
        if result["visual_contribution"] is not None:
            st.info(
                f"Modality contribution indicator — poster: {result['visual_contribution']:.2f}, "
                f"text: {result['text_contribution']:.2f}. This is not a complete explanation of model reasoning."
            )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

