"""
download_assets.py  –  CineGenre-Lab Asset Downloader
=====================================================
Downloads GloVe 100-d embeddings and NLTK data required by
Notebook 01_EDA and Notebook 02_Experiments.

Run once before executing the notebooks:
    python download_assets.py
"""

import os
import sys
import subprocess
import requests
import zipfile

# ── Paths ────────────────────────────────────────────────────────────
ASSETS_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
GLOVE_URL   = "http://nlp.stanford.edu/data/glove.6B.zip"
GLOVE_ZIP   = os.path.join(ASSETS_DIR, "glove.6B.zip")
GLOVE_100D  = os.path.join(ASSETS_DIR, "glove.6B.100d.txt")


# ── Helpers ──────────────────────────────────────────────────────────
def download_file(url: str, dest_path: str) -> None:
    """Stream-download a large file with a progress counter."""
    if os.path.exists(dest_path):
        print(f"  [skip] Already exists: {dest_path}")
        return
    print(f"  [download] {url}")
    print(f"             → {dest_path}")
    try:
        resp = requests.get(url, stream=True, timeout=600)
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        with open(dest_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):  # 1 MB
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded / total * 100
                        print(f"\r  Progress: {pct:5.1f}%  ({downloaded>>20} MB / {total>>20} MB)", end="")
        print()
        print("  [done] Download complete.")
    except Exception as exc:
        print(f"\n  [error] Download failed: {exc}")
        if os.path.exists(dest_path):
            os.remove(dest_path)
        raise


def unzip_file(zip_path: str, extract_to: str) -> None:
    """Extract a zip file."""
    print(f"  [unzip] {zip_path}  →  {extract_to}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    print("  [done] Extraction complete.")


def install_nltk_data() -> None:
    """Download NLTK resources needed by both notebooks."""
    try:
        import nltk
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "nltk", "-q"])
        import nltk

    resources = ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4", "averaged_perceptron_tagger"]
    for res in resources:
        try:
            nltk.data.find(f"tokenizers/{res}" if "punkt" in res else f"corpora/{res}" if res != "averaged_perceptron_tagger" else f"taggers/{res}")
            print(f"  [skip] NLTK '{res}' already present.")
        except LookupError:
            print(f"  [download] NLTK '{res}'")
            nltk.download(res, quiet=True)


# ── Main ─────────────────────────────────────────────────────────────
def main() -> None:
    print("=" * 60)
    print("CineGenre-Lab  ·  Asset Downloader")
    print("=" * 60)

    # 1. Create assets dir
    os.makedirs(ASSETS_DIR, exist_ok=True)
    print(f"\nAssets directory: {ASSETS_DIR}")

    # 2. GloVe 100-d
    print("\n── GloVe 6B embeddings (~822 MB zip) ──")
    if os.path.exists(GLOVE_100D):
        print(f"  [skip] GloVe 100d already present: {GLOVE_100D}")
    else:
        try:
            download_file(GLOVE_URL, GLOVE_ZIP)
            unzip_file(GLOVE_ZIP, ASSETS_DIR)
            if os.path.exists(GLOVE_100D):
                print("  ✓ glove.6B.100d.txt ready!")
            else:
                print("  ⚠ Extraction succeeded but glove.6B.100d.txt not found – check assets/")
        except Exception as exc:
            print(f"\n  ⚠ Could not download GloVe automatically: {exc}")
            print("    You can manually download from:")
            print(f"      {GLOVE_URL}")
            print(f"    and extract into: {ASSETS_DIR}")
            print("    The notebooks will fall back to random embeddings if GloVe is unavailable.\n")

    # 3. NLTK data
    print("\n── NLTK data ──")
    install_nltk_data()

    # 4. Create output dirs expected by notebooks
    print("\n── Creating output directories ──")
    dirs = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "notebooks"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "metrics"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "plots"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints"),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"  [ok] {d}")

    print("\n" + "=" * 60)
    print("Asset preparation complete.")
    print("You can now run the notebooks:")
    print("  jupyter notebook notebooks/01_EDA.ipynb")
    print("  jupyter notebook notebooks/02_Experiments.ipynb")
    print("=" * 60)


if __name__ == "__main__":
    main()
