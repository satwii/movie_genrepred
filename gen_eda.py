"""
gen_eda.py  -  Generates notebooks/01_EDA.ipynb
Run:  python gen_eda.py
"""
import json, os

def code_cell(lines):
    """lines is a list of strings (each line of code)."""
    src = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}

def md_cell(lines):
    src = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    return {"cell_type": "markdown", "metadata": {}, "source": src}

cells = []

# ═══════════════════════════════════════════════════════════════════
# TITLE
# ═══════════════════════════════════════════════════════════════════
cells.append(md_cell([
    "# CineGenre-Lab  -  Notebook 1: Exploratory Data Analysis",
    "---",
    "This notebook performs comprehensive EDA on the movie genre classification dataset.",
    "All outputs are saved automatically. No trained model is required."
]))

# ═══════════════════════════════════════════════════════════════════
# SETUP CELL
# ═══════════════════════════════════════════════════════════════════
cells.append(code_cell([
    "# =====================================================================",
    "# SETUP  -  Imports, Paths, Seed",
    "# =====================================================================",
    "import os, sys, glob, random, warnings, ast, re",
    "from collections import Counter",
    "from itertools import combinations",
    "",
    "import numpy as np",
    "import pandas as pd",
    "import matplotlib",
    "import matplotlib.pyplot as plt",
    "import seaborn as sns",
    "from PIL import Image",
    "",
    "from sklearn.feature_extraction.text import TfidfVectorizer",
    "from sklearn.cluster import KMeans",
    "from scipy.stats import kruskal",
    "",
    "# Optional / may need install",
    "try:",
    "    from wordcloud import WordCloud, STOPWORDS",
    "except ImportError:",
    "    os.system(f'{sys.executable} -m pip install wordcloud -q')",
    "    from wordcloud import WordCloud, STOPWORDS",
    "",
    "try:",
    "    from skmultilearn.model_selection import IterativeStratification",
    "except ImportError:",
    "    os.system(f'{sys.executable} -m pip install scikit-multilearn -q')",
    "    from skmultilearn.model_selection import IterativeStratification",
    "",
    "import nltk",
    "for _r in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']:",
    "    nltk.download(_r, quiet=True)",
    "from nltk.corpus import stopwords",
    "from nltk.tokenize import sent_tokenize, word_tokenize",
    "",
    "warnings.filterwarnings('ignore')",
    "sns.set_theme(style='darkgrid', font_scale=1.1)",
    "matplotlib.rcParams['figure.dpi'] = 120",
    "matplotlib.rcParams['savefig.dpi'] = 150",
    "matplotlib.rcParams['figure.figsize'] = (12, 6)",
    "plt.rcParams['axes.unicode_minus'] = False",
    "",
    "# Seeding",
    "SEED = 42",
    "random.seed(SEED)",
    "np.random.seed(SEED)",
    "",
    "# Paths  (notebook lives in ./notebooks/, data in ../data_merged/)",
    "ROOT        = os.path.abspath(os.path.join(os.getcwd(), '..'))",
    "DATA_DIR    = os.path.join(ROOT, 'data_merged')",
    "IMG_DIR     = os.path.join(ROOT, 'data_merged', 'images_merged')",
    "RESULTS_DIR = os.path.join(ROOT, 'results')",
    "METRICS_DIR = os.path.join(ROOT, 'results', 'metrics')",
    "PLOTS_DIR   = os.path.join(ROOT, 'results', 'plots')",
    "",
    "for d in [RESULTS_DIR, METRICS_DIR, PLOTS_DIR]:",
    "    os.makedirs(d, exist_ok=True)",
    "",
    "print('ROOT :', ROOT)",
    "print('DATA :', DATA_DIR)",
    "print('IMGS :', IMG_DIR)",
    "print('Setup complete')",
]))

# ═══════════════════════════════════════════════════════════════════
# SECTION 1
# ═══════════════════════════════════════════════════════════════════
cells.append(md_cell(["## Section 1  -  Data Loading & Sanity Checks"]))

cells.append(code_cell([
    "# == 1.1  Load CSV ==",
    "CSV_PATH = os.path.join(DATA_DIR, 'movies_final_aligned.csv')",
    "assert os.path.exists(CSV_PATH), f'CSV not found: {CSV_PATH}'",
    "print(f'Loading: {CSV_PATH}')",
    "",
    "df = pd.read_csv(CSV_PATH, encoding='utf-8')",
    "",
    "# Normalise column names (title->movie_name, overview->plot_summary, etc.)",
    "rename_map = {}",
    "if 'title' in df.columns and 'movie_name' not in df.columns:",
    "    rename_map['title'] = 'movie_name'",
    "if 'overview' in df.columns and 'plot_summary' not in df.columns:",
    "    rename_map['overview'] = 'plot_summary'",
    "if 'filename' in df.columns and 'image_filename' not in df.columns:",
    "    rename_map['filename'] = 'image_filename'",
    "if 'genres_list' in df.columns and 'genres' not in df.columns:",
    "    rename_map['genres_list'] = 'genres'",
    "df.rename(columns=rename_map, inplace=True)",
    "",
    "print(f'Shape: {df.shape}')",
    "print(f'Dtypes:\\n{df.dtypes}')",
    "print(f'Memory usage:\\n{df.memory_usage(deep=True)}')",
    "print('First 5 rows:')",
    "df.head()",
]))

cells.append(code_cell([
    "# == 1.2  Missing values heatmap ==",
    "missing = df.isnull().sum()",
    "print('Missing values per column:')",
    "print(missing)",
    "",
    "fig, ax = plt.subplots(figsize=(10, 4))",
    "sns.heatmap(df.isnull().T, cbar_kws={'label': 'Missing'}, yticklabels=df.columns,",
    "            cmap='magma', ax=ax)",
    "ax.set_title('Missing Values Heatmap', fontsize=14, fontweight='bold')",
    "plt.tight_layout()",
    "plt.savefig(os.path.join(PLOTS_DIR, 'eda_missing_values.png'), bbox_inches='tight')",
    "plt.show()",
]))

cells.append(code_cell([
    "# == 1.3  Duplicate check ==",
    "dup_count = df.duplicated(subset='movie_name', keep=False).sum()",
    "print(f'Duplicate movie_name rows: {dup_count}')",
    "",
    "# == 1.4  Parse genres column ==",
    "def parse_genres(val):",
    "    '''Parse genres from various formats into a Python list.'''",
    "    if pd.isna(val):",
    "        return []",
    "    val = str(val).strip()",
    "    # Handle Python list format",
    "    if val.startswith('['):",
    "        try:",
    "            return ast.literal_eval(val)",
    "        except Exception:",
    "            pass",
    "    # Handle pipe-separated",
    "    if '|' in val:",
    "        return [g.strip() for g in val.split('|') if g.strip()]",
    "    return [val] if val else []",
    "",
    "df['genre_list'] = df['genres'].apply(parse_genres)",
    "df['num_genres'] = df['genre_list'].apply(len)",
    "",
    "# Build sorted genre universe",
    "all_genres_flat = [g for gl in df['genre_list'] for g in gl]",
    "genre_universe  = sorted(set(all_genres_flat))",
    "NUM_GENRES      = len(genre_universe)",
    "print(f'Unique genres ({NUM_GENRES}): {genre_universe}')",
    "print('Genre list sample:')",
    "df[['movie_name', 'genre_list', 'num_genres']].head(10)",
]))

cells.append(code_cell([
    "# == 1.5  Image existence check ==",
    "existing_images = set(os.listdir(IMG_DIR)) if os.path.isdir(IMG_DIR) else set()",
    "",
    "df['image_exists'] = df['image_filename'].apply(",
    "    lambda x: str(x) in existing_images if pd.notna(x) else False)",
    "found     = df['image_exists'].sum()",
    "not_found = len(df) - found",
    "print(f'Images found   : {found}')",
    "print(f'Images missing : {not_found}')",
    "if not_found > 0:",
    "    missing_names = df.loc[~df['image_exists'], 'image_filename'].head(10).tolist()",
    "    print(f'First 10 missing: {missing_names}')",
]))

# ═══════════════════════════════════════════════════════════════════
# SECTION 2
# ═══════════════════════════════════════════════════════════════════
cells.append(md_cell(["## Section 2  -  Genre Distribution"]))

cells.append(code_cell([
    "# == 2.1  Genre frequency bar chart ==",
    "genre_counts = Counter(all_genres_flat)",
    "genre_freq   = pd.Series(genre_counts).sort_values(ascending=True)",
    "",
    "most_common = genre_freq.idxmax()",
    "rarest      = genre_freq.idxmin()",
    "imbalance   = genre_freq.max() / genre_freq.min()",
    "",
    "print(f'Most common genre : {most_common} ({genre_freq.max()})')",
    "print(f'Rarest genre      : {rarest} ({genre_freq.min()})')",
    "print(f'Imbalance ratio   : {imbalance:.1f}x')",
    "",
    "fig, ax = plt.subplots(figsize=(10, 8))",
    "colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(genre_freq)))",
    "genre_freq.plot.barh(ax=ax, color=colors)",
    "ax.set_xlabel('Frequency')",
    "ax.set_title('Genre Frequency Distribution', fontsize=14, fontweight='bold')",
    "for i, (v, name) in enumerate(zip(genre_freq.values, genre_freq.index)):",
    "    ax.text(v + 10, i, str(v), va='center', fontsize=9)",
    "plt.tight_layout()",
    "plt.savefig(os.path.join(PLOTS_DIR, 'eda_genre_freq.png'), bbox_inches='tight')",
    "plt.show()",
]))

cells.append(code_cell([
    "# == 2.2  Label cardinality & density ==",
    "label_cardinality = df['num_genres'].mean()",
    "label_density     = label_cardinality / NUM_GENRES",
    "",
    "print(f'Label cardinality (avg genres/movie): {label_cardinality:.2f}')",
    "print(f'Label density                       : {label_density:.4f}')",
    "",
    "# == 2.3  Number of genres per movie histogram ==",
    "fig, ax = plt.subplots(figsize=(8, 5))",
    "bins = range(0, df['num_genres'].max() + 2)",
    "df['num_genres'].hist(bins=bins, ax=ax, color='#6C63FF', edgecolor='white', alpha=0.85)",
    "ax.set_xlabel('Number of Genres')",
    "ax.set_ylabel('Number of Movies')",
    "ax.set_title('Distribution of Genres per Movie', fontsize=14, fontweight='bold')",
    "ax.set_xticks(range(1, df['num_genres'].max() + 1))",
    "plt.tight_layout()",
    "plt.savefig(os.path.join(PLOTS_DIR, 'eda_genres_per_movie.png'), bbox_inches='tight')",
    "plt.show()",
]))

# ═══════════════════════════════════════════════════════════════════
# SECTION 3
# ═══════════════════════════════════════════════════════════════════
cells.append(md_cell(["## Section 3  -  Genre Co-occurrence"]))

cells.append(code_cell([
    "# == 3.1  Co-occurrence matrix ==",
    "cooccur = np.zeros((NUM_GENRES, NUM_GENRES), dtype=int)",
    "g2i = {g: i for i, g in enumerate(genre_universe)}",
    "",
    "for gl in df['genre_list']:",
    "    for a, b in combinations(gl, 2):",
    "        i, j = g2i[a], g2i[b]",
    "        cooccur[i, j] += 1",
    "        cooccur[j, i] += 1",
    "    for g in gl:",
    "        cooccur[g2i[g], g2i[g]] += 1   # diagonal = individual count",
    "",
    "fig, ax = plt.subplots(figsize=(14, 12))",
    "sns.heatmap(cooccur, xticklabels=genre_universe, yticklabels=genre_universe,",
    "            annot=True, fmt='d', cmap='YlOrRd', linewidths=0.3, ax=ax,",
    "            annot_kws={'size': 7})",
    "ax.set_title('Genre Co-occurrence Matrix', fontsize=15, fontweight='bold')",
    "plt.xticks(rotation=45, ha='right')",
    "plt.yticks(rotation=0)",
    "plt.tight_layout()",
    "plt.savefig(os.path.join(PLOTS_DIR, 'eda_cooccurrence.png'), bbox_inches='tight')",
    "plt.show()",
]))

cells.append(code_cell([
    "# == 3.2  Top co-occurring pairs & combos ==",
    "pair_counts = Counter()",
    "combo_counts = Counter()",
    "for gl in df['genre_list']:",
    "    gl_sorted = tuple(sorted(gl))",
    "    combo_counts[gl_sorted] += 1",
    "    for a, b in combinations(sorted(gl), 2):",
    "        pair_counts[(a, b)] += 1",
    "",
    "print('Top 10 co-occurring genre PAIRS:')",
    "for (a, b), c in pair_counts.most_common(10):",
    "    print(f'  {a:20s} + {b:20s} : {c}')",
    "",
    "print('\\nTop 5 most frequent genre COMBINATIONS:')",
    "for combo, c in combo_counts.most_common(5):",
    "    print(f'  {combo} : {c}')",
]))

# ═══════════════════════════════════════════════════════════════════
# SECTION 4
# ═══════════════════════════════════════════════════════════════════
cells.append(md_cell(["## Section 4  -  Plot Summary Text Analysis"]))

cells.append(code_cell([
    "# == 4.1  Basic text statistics ==",
    "df['plot_clean'] = df['plot_summary'].fillna('')",
    "df['word_count'] = df['plot_clean'].apply(lambda x: len(x.split()))",
    "df['char_count'] = df['plot_clean'].apply(len)",
    "df['sent_count'] = df['plot_clean'].apply(",
    "    lambda x: len(sent_tokenize(x)) if x.strip() else 0)",
    "",
    "stats_cols = ['word_count', 'char_count', 'sent_count']",
    "text_stats = df[stats_cols].describe().T[['mean', '50%', 'std', 'min', 'max']]",
    "text_stats.columns = ['Mean', 'Median', 'Std', 'Min', 'Max']",
    "print('Text statistics:')",
    "print(text_stats.to_string())",
    "",
    "# == 4.2  Word count histogram + KDE ==",
    "fig, ax = plt.subplots(figsize=(10, 5))",
    "df['word_count'].hist(bins=60, ax=ax, color='#4ECDC4', edgecolor='white',",
    "                      alpha=0.7, density=True)",
    "df['word_count'].plot.kde(ax=ax, color='#E63946', linewidth=2)",
    "ax.set_xlabel('Word Count')",
    "ax.set_ylabel('Density')",
    "ax.set_title('Distribution of Plot Summary Word Counts', fontsize=14, fontweight='bold')",
    "plt.tight_layout()",
    "plt.savefig(os.path.join(PLOTS_DIR, 'eda_wordcount_dist.png'), bbox_inches='tight')",
    "plt.show()",
]))

cells.append(code_cell([
    "# == 4.3  Longest & shortest summaries ==",
    "print('5 Longest summaries:')",
    "for _, row in df.nlargest(5, 'word_count')[['movie_name', 'word_count', 'plot_clean']].iterrows():",
    "    print(f'  [{row[\"word_count\"]} words] {row[\"movie_name\"]}: {row[\"plot_clean\"][:120]}...')",
    "",
    "print('\\n5 Shortest summaries:')",
    "for _, row in df.nsmallest(5, 'word_count')[['movie_name', 'word_count', 'plot_clean']].iterrows():",
    "    txt = row['plot_clean'][:120] if row['plot_clean'] else '<empty>'",
    "    print(f'  [{row[\"word_count\"]} words] {row[\"movie_name\"]}: {txt}')",
]))

cells.append(code_cell([
    "# == 4.4  Word clouds ==",
    "stop_words = set(STOPWORDS) | set(stopwords.words('english'))",
    "",
    "# Full corpus word cloud",
    "all_text = ' '.join(df['plot_clean'].tolist())",
    "wc = WordCloud(width=1200, height=600, max_words=300,",
    "               stopwords=stop_words, background_color='#1a1a2e',",
    "               colormap='plasma', contour_width=1).generate(all_text)",
    "fig, ax = plt.subplots(figsize=(14, 7))",
    "ax.imshow(wc, interpolation='bilinear')",
    "ax.axis('off')",
    "ax.set_title('Full Corpus Word Cloud', fontsize=16, fontweight='bold')",
    "plt.tight_layout()",
    "plt.savefig(os.path.join(PLOTS_DIR, 'eda_wordcloud_full.png'), bbox_inches='tight')",
    "plt.show()",
]))

cells.append(code_cell([
    "# == 4.5  Per-genre word clouds (top 6) ==",
    "top6 = [g for g, _ in genre_counts.most_common(6)]",
    "",
    "fig, axes = plt.subplots(2, 3, figsize=(18, 10))",
    "for ax, genre in zip(axes.flat, top6):",
    "    genre_text = ' '.join(",
    "        df[df['genre_list'].apply(lambda gl: genre in gl)]['plot_clean'])",
    "    wc = WordCloud(width=600, height=400, max_words=150,",
    "                   stopwords=stop_words, background_color='#0f0f23',",
    "                   colormap='coolwarm').generate(",
    "                       genre_text if genre_text.strip() else 'empty')",
    "    ax.imshow(wc, interpolation='bilinear')",
    "    ax.set_title(genre, fontsize=13, fontweight='bold')",
    "    ax.axis('off')",
    "plt.suptitle('Per-Genre Word Clouds (Top 6)', fontsize=16, fontweight='bold', y=1.02)",
    "plt.tight_layout()",
    "plt.savefig(os.path.join(PLOTS_DIR, 'eda_wordcloud_genres.png'), bbox_inches='tight')",
    "plt.show()",
]))

cells.append(code_cell([
    "# == 4.6  Top 30 TF-IDF terms ==",
    "tfidf = TfidfVectorizer(max_features=5000, stop_words='english', sublinear_tf=True)",
    "tfidf_matrix = tfidf.fit_transform(df['plot_clean'])",
    "",
    "mean_tfidf = np.array(tfidf_matrix.mean(axis=0)).flatten()",
    "top30_idx  = mean_tfidf.argsort()[-30:]",
    "top30_terms = np.array(tfidf.get_feature_names_out())[top30_idx]",
    "top30_vals  = mean_tfidf[top30_idx]",
    "",
    "fig, ax = plt.subplots(figsize=(10, 8))",
    "colors = plt.cm.magma(np.linspace(0.3, 0.85, 30))",
    "ax.barh(range(30), top30_vals, color=colors)",
    "ax.set_yticks(range(30))",
    "ax.set_yticklabels(top30_terms)",
    "ax.set_xlabel('Mean TF-IDF Score')",
    "ax.set_title('Top 30 TF-IDF Terms Across Corpus', fontsize=14, fontweight='bold')",
    "plt.tight_layout()",
    "plt.savefig(os.path.join(PLOTS_DIR, 'eda_tfidf_top30.png'), bbox_inches='tight')",
    "plt.show()",
    "",
    "# Vocabulary richness",
    "all_tokens = all_text.lower().split()",
    "vocab_richness = len(set(all_tokens)) / len(all_tokens) if all_tokens else 0",
    "print(f'\\nVocabulary richness (unique/total tokens): {vocab_richness:.4f}')",
    "print(f'  Unique tokens: {len(set(all_tokens)):,}')",
    "print(f'  Total tokens : {len(all_tokens):,}')",
]))

# ═══════════════════════════════════════════════════════════════════
# SECTION 5
# ═══════════════════════════════════════════════════════════════════
cells.append(md_cell(["## Section 5  -  Image Analysis"]))

cells.append(code_cell([
    "# == 5.1  Image dimension statistics (sample 100) ==",
    "random.seed(SEED)",
    "valid_imgs = df.loc[df['image_exists'], 'image_filename'].tolist()",
    "sample_imgs = random.sample(valid_imgs, min(100, len(valid_imgs)))",
    "",
    "widths, heights, mean_rgbs = [], [], []",
    "for fn in sample_imgs:",
    "    try:",
    "        img = Image.open(os.path.join(IMG_DIR, fn)).convert('RGB')",
    "        w, h = img.size",
    "        widths.append(w)",
    "        heights.append(h)",
    "        arr = np.array(img).mean(axis=(0, 1))",
    "        mean_rgbs.append(arr)",
    "    except Exception:",
    "        continue",
    "",
    "widths, heights = np.array(widths), np.array(heights)",
    "print(f'Width  - mean: {widths.mean():.0f}, std: {widths.std():.0f}')",
    "print(f'Height - mean: {heights.mean():.0f}, std: {heights.std():.0f}')",
    "",
    "aspect_ratios = np.round(widths / heights, 2)",
    "ar_counts = Counter(aspect_ratios)",
    "print(f'Most common aspect ratio: {ar_counts.most_common(1)[0]}')",
    "",
    "# == 5.2  Width & height histograms ==",
    "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))",
    "ax1.hist(widths, bins=30, color='#FF6B6B', edgecolor='white', alpha=0.8)",
    "ax1.set_title('Image Width Distribution', fontweight='bold')",
    "ax1.set_xlabel('Width (px)')",
    "ax2.hist(heights, bins=30, color='#4ECDC4', edgecolor='white', alpha=0.8)",
    "ax2.set_title('Image Height Distribution', fontweight='bold')",
    "ax2.set_xlabel('Height (px)')",
    "plt.tight_layout()",
    "plt.savefig(os.path.join(PLOTS_DIR, 'eda_img_dimensions.png'), bbox_inches='tight')",
    "plt.show()",
]))

cells.append(code_cell([
    "# == 5.3  Grid of 20 random posters (5x4) ==",
    "random.seed(SEED + 1)",
    "poster_sample = df[df['image_exists']].sample(",
    "    n=min(20, len(df[df['image_exists']])), random_state=SEED)",
    "",
    "fig, axes = plt.subplots(4, 5, figsize=(18, 20))",
    "for ax, (_, row) in zip(axes.flat, poster_sample.iterrows()):",
    "    try:",
    "        img = Image.open(os.path.join(IMG_DIR, row['image_filename'])).convert('RGB')",
    "        ax.imshow(img)",
    "        genres_str = ', '.join(row['genre_list'][:3])",
    "        title = f\"{row['movie_name'][:25]}\\n{genres_str}\"",
    "        ax.set_title(title, fontsize=8, fontweight='bold')",
    "    except Exception:",
    "        ax.text(0.5, 0.5, 'N/A', ha='center', va='center')",
    "    ax.axis('off')",
    "plt.suptitle('20 Random Movie Posters', fontsize=16, fontweight='bold', y=1.01)",
    "plt.tight_layout()",
    "plt.savefig(os.path.join(PLOTS_DIR, 'eda_poster_grid.png'), bbox_inches='tight')",
    "plt.show()",
]))

cells.append(code_cell([
    "# == 5.4  One poster per genre (top 20, 4x5 grid) ==",
    "fig, axes = plt.subplots(4, 5, figsize=(18, 20))",
    "for ax, genre in zip(axes.flat, genre_universe[:20]):",
    "    genre_rows = df[",
    "        (df['genre_list'].apply(lambda gl: genre in gl)) & df['image_exists']]",
    "    if len(genre_rows) > 0:",
    "        row = genre_rows.sample(1, random_state=SEED).iloc[0]",
    "        try:",
    "            img = Image.open(os.path.join(IMG_DIR, row['image_filename'])).convert('RGB')",
    "            ax.imshow(img)",
    "        except Exception:",
    "            ax.text(0.5, 0.5, 'Error', ha='center', va='center', fontsize=10)",
    "    else:",
    "        ax.text(0.5, 0.5, 'No image', ha='center', va='center', fontsize=10)",
    "    ax.set_title(genre, fontsize=11, fontweight='bold')",
    "    ax.axis('off')",
    "# Hide leftover axes",
    "for ax in axes.flat[len(genre_universe[:20]):]:",
    "    ax.axis('off')",
    "plt.suptitle('Representative Poster per Genre', fontsize=16, fontweight='bold', y=1.01)",
    "plt.tight_layout()",
    "plt.savefig(os.path.join(PLOTS_DIR, 'eda_poster_per_genre.png'), bbox_inches='tight')",
    "plt.show()",
]))

cells.append(code_cell([
    "# == 5.5  Grayscale vs Color detection ==",
    "gray_count = 0",
    "color_count = 0",
    "for fn in sample_imgs:",
    "    try:",
    "        img = Image.open(os.path.join(IMG_DIR, fn))",
    "        if img.mode == 'L':",
    "            gray_count += 1",
    "        elif img.mode in ('RGB', 'RGBA'):",
    "            arr = np.array(img.convert('RGB'))",
    "            # If R~=G~=B for all pixels, it is effectively grayscale",
    "            if (np.allclose(arr[:,:,0], arr[:,:,1], atol=5) and",
    "                np.allclose(arr[:,:,1], arr[:,:,2], atol=5)):",
    "                gray_count += 1",
    "            else:",
    "                color_count += 1",
    "        else:",
    "            color_count += 1",
    "    except Exception:",
    "        continue",
    "",
    "print(f'Grayscale images (in sample of {len(sample_imgs)}): {gray_count}')",
    "print(f'Color images     (in sample of {len(sample_imgs)}): {color_count}')",
]))

cells.append(code_cell([
    "# == 5.6  Dominant color swatches by genre (top 6) ==",
    "random.seed(SEED + 2)",
    "top6_genres = [g for g, _ in genre_counts.most_common(6)]",
    "",
    "fig, axes = plt.subplots(2, 3, figsize=(16, 8))",
    "for ax, genre in zip(axes.flat, top6_genres):",
    "    genre_df = df[",
    "        (df['genre_list'].apply(lambda gl: genre in gl)) & df['image_exists']]",
    "    sample_n = min(50, len(genre_df))",
    "    if sample_n == 0:",
    "        ax.set_title(genre)",
    "        ax.axis('off')",
    "        continue",
    "",
    "    sample_rows = genre_df.sample(n=sample_n, random_state=SEED)",
    "    all_dominants = []",
    "    for _, row in sample_rows.iterrows():",
    "        try:",
    "            img = Image.open(",
    "                os.path.join(IMG_DIR, row['image_filename'])).convert('RGB')",
    "            img = img.resize((50, 50))",
    "            pixels = np.array(img).reshape(-1, 3).astype(float)",
    "            km = KMeans(n_clusters=5, n_init=3, random_state=SEED, max_iter=100)",
    "            km.fit(pixels)",
    "            all_dominants.append(km.cluster_centers_)",
    "        except Exception:",
    "            continue",
    "",
    "    if all_dominants:",
    "        avg_colors = np.mean(all_dominants, axis=0) / 255.0",
    "        avg_colors = np.clip(avg_colors, 0, 1)",
    "        # Show as color swatches",
    "        swatch = np.ones((50, 250, 3))",
    "        for i, c in enumerate(avg_colors):",
    "            swatch[:, i*50:(i+1)*50, :] = c",
    "        ax.imshow(swatch)",
    "    ax.set_title(genre, fontsize=12, fontweight='bold')",
    "    ax.axis('off')",
    "",
    "plt.suptitle('Average Dominant Color Palettes by Genre (Top 6)',",
    "             fontsize=14, fontweight='bold', y=1.02)",
    "plt.tight_layout()",
    "plt.savefig(os.path.join(PLOTS_DIR, 'eda_dominant_colors.png'), bbox_inches='tight')",
    "plt.show()",
]))

# ═══════════════════════════════════════════════════════════════════
# SECTION 6
# ═══════════════════════════════════════════════════════════════════
cells.append(md_cell(["## Section 6  -  Stratified Split Preview"]))

cells.append(code_cell([
    "# == 6.1  80/20 split with IterativeStratification ==",
    "from skmultilearn.model_selection import IterativeStratification",
    "",
    "# Build label matrix",
    "g2i_map = {g: i for i, g in enumerate(genre_universe)}",
    "Y_all = np.zeros((len(df), NUM_GENRES), dtype=int)",
    "for idx, gl in enumerate(df['genre_list']):",
    "    for g in gl:",
    "        if g in g2i_map:",
    "            Y_all[idx, g2i_map[g]] = 1",
    "",
    "stratifier = IterativeStratification(n_splits=5, order=2, random_state=SEED)",
    "train_idx, test_idx = next(stratifier.split(",
    "    np.arange(len(df)).reshape(-1, 1), Y_all))",
    "",
    "train_labels = Y_all[train_idx]",
    "test_labels  = Y_all[test_idx]",
    "",
    "print(f'Train size: {len(train_idx)} ({len(train_idx)/len(df)*100:.1f}%)')",
    "print(f'Test  size: {len(test_idx)} ({len(test_idx)/len(df)*100:.1f}%)')",
    "",
    "# == 6.2  Side-by-side genre distribution comparison ==",
    "train_freq = train_labels.sum(axis=0)",
    "test_freq  = test_labels.sum(axis=0)",
    "",
    "comp_df = pd.DataFrame({",
    "    'Genre': genre_universe,",
    "    'Train': train_freq,",
    "    'Test': test_freq,",
    "    'Train %': train_freq / train_freq.sum() * 100,",
    "    'Test %':  test_freq / test_freq.sum() * 100",
    "})",
    "print('\\nGenre frequency comparison:')",
    "print(comp_df.to_string(index=False))",
    "",
    "fig, ax = plt.subplots(figsize=(12, 7))",
    "x = np.arange(NUM_GENRES)",
    "w = 0.35",
    "ax.bar(x - w/2, train_freq, w, label='Train', color='#6C63FF', alpha=0.8)",
    "ax.bar(x + w/2, test_freq, w, label='Test', color='#FF6B6B', alpha=0.8)",
    "ax.set_xticks(x)",
    "ax.set_xticklabels(genre_universe, rotation=45, ha='right')",
    "ax.set_ylabel('Count')",
    "ax.set_title('Genre Distribution: Train vs Test (Stratified)',",
    "             fontsize=14, fontweight='bold')",
    "ax.legend()",
    "plt.tight_layout()",
    "plt.savefig(os.path.join(PLOTS_DIR, 'eda_split_comparison.png'),",
    "            bbox_inches='tight')",
    "plt.show()",
]))

# ═══════════════════════════════════════════════════════════════════
# SECTION 7
# ═══════════════════════════════════════════════════════════════════
cells.append(md_cell(["## Section 7  -  Text Length vs. Genre"]))

cells.append(code_cell([
    "# == 7.1  Mean word count per genre ==",
    "genre_wordcount = {}",
    "for genre in genre_universe:",
    "    mask = df['genre_list'].apply(lambda gl: genre in gl)",
    "    genre_wordcount[genre] = df.loc[mask, 'word_count'].mean()",
    "",
    "gwc = pd.Series(genre_wordcount).sort_values()",
    "",
    "fig, ax = plt.subplots(figsize=(10, 7))",
    "colors = plt.cm.cool(np.linspace(0.2, 0.9, len(gwc)))",
    "gwc.plot.barh(ax=ax, color=colors)",
    "ax.set_xlabel('Mean Word Count')",
    "ax.set_title('Mean Plot Summary Length by Genre', fontsize=14, fontweight='bold')",
    "plt.tight_layout()",
    "plt.savefig(os.path.join(PLOTS_DIR, 'eda_wordcount_by_genre.png'),",
    "            bbox_inches='tight')",
    "plt.show()",
    "",
    "# == 7.2  Kruskal-Wallis H-test ==",
    "groups = []",
    "for genre in genre_universe:",
    "    mask = df['genre_list'].apply(lambda gl: genre in gl)",
    "    groups.append(df.loc[mask, 'word_count'].values)",
    "",
    "H, p = kruskal(*groups)",
    "print(f'\\nKruskal-Wallis H-test:')",
    "print(f'  H statistic : {H:.4f}')",
    "print(f'  p-value     : {p:.2e}')",
    "if p < 0.05:",
    "    print('  -> Significant (p < 0.05): Plot summary lengths differ significantly across genres.')",
    "else:",
    "    print('  -> Not significant (p >= 0.05): No strong evidence of length differences across genres.')",
]))

# ═══════════════════════════════════════════════════════════════════
# SECTION 8
# ═══════════════════════════════════════════════════════════════════
cells.append(md_cell(["## Section 8  -  EDA Summary"]))

cells.append(code_cell([
    "# == 8.1  Summary table ==",
    "summary_data = {",
    "    'Metric': [",
    "        'Total movies', 'Total unique genres', 'Total images found',",
    "        'Images missing', 'Duplicate movie names', 'Label cardinality',",
    "        'Label density', 'Most common genre', 'Rarest genre',",
    "        'Imbalance ratio', 'Mean word count', 'Median word count',",
    "        'Vocabulary richness', 'Kruskal-Wallis H', 'Kruskal-Wallis p-value',",
    "        'Grayscale images (sample)', 'Color images (sample)',",
    "        'Mean image width', 'Mean image height'",
    "    ],",
    "    'Value': [",
    "        len(df), NUM_GENRES, found, not_found, dup_count,",
    "        f'{label_cardinality:.2f}', f'{label_density:.4f}',",
    "        f'{most_common} ({genre_freq.max()})',",
    "        f'{rarest} ({genre_freq.min()})',",
    "        f'{imbalance:.1f}x',",
    "        f'{df[\"word_count\"].mean():.1f}',",
    "        f'{df[\"word_count\"].median():.1f}',",
    "        f'{vocab_richness:.4f}',",
    "        f'{H:.4f}', f'{p:.2e}',",
    "        gray_count, color_count,",
    "        f'{widths.mean():.0f}', f'{heights.mean():.0f}'",
    "    ]",
    "}",
    "",
    "summary_df = pd.DataFrame(summary_data)",
    "print(summary_df.to_string(index=False))",
    "",
    "summary_df.to_csv(os.path.join(RESULTS_DIR, 'eda_summary.csv'), index=False)",
    "print(f'\\nSummary saved to {os.path.join(RESULTS_DIR, \"eda_summary.csv\")}')",
    "print('\\n' + '='*60)",
    "print('EDA COMPLETE. All outputs saved.')",
    "print('='*60)",
]))

# ═══════════════════════════════════════════════════════════════════
# WRITE NOTEBOOK
# ═══════════════════════════════════════════════════════════════════
notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0"
        }
    },
    "cells": cells
}

out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'notebooks')
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, '01_EDA.ipynb')

with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"Generated: {out_path}")
print(f"Total cells: {len(cells)}")
