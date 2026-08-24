import os, glob, ast, pandas as pd, numpy as np
from collections import Counter

DATA_DIR = r'c:\Users\satwika\OneDrive\Desktop\sem5\DeepLearning\project\movie_genrepred\data_merged'
IMG_DIR = r'c:\Users\satwika\OneDrive\Desktop\sem5\DeepLearning\project\movie_genrepred\data_merged\images_merged'
CSV_PATH = os.path.join(DATA_DIR, 'movies_final_aligned.csv')

def parse_genres(val):
    if pd.isna(val): return []
    val = str(val).strip()
    if val.startswith('['):
        try: return ast.literal_eval(val)
        except: pass
    if '|' in val: return [g.strip() for g in val.split('|') if g.strip()]
    return [val] if val else []

def analyze():
    print(f"Analyzing {CSV_PATH}...")
    df = pd.read_csv(CSV_PATH)
    
    # 1. Image Check
    existing_images = set(os.listdir(IMG_DIR)) if os.path.isdir(IMG_DIR) else set()
    df['image_exists'] = df['filename'].apply(lambda x: str(x) in existing_images if pd.notna(x) else False)
    missing_imgs = len(df) - df['image_exists'].sum()
    
    # 2. Genre Stats
    df['genre_list'] = df['genres_list'].apply(parse_genres)
    all_genres = [g for gl in df['genre_list'] for g in gl]
    genre_counts = Counter(all_genres)
    
    # 3. Text Stats
    df['plot_len'] = df['overview'].str.len().fillna(0)
    
    # 4. Duplicates
    dup_plots = df['overview'].duplicated().sum()
    dup_titles = df['title'].duplicated().sum()
    
    print("\n--- DATA QUALITY REPORT ---")
    print(f"Total Rows: {len(df)}")
    print(f"Missing Images: {missing_imgs} ({missing_imgs/len(df)*100:.2f}%)")
    print(f"Duplicate Overviews: {dup_plots}")
    print(f"Duplicate Titles: {dup_titles}")
    
    print("\n--- GENRE IMBALANCE ---")
    sorted_genres = sorted(genre_counts.items(), key=lambda x: x[1], reverse=True)
    print(f"Total Unique Genres: {len(genre_counts)}")
    for g, c in sorted_genres:
        print(f"  {g:20}: {c}")
        
    rare_genres = [g for g, c in genre_counts.items() if c < 50]
    if rare_genres:
        print(f"\nRARE GENRES (count < 50): {rare_genres}")
        
    print("\n--- TEXT LENGTH ---")
    print(f"Avg Plot Length: {df['plot_len'].mean():.1f} chars")
    print(f"Empty Plots: {(df['plot_len'] == 0).sum()}")
    print(f"Short Plots (< 50 chars): {(df['plot_len'] < 50).sum()}")

if __name__ == "__main__":
    analyze()
