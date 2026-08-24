import os, ast, pandas as pd
DATA_DIR = r'c:\Users\satwika\OneDrive\Desktop\sem5\DeepLearning\project\movie_genrepred\data_merged'
IMG_DIR = r'c:\Users\satwika\OneDrive\Desktop\sem5\DeepLearning\project\movie_genrepred\data_merged\images_merged'
CSV_PATH = os.path.join(DATA_DIR, 'movies_final_aligned.csv')
def parse_genres(val):
    if pd.isna(val): return []
    val = str(val).strip()
    if val.startswith('['):
        try: return ast.literal_eval(val)
        except: pass
    return [val] if val else []
df = pd.read_csv(CSV_PATH)
df['genre_list'] = df['genres_list'].apply(parse_genres)
all_g = [g for gl in df['genre_list'] for g in gl]
counts = pd.Series(all_g).value_counts()
missing_img = (len(df) - df['filename'].isin(os.listdir(IMG_DIR)).sum())
print(f"Total: {len(df)}")
print(f"MissingImg: {missing_img}")
print(f"DupPlots: {df['overview'].duplicated().sum()}")
print(f"EmptyPlots: {df['overview'].isna().sum()}")
print(f"RareGenres: {list(counts[counts < 50].index)}")
print(f"TopGenres: {counts.head(5).to_dict()}")
