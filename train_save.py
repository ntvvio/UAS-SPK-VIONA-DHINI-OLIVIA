import re
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

def bersihkan_teks(teks):
    if pd.isna(teks):
        return ""
    teks = str(teks).lower()
    teks = re.sub(r"[^a-z0-9\s]", " ", teks)
    teks = re.sub(r"\s+", " ", teks).strip()
    return teks

# 1. Load seluruh dataset (2000 baris)
df = pd.read_csv("mal_top2000_anime.csv").reset_index(drop=True)

# 2. Gabungkan fitur konten & bersihkan teks
df["teks_konten"] = (
    df["Name"].fillna("") + " " +
    df["Genres"].fillna("") + " " +
    df["Theme(s)"].fillna("") + " " +
    df["Studio"].fillna("") + " " +
    df["Demographic"].fillna("")
).apply(bersihkan_teks)

# 3. Fit TF-IDF Vectorizer pada 2000 anime
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df["teks_konten"])

# 4. Simpan model & data ke file .joblib
joblib.dump(vectorizer, "tfidf_2000_vectorizer.joblib")
joblib.dump(tfidf_matrix, "tfidf_2000_matrix.joblib")
joblib.dump(df, "anime_2000_df.joblib")

print(f"Selesai! Total data: {len(df)} anime | Bentuk matriks TF-IDF: {tfidf_matrix.shape}")