import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity


def bersihkan_teks(teks):
    teks = str(teks).lower()
    teks = re.sub(r"[^a-z0-9\s]", " ", teks)
    teks = re.sub(r"\s+", " ", teks).strip()
    return teks


def ekstrak_genre_unik(seri_genre):
    genre_set = set()
    for nilai in seri_genre.dropna():
        bersih = (
            str(nilai)
            .replace("[", "")
            .replace("]", "")
            .replace("'", "")
            .replace('"', "")
        )
        for item in bersih.split(","):
            item = item.strip()
            if item:
                genre_set.add(item)
    return sorted(genre_set)


st.set_page_config(page_title="SPK Rekomendasi Top Anime", layout="wide")


@st.cache_resource
def load_assets():
    vec = joblib.load("tfidf_2000_vectorizer.joblib")
    mat = joblib.load("tfidf_2000_matrix.joblib")
    data = joblib.load("anime_2000_df.joblib")
    return vec, mat, data


vectorizer, tfidf_matrix, df = load_assets()

st.title("Sistem Pendukung Keputusan Rekomendasi Top Anime")
st.write(
    "Masukkan preferensi genre, tema, studio, atau kata kunci untuk mencari anime "
    "paling mirip menggunakan TF-IDF & Cosine Similarity."
)

# Form input utama
col1, col2 = st.columns([3, 1])
with col1:
    query_user = st.text_input(
        "Masukkan Preferensi / Query User",
        placeholder="Contoh: action adventure fantasy drama supernatural idols music ghibli",
    )
with col2:
    top_n = st.number_input(
        "Jumlah Rekomendasi (Top-N)", min_value=1, max_value=50, value=10, step=1
    )

# Filter tambahan
col_f1, col_f2 = st.columns(2)
with col_f1:
    if "Type" in df.columns:
        tipe_bersih = sorted(
            {str(t).strip() for t in df["Type"].dropna() if str(t).strip() != ""}
        )
        tipe_list = ["Semua"] + tipe_bersih
    else:
        tipe_list = ["Semua"]
    tipe_pilihan = st.selectbox("Filter Tipe Anime", tipe_list)

with col_f2:
    min_score = st.slider(
        "Skor Minimal MAL", min_value=0.0, max_value=10.0, value=0.0, step=0.1
    )

genre_unik = ekstrak_genre_unik(df["Genres"]) if "Genres" in df.columns else []
pilihan_genre = st.multiselect(
    "Filter Genre Wajib (Opsional)",
    options=genre_unik,
    default=[],
)
wajib_cocok_genre = st.checkbox(
    "Pastikan kata di query juga muncul di kolom Genres (jika query diisi)",
    value=False,
)

if st.button("Tampilkan Rekomendasi"):
    query_bersih = bersihkan_teks(query_user)

    if not query_bersih and not pilihan_genre:
        st.warning("Masukkan kata kunci preferensi atau pilih minimal satu genre terlebih dahulu.")
    else:
        teks_query_efektif = (
            query_bersih if query_bersih else bersihkan_teks(" ".join(pilihan_genre))
        )
        vec_query = vectorizer.transform([teks_query_efektif])
        skor_sim = cosine_similarity(tfidf_matrix, vec_query).flatten()

        kolom_tersedia = [
            k for k in ["No", "Name", "Type", "Score", "Genres", "Theme(s)", "Studio"]
            if k in df.columns
        ]
        hasil = df[kolom_tersedia].copy()

        if "No" not in hasil.columns:
            hasil.insert(0, "No", range(1, len(hasil) + 1))

        hasil["Cosine_Similarity"] = np.round(skor_sim, 4)

        # 1. Filter tipe anime (hanya aktif jika bukan "Semua")
        if tipe_pilihan != "Semua" and "Type" in hasil.columns:
            hasil = hasil[
                hasil["Type"].fillna("").astype(str).str.strip().str.lower()
                == tipe_pilihan.strip().lower()
            ]

        # 2. Filter skor minimal
        if "Score" in hasil.columns:
            skor_numerik = pd.to_numeric(hasil["Score"], errors="coerce").fillna(0.0)
            hasil = hasil[skor_numerik >= float(min_score)]

        # 3. Filter genre wajib dari multiselect
        if pilihan_genre and "Genres" in hasil.columns:
            for g_pilih in pilihan_genre:
                hasil = hasil[
                    hasil["Genres"].fillna("").str.contains(g_pilih, case=False, regex=False)
                ]

        # 4. Filter agar token query juga muncul di kolom Genres (jika checkbox aktif & query diisi)
        if wajib_cocok_genre and query_bersih and "Genres" in hasil.columns:
            kata_query = query_bersih.split()
            hasil = hasil[
                hasil["Genres"].fillna("").apply(
                    lambda txt: any(k in bersihkan_teks(txt).split() for k in kata_query)
                )
            ]

        # Urutkan berdasarkan Cosine Similarity tertinggi, lalu Score
        sort_cols = ["Cosine_Similarity"] + (["Score"] if "Score" in hasil.columns else [])
        sort_asc = [False] * len(sort_cols)
        hasil = hasil.sort_values(by=sort_cols, ascending=sort_asc).reset_index(drop=True)
        hasil.insert(0, "Peringkat", hasil.index + 1)

        if hasil.empty:
            st.info("Tidak ada anime yang cocok dengan kombinasi query dan filter saat ini.")
        else:
            st.success(
                f"Menampilkan Top-{min(int(top_n), len(hasil))} rekomendasi dari "
                f"{len(hasil)} anime yang memenuhi filter."
            )
            st.dataframe(hasil.head(int(top_n)), use_container_width=True)