import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# ==============================
# Dataset Gejala COVID-19
# ==============================
data = {
    'demam': [1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0],
    'batuk_kering': [1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0],
    'sesak_nafas': [1, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 0],
    'kelelahan': [1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0],
    'sakit_tenggorokan': [0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1],
    'usia_risiko_tinggi': [1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 0],
    'kontak_positif': [1, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0],
    'diagnosa': ['COVID', 'COVID', 'COVID', 'Flu', 'Flu', 'COVID', 'COVID',
                 'COVID', 'Flu', 'COVID', 'COVID', 'Flu', 'Flu', 'Flu', 'Flu']
}

df = pd.DataFrame(data)
X = df.drop('diagnosa', axis=1)
y = df['diagnosa']

model = DecisionTreeClassifier(criterion='entropy', max_depth=3)
model.fit(X, y)

# ==============================
# Tampilan Streamlit
# ==============================
st.set_page_config(page_title="Deteksi COVID-19")

st.title("🦠 Deteksi Gejala Penyakit COVID-19")
st.write("Aplikasi ini menggunakan algoritma **Decision Tree**")

st.subheader("Pilih Gejala Pasien")

demam = st.checkbox("Demam")
batuk = st.checkbox("Batuk Kering")
sesak = st.checkbox("Sesak Nafas")
lelah = st.checkbox("Kelelahan")
tenggorokan = st.checkbox("Sakit Tenggorokan")
usia = st.checkbox("Usia Risiko Tinggi")
kontak = st.checkbox("Kontak dengan Pasien Positif")

if st.button("🔍 Diagnosa"):
    pasien = pd.DataFrame([{
        'demam': int(demam),
        'batuk_kering': int(batuk),
        'sesak_nafas': int(sesak),
        'kelelahan': int(lelah),
        'sakit_tenggorokan': int(tenggorokan),
        'usia_risiko_tinggi': int(usia),
        'kontak_positif': int(kontak)
    }])

    hasil = model.predict(pasien)[0]

    st.subheader("Hasil Diagnosa")
    if hasil == "COVID":
        st.error("⚠️ Pasien Terindikasi COVID-19")
    else:
        st.success("✅ Pasien Terindikasi Flu")
