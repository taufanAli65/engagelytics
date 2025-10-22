import streamlit as st
import pandas as pd
import joblib
from src.constants import MODEL_PATH, FEATURE_ORDER
from src.predict import predict_engagement # Mengimpor fungsi dari src

# Muat model (dilakukan sekali saat app dimuat)
try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    st.error(f"File model {MODEL_PATH} tidak ditemukan. Harap jalankan `src/train.py` terlebih dahulu.")
    st.stop()

# --- Tampilan Aplikasi ---
st.title("🤖 Prediksi Engagement Percakapan WhatsApp")
st.markdown("Dashboard ini memprediksi tingkat engagement (0, 1, 2) berdasarkan fitur pesan.")

# --- Label Mapping ---
label_map = {
    0: "Tidak Engage (Low) 😴",
    1: "Sedang (Medium) 🙂",
    2: "Sangat Engage (High) 🔥"
}

# --- Input Fitur di Sidebar ---
st.sidebar.header("Input Fitur Pesan:")

# Menggunakan FEATURE_ORDER untuk membuat input secara dinamis
input_data = {}

# Slider dan Input Angka
input_data['response_time_sec'] = st.sidebar.slider(
    "Waktu Respon (detik)", 0, 3600, 60, 
    help="Selisih waktu dari pesan sebelumnya."
)
input_data['message_length_words'] = st.sidebar.number_input(
    "Panjang Pesan (jumlah kata)", min_value=1, value=10
)
input_data['question_count'] = st.sidebar.number_input(
    "Jumlah Pertanyaan", min_value=0, value=0
)
input_data['emoji_count'] = st.sidebar.number_input(
    "Jumlah Emoji", min_value=0, value=0
)
input_data['reply_indicators'] = st.sidebar.number_input(
    "Indikator Respons (jumlah kata)", min_value=0, value=0, 
    help="Jumlah kata seperti 'iya', 'oke', 'sip' yang nunjukin engagement."
)
# Selectbox untuk fitur kategorikal seperti sentimen
input_data['sentiment_score'] = st.sidebar.selectbox(
    "Skor Sentimen (Placeholder)", 
    options=[-1, 0, 1], 
    format_func=lambda x: f"{x} ({'Negatif' if x == -1 else ('Positif' if x == 1 else 'Netral')})"
)


# --- Tombol Prediksi ---
if st.sidebar.button("Prediksi Engagement"):
    
    # Panggil fungsi prediksi
    try:
        prediction, proba_dict = predict_engagement(input_data)
        
        # Tampilkan hasil
        st.subheader("Hasil Prediksi:")
        
        # Tampilkan label yang sudah dipetakan
        result_text = label_map.get(prediction, "Label Tidak Dikenal")
        if prediction == 0:
            st.error(result_text)
        elif prediction == 1:
            st.warning(result_text)
        else:
            st.success(result_text)
        
        # Tampilkan detail probabilitas
        st.subheader("Distribusi Probabilitas:")
        
        # Ubah dict proba ke DataFrame agar mudah di-plot
        df_proba = pd.DataFrame(
            list(proba_dict.items()), 
            columns=['Label', 'Probabilitas']
        ).set_index('Label')
        
        # Mapping label di DataFrame untuk Tampilan
        df_proba.index = df_proba.index.map(label_map)
        
        st.bar_chart(df_proba)
        
        # Tampilkan input yang digunakan
        st.subheader("Fitur yang Digunakan untuk Prediksi:")
        st.json(input_data)

    except Exception as e:
        st.error(f"Terjadi kesalahan saat prediksi: {e}")