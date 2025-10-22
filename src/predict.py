import joblib
import pandas as pd
from src.constants import MODEL_PATH, FEATURE_ORDER

# Muat model saat skrip diimpor
try:
    model = joblib.load(MODEL_PATH)
    print("Model prediksi berhasil dimuat.")
except FileNotFoundError:
    print(f"Error: File model di {MODEL_PATH} tidak ditemukan.")
    print("Jalankan train.py terlebih dahulu.")
    model = None

def predict_engagement(input_data):
    """
    Membuat prediksi engagement dari data input.
    
    :param input_data: Sebuah dictionary berisi fitur
                       (e.g., {'response_time_sec': 10, ...})
    :return: (prediksi, probabilitas)
    """
    if model is None:
        raise RuntimeError("Model tidak dimuat. Jalankan train.py.")
        
    # Ubah dict ke DataFrame agar urutan kolom benar
    df = pd.DataFrame([input_data])
    
    # Pastikan urutan kolom sesuai dengan training
    df = df[FEATURE_ORDER] 
    
    # Lakukan prediksi
    prediction = model.predict(df)[0]
    probabilities = model.predict_proba(df)[0]
    
    # Buat dictionary probabilitas yang mudah dibaca
    labels = model.classes_
    proba_dict = {label: prob for label, prob in zip(labels, probabilities)}
    
    return prediction, proba_dict

if __name__ == "__main__":
    # Contoh penggunaan fungsi predict
    contoh_input = {
        'response_time_sec': 30,       # Cepat
        'message_length_words': 15,    # Panjang
        'question_count': 1,           # Bertanya
        'emoji_count': 2,              # Ada emoji
        'sentiment_score': 1           # Positif
    }
    
    pred, proba = predict_engagement(contoh_input)
    
    print(f"\n--- Contoh Prediksi ---")
    print(f"Input: {contoh_input}")
    print(f"Hasil Prediksi: {pred}")
    print(f"Probabilitas: {proba}")