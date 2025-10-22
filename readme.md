# Proyek Prediksi Engagement WhatsApp

Proyek ini bertujuan membangun model ML untuk memprediksi tingkat engagement
lawan bicara di WhatsApp berdasarkan fitur temporal, tekstual, dan interaksi.

## Struktur Proyek

```
Engagelytics/
├── __init__.py
├── readme.md
├── requirements.txt
├── app/
│   └── streamlit_app.py
├── data/
│   ├── 01_raw/
│   │   └── chat_export.txt
│   ├── 02_processed/
│   │   └── parsed_chats.csv
│   └── 03_features/
│       ├── features_labeled.csv
│       └── features_unlabeled.csv
├── docs/
│   └── annotation_guidelines.md
├── models/
│   └── baseline_random_forest.pkl
└── src/
    ├── __init__.py
    ├── auto_label.py
    ├── constants.py
    ├── data_parser.py
    ├── feature_builder.py
    ├── predict.py
    └── train.py
```

## Alur Kerja (Workflow)

1.  **Setup Lingkungan**
    ```bash
    pip install -r requirements.txt
    python -m nltk.downloader punkt
    ```

2.  **Siapkan Data**
    - Ekspor chat WhatsApp Anda dan simpan sebagai `data/01_raw/chat_export.txt`.

2.  **Jalankan Pipeline Data**
    ```bash
    # 1. Parsing data mentah .txt ke .csv
    python3 -m src.data_parser

    # 2. Ekstraksi fitur dari data yang sudah diparsing (sekarang pakai IndoBERT sentiment + fitur engagement)
    python3 -m src.feature_builder
    ```

4.  **Langkah Manual (Krusial): Pelabelan Data**
    - Buka file `data/03_features/features_unlabeled.csv`.
    - Tambahkan kolom baru bernama `engagement_label`.
    - Isi setiap baris dengan label (0, 1, atau 2) berdasarkan
      rubrik di `docs/annotation_guidelines.md`.
    - Atau gunakan auto-labeling: `python3 -m src.auto_label` (rule-based awal, lalu edit manual).
    - Simpan file yang sudah dilabeli sebagai `data/03_features/features_labeled.csv`.

5.  **Training Model**
    ```bash
    # Melatih model baseline (Random Forest)
    python3 -m src.train
    ```
    - Model akan disimpan di `models/baseline_random_forest.pkl`.

6.  **Menjalankan Dashboard Prediksi**
    ```bash
    python3 -m streamlit run app/streamlit_app.py
    ```

## Troubleshooting

- **ModuleNotFoundError: No module named 'src'**: Pastikan run dari root project (`/Users/alienz/mgondinf/Engagelytics`) dan gunakan `python3 -m src.<script>` untuk semua script.
- **Streamlit command not found**: Gunakan `python3 -m streamlit run app/streamlit_app.py`.
- **XGBoost error**: Jika XGBoost gagal install, model tetap pakai RandomForest.
- **Sentiment analysis slow**: IndoBERT butuh GPU untuk cepat; di CPU bisa lambat untuk data besar.