from pathlib import Path

# Mendefinisikan root directory proyek
ROOT_DIR = Path(__file__).parent.parent

# Path Data
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "01_raw" / "chat_export.txt"
PROCESSED_DATA_PATH = DATA_DIR / "02_processed" / "parsed_chats.csv"
FEATURES_DIR = DATA_DIR / "03_features"
UNLABELED_FEATURES_PATH = FEATURES_DIR / "features_unlabeled.csv"
LABELED_FEATURES_PATH = FEATURES_DIR / "features_labeled.csv"

# Path Model
MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "baseline_random_forest.pkl"

# Definisi Fitur
# Ini penting agar urutan fitur konsisten saat training dan prediksi
FEATURE_ORDER = [
    'response_time_sec',
    'message_length_words',
    'question_count',
    'emoji_count',
    'reply_indicators',
    'sentiment_score' # Fitur placeholder
]

TARGET_COLUMN = 'engagement_label'