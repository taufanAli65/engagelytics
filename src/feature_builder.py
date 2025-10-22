import pandas as pd
import re
import nltk
from nltk.tokenize import word_tokenize
from transformers import pipeline
from src.constants import PROCESSED_DATA_PATH, UNLABELED_FEATURES_PATH, TARGET_COLUMN

# Download NLTK data (hanya perlu sekali)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

# Load IndoBERT sentiment pipeline (load sekali untuk efisiensi)
sentiment_pipeline = pipeline(
    "sentiment-analysis", 
    model="w11wo/indonesian-roberta-base-sentiment-classifier",
    tokenizer="w11wo/indonesian-roberta-base-sentiment-classifier"
)

def get_indobert_sentiment(text):
    """
    Analisis sentimen menggunakan IndoBERT pretrained model.
    Mengembalikan: 1 (positif), 0 (netral), -1 (negatif)
    """
    try:
        # Truncate text jika terlalu panjang (max 500 karakter untuk safety)
        text = str(text)[:500]
        result = sentiment_pipeline(text, truncation=True, max_length=512)[0]
        label = result['label'].lower()
        if 'positive' in label or 'pos' in label:
            return 1
        elif 'negative' in label or 'neg' in label:
            return -1
        else:
            return 0
    except Exception as e:
        print(f"Error in sentiment analysis: {e}")
        return 0  # Default netral jika error

def build_features(df):
    """
    Menambahkan kolom fitur ke DataFrame yang sudah diparsing.
    """
    print("Memulai feature engineering...")
    
    # Urutkan berdasarkan waktu
    df = df.sort_values(by='timestamp').reset_index(drop=True)
    
    # 1. Fitur Temporal: response_time_sec
    df['prev_sender'] = df['sender'].shift(1)
    df['prev_timestamp'] = df['timestamp'].shift(1)
    
    # Hitung selisih waktu
    df['response_time_sec'] = (df['timestamp'] - df['prev_timestamp']).dt.total_seconds()
    
    # Hanya hitung response time jika sender-nya beda (artinya balasan)
    df.loc[df['sender'] == df['prev_sender'], 'response_time_sec'] = 0
    
    # Isi NaN (untuk pesan pertama) dengan 0
    df['response_time_sec'] = df['response_time_sec'].fillna(0)
    
    # 2. Fitur Tekstual: message_length_words
    df['message_length_words'] = df['message'].apply(lambda x: len(word_tokenize(str(x))))
    
    # 3. Fitur Tekstual: question_count
    # Regex untuk deteksi pertanyaan: tanda ? atau kata tanya/interogatif Indonesia
    question_pattern = r"(\?|gimana|kenapa|kapan|siapa|dimana|apa|bagaimana|kok|nggak|ya|tidak|betul|benar|serius|seru|keren|wow|mantap|sip|oke|iya|enggak|ga|gk|loh|dong|deh|nih|tu|itu|ini|ada|punya|mau|ingin|bisa|boleh|tau|gak|tahu|bilang|cerita|jelasin|jelaskan|tolong|bantu|help)"
    df['question_count'] = df['message'].apply(lambda x: len(re.findall(question_pattern, str(x).lower())))

    # 4. Fitur Tekstual: emoji_count
    # Regex sederhana untuk emoji umum
    emoji_pattern = r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF]'
    df['emoji_count'] = df['message'].apply(lambda x: len(re.findall(emoji_pattern, str(x))))

    # 5. Fitur Engagement: reply_indicators
    # Hitung kata-kata yang nunjukin respons atau ketertarikan
    reply_pattern = r"(iya|oke|sip|ya|betul|benar|mantap|keren|seru|wow|loh|dong|deh|nih|tu|itu|ini|ada|punya|mau|ingin|bisa|boleh|tau|tahu|bilang|cerita|jelasin|jelaskan|tolong|bantu|help)"
    df['reply_indicators'] = df['message'].apply(lambda x: len(re.findall(reply_pattern, str(x).lower())))
    print("Menerapkan analisis sentimen dengan IndoBERT...")
    df['sentiment_score'] = df['message'].apply(get_indobert_sentiment)
    
    # Pilih kolom akhir
    final_features = [
        'timestamp', 'sender', 'message', 
        'response_time_sec', 'message_length_words', 
        'question_count', 'emoji_count', 'reply_indicators', 'sentiment_score'
    ]
    df_features = df[final_features]
    
    return df_features

if __name__ == "__main__":
    df = pd.read_csv(PROCESSED_DATA_PATH, parse_dates=['timestamp'])
    df_features = build_features(df)
    
    df_features.to_csv(UNLABELED_FEATURES_PATH, index=False)
    print(f"Fitur berhasil dibuat dan disimpan di {UNLABELED_FEATURES_PATH}")
    print("\n--- LANGKAH SELANJUTNYA ---")
    print(f"Buka file tersebut, tambahkan kolom '{TARGET_COLUMN}',")
    print(f"dan simpan sebagai '{LABELED_FEATURES_PATH}' untuk memulai training.")