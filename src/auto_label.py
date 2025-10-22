import pandas as pd
from src.constants import UNLABELED_FEATURES_PATH, LABELED_FEATURES_PATH, TARGET_COLUMN

def auto_label_engagement(df):
    """
    Auto-label engagement berdasarkan rule sederhana.
    2: Sangat Engage - Cepat respon, banyak pertanyaan, positif, emoji
    1: Sedang - Respon wajar, ada interaksi
    0: Tidak Engage - Lambat, singkat, negatif
    """
    labels = []
    
    for _, row in df.iterrows():
        score = 0
        
        # Response time: Cepat = +2, Sedang = +1, Lambat = 0
        if row['response_time_sec'] < 300:  # < 5 menit
            score += 2
        elif row['response_time_sec'] < 1800:  # < 30 menit
            score += 1
        
        # Message length: Panjang = +1
        if row['message_length_words'] > 10:
            score += 1
        
        # Questions: Banyak = +2
        if row['question_count'] > 0:
            score += 2
        
        # Emojis: Ada = +1
        if row['emoji_count'] > 0:
            score += 1
        
        # Reply indicators: Banyak = +1
        if row['reply_indicators'] > 0:
            score += 1
        
        # Sentiment: Positif = +1, Negatif = -1
        if row['sentiment_score'] == 1:
            score += 1
        elif row['sentiment_score'] == -1:
            score -= 1
        
        # Assign label berdasarkan score
        if score >= 4:
            labels.append(2)  # Sangat Engage
        elif score >= 2:
            labels.append(1)  # Sedang
        else:
            labels.append(0)  # Tidak Engage
    
    df[TARGET_COLUMN] = labels
    return df

if __name__ == "__main__":
    df = pd.read_csv(UNLABELED_FEATURES_PATH, parse_dates=['timestamp'])
    df_labeled = auto_label_engagement(df)
    
    df_labeled.to_csv(LABELED_FEATURES_PATH, index=False)
    print(f"Auto-labeling selesai. Data labeled disimpan di {LABELED_FEATURES_PATH}")
    print("Distribusi label:")
    print(df_labeled[TARGET_COLUMN].value_counts())