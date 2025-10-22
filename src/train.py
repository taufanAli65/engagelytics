import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
# from xgboost import XGBClassifier  # Commented out due to libomp dependency on Mac
from src.constants import LABELED_FEATURES_PATH, MODEL_PATH, FEATURE_ORDER, TARGET_COLUMN

def train_model():
    """
    Melatih model baseline Random Forest (XGBoost gagal install di Mac).
    """
    print(f"Memuat data berlabel dari {LABELED_FEATURES_PATH}...")
    try:
        df = pd.read_csv(LABELED_FEATURES_PATH)
    except FileNotFoundError:
        print(f"Error: File {LABELED_FEATURES_PATH} tidak ditemukan.")
        print("Pastikan Anda sudah membuat dan melabeli file tersebut.")
        return

    # Pastikan data berlabel tidak ada NaN
    if df[TARGET_COLUMN].isnull().any():
        print(f"Error: Ada nilai null di kolom target '{TARGET_COLUMN}'.")
        print("Harap isi semua label sebelum training.")
        return
        
    # Mengisi NaN di fitur (jika ada) dengan 0
    df[FEATURE_ORDER] = df[FEATURE_ORDER].fillna(0)

    X = df[FEATURE_ORDER]
    y = df[TARGET_COLUMN]

    print(f"Distribusi kelas target:\n{y.value_counts(normalize=True)}")

    # Bagi data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.3, 
        random_state=42, 
        stratify=y  # Penting untuk data imbalanced
    )

    # Buat pipeline: Scaling -> Model
    # Random Forest tidak wajib di-scale, tapi ini praktek yang baik
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', RandomForestClassifier(random_state=42, class_weight='balanced'))
    ])

    print("Memulai training model...")
    pipeline.fit(X_train, y_train)

    # Evaluasi model
    print("Evaluasi model pada data test:")
    y_pred = pipeline.predict(X_test)
    
    print(classification_report(y_test, y_pred))
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Simpan model
    print(f"Menyimpan model ke {MODEL_PATH}...")
    joblib.dump(pipeline, MODEL_PATH)
    print("Model berhasil disimpan.")

if __name__ == "__main__":
    train_model()