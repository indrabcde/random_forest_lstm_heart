"""
Prediksi Risiko Penyakit Jantung menggunakan Random Forest & LSTM
Dataset: heart_dataset_bersih_16ade2e4.csv (918 data pasien, 11 fitur klinis, 1 target)

Cara menjalankan (dengan scikit-learn & TensorFlow):
    pip install -r python/requirements.txt
    python python/heart_disease_rf_lstm.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, BatchNormalization, Dense, Dropout, Input

# ==============================================================================
# 1. KONFIGURASI PATH & SEED REPRODUCIBILITY
# ==============================================================================
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "public" / "assets" / "aistudio" / "heart_dataset_bersih_16ade2e4.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "saved_models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC_FEATURES = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
CATEGORICAL_FEATURES = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
TARGET_COL = "HeartDisease"


def load_and_preprocess_data(csv_path: Path, test_size: float = 0.2):
    """Memuat dataset CSV, melakukan encoding & scaling, serta split train/test."""
    df = pd.read_csv(csv_path)
    print(f"[INFO] Dataset dimuat: {df.shape[0]} baris, {df.shape[1]} kolom")
    print(f"[INFO] Distribusi Target -> Sehat (0): {(df[TARGET_COL] == 0).sum()}, "
          f"Penyakit Jantung (1): {(df[TARGET_COL] == 1).sum()}")

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL].values

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=SEED, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )

    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    feature_names = (
        NUMERIC_FEATURES
        + list(preprocessor.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES))
    )
    return X_train, X_test, y_train, y_test, preprocessor, feature_names


def evaluate_model(name: str, y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """Menghitung metrik evaluasi klasifikasi biner secara lengkap."""
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1_score": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    print(f"\n=== HASIL EVALUASI: {name} ===")
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1-Score  : {metrics['f1_score']:.4f}")
    print(f"ROC-AUC   : {metrics['roc_auc']:.4f}")
    print("Confusion Matrix:\n", np.array(metrics["confusion_matrix"]))
    print("\nClassification Report:\n", classification_report(y_true, y_pred, target_names=["Risiko Rendah (0)", "Risiko Tinggi (1)"]))
    return metrics


# ==============================================================================
# 2. METODE 1: RANDOM FOREST CLASSIFIER
# ==============================================================================
def train_random_forest(X_train, y_train, feature_names, n_estimators=200, max_depth=10):
    """Melatih model Random Forest dan menghitung 5-Fold Cross Validation serta Feature Importance."""
    rf_model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(rf_model, X_train, y_train, cv=cv, scoring="roc_auc")
    print(f"\n[Random Forest] 5-Fold CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    importances = sorted(
        zip(feature_names, rf_model.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )
    print("[Random Forest] Top 5 Fitur Paling Berpengaruh:")
    for feat, score in importances[:5]:
        print(f"  - {feat}: {score:.4f}")

    return rf_model, importances


# ==============================================================================
# 3. METODE 2: LONG SHORT-TERM MEMORY (LSTM)
# ==============================================================================
def reshape_for_lstm(X: np.ndarray, timesteps: int = 4) -> np.ndarray:
    """
    Mengubah matriks fitur tabular (n_samples, n_features) menjadi tensor 3D
    (n_samples, timesteps, features_per_step) agar dapat diproses oleh layer LSTM.
    """
    n_samples, n_features = X.shape
    pad_len = (timesteps - (n_features % timesteps)) % timesteps
    if pad_len > 0:
        X = np.pad(X, ((0, 0), (0, pad_len)), mode="constant")
    features_per_step = X.shape[1] // timesteps
    return X.reshape((n_samples, timesteps, features_per_step))


def build_and_train_lstm(X_train, y_train, X_test, y_test, timesteps: int = 4, epochs: int = 60):
    """Membangun dan melatih arsitektur jaringan saraf LSTM untuk klasifikasi risiko jantung."""
    X_train_seq = reshape_for_lstm(X_train, timesteps=timesteps)
    X_test_seq = reshape_for_lstm(X_test, timesteps=timesteps)

    model = Sequential([
        Input(shape=(X_train_seq.shape[1], X_train_seq.shape[2])),
        LSTM(64, return_sequences=True, dropout=0.2),
        BatchNormalization(),
        LSTM(32, return_sequences=False, dropout=0.2),
        Dense(16, activation="relu"),
        Dropout(0.2),
        Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train_seq,
        y_train,
        validation_data=(X_test_seq, y_test),
        epochs=epochs,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1,
    )
    return model, history, X_test_seq


# ==============================================================================
# 4. FUNGSI PREDIKSI PASIEN BARU (ENSEMBLE RF + LSTM)
# ==============================================================================
def predict_patient_risk(
    patient_data: dict,
    preprocessor: ColumnTransformer,
    rf_model: RandomForestClassifier,
    lstm_model: Sequential,
    timesteps: int = 4,
) -> dict:
    """Memprediksi probabilitas penyakit jantung untuk 1 pasien baru menggunakan RF & LSTM."""
    df_patient = pd.DataFrame([patient_data])
    X_proc = preprocessor.transform(df_patient)

    rf_prob = float(rf_model.predict_proba(X_proc)[0, 1])
    X_seq = reshape_for_lstm(X_proc, timesteps=timesteps)
    lstm_prob = float(lstm_model.predict(X_seq, verbose=0)[0, 0])
    ensemble_prob = (rf_prob + lstm_prob) / 2.0

    return {
        "random_forest_probability": round(rf_prob, 4),
        "lstm_probability": round(lstm_prob, 4),
        "ensemble_probability": round(ensemble_prob, 4),
        "risk_label": "Risiko Tinggi" if ensemble_prob >= 0.5 else "Risiko Rendah",
    }


def main():
    X_train, X_test, y_train, y_test, preprocessor, feature_names = load_and_preprocess_data(DATASET_PATH)

    # Latih Random Forest
    rf_model, rf_importances = train_random_forest(X_train, y_train, feature_names)
    rf_probs = rf_model.predict_proba(X_test)[:, 1]
    rf_metrics = evaluate_model("Random Forest Classifier", y_test, rf_probs)

    # Latih LSTM
    lstm_model, lstm_history, X_test_seq = build_and_train_lstm(X_train, y_train, X_test, y_test)
    lstm_probs = lstm_model.predict(X_test_seq, verbose=0).ravel()
    lstm_metrics = evaluate_model("LSTM Neural Network", y_test, lstm_probs)

    # ==========================================================================
    # 4. TABEL PERBANDINGAN AKURASI RANDOM FOREST vs LSTM
    # ==========================================================================
    comparison_df = pd.DataFrame([
        {
            "Metode": "Random Forest",
            "Accuracy": f"{rf_metrics['accuracy'] * 100:.2f}%",
            "Precision": f"{rf_metrics['precision'] * 100:.2f}%",
            "Recall": f"{rf_metrics['recall'] * 100:.2f}%",
            "F1-Score": f"{rf_metrics['f1_score'] * 100:.2f}%",
            "ROC-AUC": f"{rf_metrics['roc_auc']:.4f}",
        },
        {
            "Metode": "LSTM",
            "Accuracy": f"{lstm_metrics['accuracy'] * 100:.2f}%",
            "Precision": f"{lstm_metrics['precision'] * 100:.2f}%",
            "Recall": f"{lstm_metrics['recall'] * 100:.2f}%",
            "F1-Score": f"{lstm_metrics['f1_score'] * 100:.2f}%",
            "ROC-AUC": f"{lstm_metrics['roc_auc']:.4f}",
        },
    ])
    diff_acc = (rf_metrics["accuracy"] - lstm_metrics["accuracy"]) * 100
    winner = "Random Forest" if diff_acc > 0 else "LSTM" if diff_acc < 0 else "Seimbang"

    print("\n=== PERBANDINGAN AKURASI: RANDOM FOREST vs LSTM ===")
    print(comparison_df.to_string(index=False))
    print(f"\nSelisih Akurasi : {abs(diff_acc):.2f}% (Lebih unggul: {winner})")

    # Simpan artefak model & ringkasan evaluasi
    joblib.dump(preprocessor, OUTPUT_DIR / "preprocessor.joblib")
    joblib.dump(rf_model, OUTPUT_DIR / "random_forest_model.joblib")
    lstm_model.save(OUTPUT_DIR / "lstm_model.keras")

    summary = {
        "random_forest": rf_metrics,
        "lstm": lstm_metrics,
        "comparison": {
            "accuracy_diff_pct": round(abs(diff_acc), 2),
            "higher_accuracy_model": winner,
        },
        "top_features": [{"feature": f, "importance": float(s)} for f, s in rf_importances],
    }
    with open(OUTPUT_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
