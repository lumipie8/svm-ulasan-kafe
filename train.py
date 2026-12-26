from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from preprocessing import bersihkan_teks

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "ulasan_kafe.csv"
MODEL_PATH = BASE_DIR / "model" / "svm_sentimen_kafe.joblib"
LABEL_ORDER = ["Positif", "Netral", "Negatif"]


def main():
    df = pd.read_csv(DATA_PATH, encoding="utf-8")
    df["ulasan"] = df["ulasan"].fillna("").astype(str)
    df["label"] = df["label"].fillna("").astype(str).str.strip()
    df["teks_bersih"] = df["ulasan"].apply(bersihkan_teks)

    X_train, X_test, y_train, y_test = train_test_split(
        df["teks_bersih"],
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
        ("svm", SVC(kernel="linear", C=1.0, probability=True, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    svm_step = pipeline.named_steps["svm"]

    print(f"Total data      : {len(df)} (latih: {len(X_train)}, uji: {len(X_test)})")
    print(f"Akurasi Uji     : {acc:.2%}")
    print(f"Macro F1-Score  : {f1:.2%}")
    print(f"Support Vectors : {int(svm_step.support_.shape[0])} titik")
    for kelas, jumlah in zip(svm_step.classes_, svm_step.n_support_):
        print(f"  - {kelas}: {int(jumlah)}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, labels=LABEL_ORDER, zero_division=0))

    print("Confusion Matrix (baris = aktual, kolom = prediksi):")
    print(pd.DataFrame(
        confusion_matrix(y_test, y_pred, labels=LABEL_ORDER),
        index=LABEL_ORDER,
        columns=LABEL_ORDER,
    ))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": pipeline,
        "label_order": LABEL_ORDER,
        "accuracy": float(acc),
        "macro_f1": float(f1),
        "total_data": int(len(df)),
    }, MODEL_PATH)
    print(f"\nModel tersimpan di: {MODEL_PATH}")


if __name__ == "__main__":
    main()
