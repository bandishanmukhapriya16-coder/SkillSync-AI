from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "career_training_data.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)

def train_and_save_model():
    data = pd.read_csv(DATA_FILE)
    X = data["skills"].fillna("").astype(str)
    y = data["career"].astype(str)

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z+#.]*\b"
    )
    X_vectorized = vectorizer.fit_transform(X)

    model = KNeighborsClassifier(
        n_neighbors=3,
        metric="cosine",
        algorithm="brute"
    )
    model.fit(X_vectorized, y)

    joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.pkl")
    joblib.dump(model, MODEL_DIR / "knn_model.pkl")

    # Keep a copy of the exact training data alongside the model.
    data.to_csv(MODEL_DIR / "training_data.csv", index=False)

    print("Model training completed.")
    print(f"Training examples: {len(data)}")
    print(f"Career categories: {y.nunique()}")
    print(f"Saved model files in: {MODEL_DIR}")

if __name__ == "__main__":
    train_and_save_model()
