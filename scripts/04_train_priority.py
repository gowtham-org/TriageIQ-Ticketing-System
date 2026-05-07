"""
STEP 4 — XGBOOST PRIORITY + SLA PREDICTOR
==========================================
What this does:
- Trains TWO models using XGBoost:
  1. Priority classifier → predicts P1/P2/P3/P4/P5
  2. SLA breach predictor → predicts probability ticket will breach SLA (0.0 to 1.0)

Why XGBoost (not another neural net)?
- XGBoost works great on structured/tabular features
- Much faster to train than BERT (seconds not hours)
- Easy to interpret — you can see which features mattered
- Your slides specifically mention XGBoost for this component

Features we use:
- TF-IDF on description text (converts words to numbers)
- Text length, word count (rough urgency signals)
- Project name encoded

Both models saved to models/saved/priority/

Run this AFTER step 1.
"""

import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score
from scipy.sparse import hstack
import xgboost as xgb

DATA_PATH = os.path.join(os.path.dirname(__file__), "../data/train_data.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "../models/saved/priority")
os.makedirs(MODEL_DIR, exist_ok=True)

PRIORITY_ORDER = ["P1", "P2", "P3", "P4", "P5"]


def build_features(df, tfidf=None, fit=True):
    """
    Converts raw dataframe → feature matrix for XGBoost.
    Combines TF-IDF text features with simple numeric features.
    """
    texts = df["description"].astype(str).tolist()

    # TF-IDF: converts description text into word frequency features
    # max_features=5000 means we track the 5000 most informative words
    if fit:
        tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=3)
        text_features = tfidf.fit_transform(texts)
    else:
        text_features = tfidf.transform(texts)

    # Simple numeric features that correlate with urgency
    numeric = pd.DataFrame({
        "text_len": df["description"].str.len().fillna(0),
        "word_count": df["description"].str.split().str.len().fillna(0),
        # longer descriptions often = more complex bugs = higher priority
    }).values

    # Combine text + numeric into one feature matrix
    from scipy.sparse import csr_matrix
    feature_matrix = hstack([text_features, csr_matrix(numeric)])
    return feature_matrix, tfidf


def main():
    print("Loading training data...")
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["description", "priority_clean"])
    df = df[df["priority_clean"].isin(PRIORITY_ORDER)]
    print(f"  {len(df):,} rows loaded")
    print(f"  Priority distribution:\n{df['priority_clean'].value_counts().to_string()}")
    print(f"  SLA breach rate: {df['sla_breach'].mean():.1%}")

    # ── Feature engineering ───────────────────────────────────────────────────
    print("\nBuilding features...")
    X, tfidf = build_features(df, fit=True)

    # ── MODEL 1: Priority Classifier ──────────────────────────────────────────
    print("\n--- Training Priority Classifier ---")
    le_priority = LabelEncoder()
    le_priority.fit(PRIORITY_ORDER)
    y_priority = le_priority.transform(df["priority_clean"])

    X_train, X_val, y_train, y_val = train_test_split(
        X, y_priority, test_size=0.15, random_state=42, stratify=y_priority
    )

    priority_model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42,
        tree_method="hist",   # faster training
    )
    priority_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )

    y_pred_priority = priority_model.predict(X_val)
    print("\nPriority Classifier Results:")
    print(classification_report(y_val, y_pred_priority, target_names=PRIORITY_ORDER))

    # ── MODEL 2: SLA Breach Predictor ─────────────────────────────────────────
    print("\n--- Training SLA Breach Predictor ---")
    y_sla = df["sla_breach"].values

    X_train_s, X_val_s, y_train_s, y_val_s = train_test_split(
        X, y_sla, test_size=0.15, random_state=42
    )

    sla_model = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric="auc",
        scale_pos_weight=(y_sla == 0).sum() / (y_sla == 1).sum(),  # handle class imbalance
        random_state=42,
        tree_method="hist",
    )
    sla_model.fit(
        X_train_s, y_train_s,
        eval_set=[(X_val_s, y_val_s)],
        verbose=50,
    )

    y_pred_sla = sla_model.predict_proba(X_val_s)[:, 1]
    auc = roc_auc_score(y_val_s, y_pred_sla)
    print(f"\nSLA Predictor AUC-ROC: {auc:.4f}")

    # ── Save everything ───────────────────────────────────────────────────────
    print(f"\nSaving models to {MODEL_DIR}...")
    with open(os.path.join(MODEL_DIR, "tfidf.pkl"), "wb") as f:
        pickle.dump(tfidf, f)
    with open(os.path.join(MODEL_DIR, "priority_model.pkl"), "wb") as f:
        pickle.dump(priority_model, f)
    with open(os.path.join(MODEL_DIR, "sla_model.pkl"), "wb") as f:
        pickle.dump(sla_model, f)
    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le_priority, f)

    print("Done! XGBoost models saved.")
    print("  tfidf.pkl          → TF-IDF vectorizer")
    print("  priority_model.pkl → priority classifier")
    print("  sla_model.pkl      → SLA breach predictor")
    print("  label_encoder.pkl  → maps P1-P5 ↔ integers")


if __name__ == "__main__":
    main()
