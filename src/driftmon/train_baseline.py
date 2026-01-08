from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rich import print
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    p, r, t = precision_recall_curve(y_true, scores)
    f1 = (2 * p[:-1] * r[:-1]) / (p[:-1] + r[:-1] + 1e-12)
    return float(t[int(np.argmax(f1))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/processed/sms_periods.csv")
    ap.add_argument("--text_col", type=str, default="text_drifted")
    ap.add_argument("--train_periods", type=str, default="0,1")  # early periods
    ap.add_argument("--model_out", type=str, default="models/baseline.joblib")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    train_periods = [int(x.strip()) for x in args.train_periods.split(",") if x.strip() != ""]
    df_train = df[df["period"].isin(train_periods)].copy()

    X_train = df_train[args.text_col].astype(str).to_numpy()
    y_train = df_train["y"].astype(int).to_numpy()

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        stop_words="english",
    )
    Xtr = vectorizer.fit_transform(X_train)

    model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=args.seed)
    model.fit(Xtr, y_train)

    # pick threshold on training (simple); later we can do a val split
    train_scores = model.predict_proba(Xtr)[:, 1]
    thr = best_f1_threshold(y_train, train_scores)

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "model": model, "threshold": thr, "train_periods": train_periods}, args.model_out)

    print("[green]Saved[/green]", args.model_out)
    print("Train periods:", train_periods, "| threshold:", f"{thr:.4f}")


if __name__ == "__main__":
    main()
