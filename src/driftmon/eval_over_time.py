from __future__ import annotations

import argparse
import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich import print
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/processed/sms_periods.csv")
    ap.add_argument("--text_col", type=str, default="text_drifted")
    ap.add_argument("--model_path", type=str, default="models/baseline.joblib")
    ap.add_argument("--out_dir", type=str, default="reports")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.data)
    bundle = joblib.load(args.model_path)
    vectorizer = bundle["vectorizer"]
    model = bundle["model"]
    thr = float(bundle["threshold"])
    train_periods = bundle.get("train_periods", [])

    periods = sorted(df["period"].unique().tolist())

    rows = []
    for p in periods:
        dfp = df[df["period"] == p]
        X = dfp[args.text_col].astype(str).to_numpy()
        y = dfp["y"].astype(int).to_numpy()

        Xt = vectorizer.transform(X)
        scores = model.predict_proba(Xt)[:, 1]
        pred = (scores >= thr).astype(int)

        pr_auc = average_precision_score(y, scores)
        roc_auc = roc_auc_score(y, scores)
        f1 = f1_score(y, pred)
        prec = precision_score(y, pred, zero_division=0)
        rec = recall_score(y, pred, zero_division=0)

        rows.append(
            {
                "period": int(p),
                "n": int(len(y)),
                "spam_rate": float(y.mean()),
                "pr_auc": float(pr_auc),
                "roc_auc": float(roc_auc),
                "f1": float(f1),
                "precision": float(prec),
                "recall": float(rec),
            }
        )

    out = pd.DataFrame(rows).sort_values("period")
    out_path = Path(args.out_dir) / "performance_by_period.csv"
    out.to_csv(out_path, index=False)

    print("\n[bold]Performance by period[/bold]")
    print(out)

    # Plot PR-AUC over time
    plt.figure()
    plt.plot(out["period"], out["pr_auc"], marker="o")
    plt.title(f"PR-AUC vs Time Period (trained on {train_periods})")
    plt.xlabel("Period")
    plt.ylabel("PR-AUC")
    plt.tight_layout()
    plt.savefig(Path(args.out_dir) / "pr_auc_over_time.png", dpi=200)
    plt.close()

    # Plot F1 over time
    plt.figure()
    plt.plot(out["period"], out["f1"], marker="o")
    plt.title(f"F1 vs Time Period (threshold={thr:.3f})")
    plt.xlabel("Period")
    plt.ylabel("F1")
    plt.tight_layout()
    plt.savefig(Path(args.out_dir) / "f1_over_time.png", dpi=200)
    plt.close()

    print(f"\nSaved: {out_path}")
    print(f"Saved: {Path(args.out_dir) / 'pr_auc_over_time.png'}")
    print(f"Saved: {Path(args.out_dir) / 'f1_over_time.png'}")


if __name__ == "__main__":
    main()
