from __future__ import annotations

import argparse
import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from rich import print

from drift_metrics import js_divergence_on_scores, psi_on_sparse_mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/processed/sms_periods.csv")
    ap.add_argument("--text_col", type=str, default="text_drifted")
    ap.add_argument("--model_path", type=str, default="models/baseline.joblib")
    ap.add_argument("--out_dir", type=str, default="reports")
    ap.add_argument("--ref_periods", type=str, default="0,1")  # baseline reference window
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.data)

    bundle = joblib.load(args.model_path)
    vectorizer = bundle["vectorizer"]
    model = bundle["model"]

    ref_periods = [int(x.strip()) for x in args.ref_periods.split(",") if x.strip() != ""]
    df_ref = df[df["period"].isin(ref_periods)]

    X_ref_text = df_ref[args.text_col].astype(str).to_numpy()
    X_ref = vectorizer.transform(X_ref_text)
    scores_ref = model.predict_proba(X_ref)[:, 1]

    periods = sorted(df["period"].unique().tolist())
    rows = []
    for p in periods:
        dfp = df[df["period"] == p]
        X_text = dfp[args.text_col].astype(str).to_numpy()
        X = vectorizer.transform(X_text)
        scores = model.predict_proba(X)[:, 1]

        psi_val = psi_on_sparse_mean(X_ref, X)
        js_val = js_divergence_on_scores(scores_ref, scores, bins=30)

        rows.append({"period": int(p), "psi_mean_tfidf": float(psi_val), "js_pred": float(js_val)})

    out = pd.DataFrame(rows).sort_values("period")
    out_path = Path(args.out_dir) / "drift_by_period.csv"
    out.to_csv(out_path, index=False)

    print("\n[bold]Drift by period[/bold]")
    print(out)
    print(f"\nSaved: {out_path}")

    # plots
    plt.figure()
    plt.plot(out["period"], out["psi_mean_tfidf"], marker="o")
    plt.title(f"Input drift (PSI) vs Period (ref={ref_periods})")
    plt.xlabel("Period")
    plt.ylabel("PSI (mean TF-IDF)")
    plt.tight_layout()
    plt.savefig(Path(args.out_dir) / "psi_over_time.png", dpi=200)
    plt.close()

    plt.figure()
    plt.plot(out["period"], out["js_pred"], marker="o")
    plt.title(f"Prediction drift (JS divergence) vs Period (ref={ref_periods})")
    plt.xlabel("Period")
    plt.ylabel("JS divergence (pred probs)")
    plt.tight_layout()
    plt.savefig(Path(args.out_dir) / "js_pred_over_time.png", dpi=200)
    plt.close()

    print(f"Saved: {Path(args.out_dir) / 'psi_over_time.png'}")
    print(f"Saved: {Path(args.out_dir) / 'js_pred_over_time.png'}")


if __name__ == "__main__":
    main()
