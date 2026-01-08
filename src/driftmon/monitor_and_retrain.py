from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich import print
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    p, r, t = precision_recall_curve(y_true, scores)
    f1 = (2 * p[:-1] * r[:-1]) / (p[:-1] + r[:-1] + 1e-12)
    return float(t[int(np.argmax(f1))])


def train_model(df: pd.DataFrame, text_col: str, seed: int = 42):
    X = df[text_col].astype(str).to_numpy()
    y = df["y"].astype(int).to_numpy()

    vec = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        stop_words="english",
    )
    Xt = vec.fit_transform(X)

    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    clf.fit(Xt, y)

    scores = clf.predict_proba(Xt)[:, 1]
    thr = best_f1_threshold(y, scores)
    return vec, clf, thr


def eval_by_period(df: pd.DataFrame, vec, clf, thr: float, text_col: str):
    rows = []
    for p in sorted(df["period"].unique()):
        dfp = df[df["period"] == p]
        X = vec.transform(dfp[text_col].astype(str).to_numpy())
        y = dfp["y"].astype(int).to_numpy()

        scores = clf.predict_proba(X)[:, 1]
        pred = (scores >= thr).astype(int)

        rows.append(
            {
                "period": int(p),
                "n": int(len(y)),
                "spam_rate": float(y.mean()),
                "pr_auc": float(average_precision_score(y, scores)),
                "roc_auc": float(roc_auc_score(y, scores)) if len(np.unique(y)) > 1 else float("nan"),
                "f1": float(f1_score(y, pred)),
            }
        )
    return pd.DataFrame(rows).sort_values("period")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/processed/sms_periods.csv")
    ap.add_argument("--text_col", type=str, default="text_drifted")
    ap.add_argument("--perf_csv", type=str, default="reports/performance_by_period.csv")
    ap.add_argument("--drift_csv", type=str, default="reports/drift_by_period.csv")
    ap.add_argument("--out_dir", type=str, default="reports")
    ap.add_argument("--psi_thr", type=float, default=0.20)   # moderate drift
    ap.add_argument("--js_thr", type=float, default=0.08)    # tune after seeing values
    ap.add_argument("--min_consecutive", type=int, default=2) # reduce false alarms
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.data)

    perf = pd.read_csv(args.perf_csv).sort_values("period")
    drift = pd.read_csv(args.drift_csv).sort_values("period")

    merged = perf.merge(drift, on="period", how="inner")

    # ---- Alert rules ----
    merged["drift_flag"] = (
        (merged["psi_mean_tfidf"] >= args.psi_thr) | (merged["js_pred"] >= args.js_thr)
    ).astype(int)

    # Require consecutive flags to avoid one-off spikes
    consec = 0
    retrain_period = None
    for _, row in merged.iterrows():
        if int(row["drift_flag"]) == 1:
            consec += 1
        else:
            consec = 0
        if consec >= args.min_consecutive:
            retrain_period = int(row["period"])
            break

    print("\n[bold]Monitoring summary[/bold]")
    print(merged[["period", "pr_auc", "f1", "psi_mean_tfidf", "js_pred", "drift_flag"]])

    if retrain_period is None:
        print("\n[yellow]No retrain triggered[/yellow] with current thresholds.")
        retrain_period = int(merged["period"].max())

    print(f"\n[cyan]Retrain trigger period:[/cyan] {retrain_period}")

    # ---- Train baseline (original) using periods 0-1 ----
    df_base = df[df["period"].isin([0, 1])]
    vec0, clf0, thr0 = train_model(df_base, args.text_col, seed=args.seed)
    before = eval_by_period(df, vec0, clf0, thr0, args.text_col)
    before.to_csv(Path(args.out_dir) / "performance_before_retrain.csv", index=False)

    # ---- Retrain using data up to retrain_period (inclusive) ----
    df_retrain = df[df["period"] <= retrain_period]
    vec1, clf1, thr1 = train_model(df_retrain, args.text_col, seed=args.seed)
    after = eval_by_period(df, vec1, clf1, thr1, args.text_col)
    after.to_csv(Path(args.out_dir) / "performance_after_retrain.csv", index=False)

    # ---- Save model bundle ----
    joblib.dump(
        {"vectorizer": vec1, "model": clf1, "threshold": thr1, "trained_upto_period": retrain_period},
        Path("models") / "retrained.joblib",
    )

    # ---- Plot before vs after (PR-AUC) ----
    plt.figure()
    plt.plot(before["period"], before["pr_auc"], marker="o", label="Before retrain")
    plt.plot(after["period"], after["pr_auc"], marker="o", label="After retrain")
    plt.axvline(retrain_period, linestyle="--")
    plt.title("PR-AUC over time: before vs after retrain")
    plt.xlabel("Period")
    plt.ylabel("PR-AUC")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(args.out_dir) / "pr_auc_before_after.png", dpi=200)
    plt.close()

    # ---- Plot drift score + trigger ----
    plt.figure()
    plt.plot(merged["period"], merged["psi_mean_tfidf"], marker="o", label="PSI (input)")
    plt.plot(merged["period"], merged["js_pred"], marker="o", label="JS (pred)")
    plt.axvline(retrain_period, linestyle="--")
    plt.title("Drift signals over time (trigger shown)")
    plt.xlabel("Period")
    plt.ylabel("Drift score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(args.out_dir) / "drift_signals_trigger.png", dpi=200)
    plt.close()

    summary = {
        "psi_threshold": args.psi_thr,
        "js_threshold": args.js_thr,
        "min_consecutive": args.min_consecutive,
        "retrain_trigger_period": int(retrain_period),
        "baseline_train_periods": [0, 1],
        "retrain_train_periods": list(range(0, retrain_period + 1)),
        "threshold_before": float(thr0),
        "threshold_after": float(thr1),
    }
    with open(Path(args.out_dir) / "monitor_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n[green]Saved[/green]")
    print(f"- {Path(args.out_dir) / 'performance_before_retrain.csv'}")
    print(f"- {Path(args.out_dir) / 'performance_after_retrain.csv'}")
    print(f"- {Path(args.out_dir) / 'pr_auc_before_after.png'}")
    print(f"- {Path(args.out_dir) / 'drift_signals_trigger.png'}")
    print(f"- {Path(args.out_dir) / 'monitor_summary.json'}")
    print(f"- models/retrained.joblib")


if __name__ == "__main__":
    main()
