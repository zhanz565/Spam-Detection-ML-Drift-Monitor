from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rich import print


def load_sms_spam(path: str) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) != 2:
                continue
            label, text = parts
            rows.append((label, text))
    df = pd.DataFrame(rows, columns=["label", "text"])
    df["y"] = (df["label"].str.lower() == "spam").astype(int)
    return df


def inject_drift(text: str, rng: np.random.Generator, strength: float) -> str:
    """
    Drift simulator: as time increases, we modify text patterns
    to imitate evolving spam/ham content + obfuscation.
    strength in [0,1].
    """
    t = text

    # 1) Obfuscation (common in spam)
    if rng.random() < 0.15 * strength:
        t = t.replace("free", "fr33").replace("win", "w1n").replace("click", "cl1ck")

    # 2) Spacing/punctuation noise
    if rng.random() < 0.12 * strength:
        t = t.replace(" ", "  ")
    if rng.random() < 0.08 * strength:
        t = t + "!!!"

    # 3) New vocabulary (simulates new spam campaigns)
    if rng.random() < 0.10 * strength:
        t = t + " crypto airdrop telegram"

    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, default="data/raw/SMSSpamCollection")
    ap.add_argument("--out", type=str, default="data/processed/sms_periods.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_periods", type=int, default=6)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    df = load_sms_spam(args.input)

    # Shuffle once, then assign "time periods" with equal-sized chunks
    df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    # ensures periods are balanced (no tiny last bucket)
    df["period"] = (np.arange(len(df)) * args.n_periods) // len(df)
    df["period"] = df["period"].clip(0, args.n_periods - 1).astype(int)


    # Apply increasing drift strength by period
    new_text = []
    for _, row in df.iterrows():
        p = int(row["period"])
        strength = p / max(1, (args.n_periods - 1))  # 0..1
        new_text.append(inject_drift(row["text"], rng, strength))
    df["text_drifted"] = new_text

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"[green]Wrote[/green] {args.out}")
    print(df[["label", "period", "text_drifted"]].head(5))


if __name__ == "__main__":
    main()
