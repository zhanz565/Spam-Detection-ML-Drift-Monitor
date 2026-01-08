from __future__ import annotations

import numpy as np


def _safe_hist(x: np.ndarray, bins: int = 20, eps: float = 1e-12):
    hist, edges = np.histogram(x, bins=bins, range=(0.0, 1.0), density=False)
    p = hist.astype(float) + eps
    p = p / p.sum()
    return p, edges


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """Jensen–Shannon divergence between two discrete distributions."""
    p = np.asarray(p, dtype=float) + eps
    q = np.asarray(q, dtype=float) + eps
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def kl(a, b):
        return float(np.sum(a * np.log(a / b)))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def js_divergence_on_scores(scores_ref: np.ndarray, scores_cur: np.ndarray, bins: int = 30) -> float:
    """JS divergence comparing probability-score distributions."""
    p, _ = _safe_hist(scores_ref, bins=bins)
    q, _ = _safe_hist(scores_cur, bins=bins)
    return js_divergence(p, q)


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10, eps: float = 1e-12) -> float:
    """
    Population Stability Index (PSI) for 1D numeric distributions.
    Common drift heuristic: PSI > 0.1 minor, > 0.2 moderate, > 0.3 significant
    """
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)

    # use ref quantiles as bin edges (stable)
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = ref_counts.astype(float) / max(1, ref_counts.sum())
    cur_pct = cur_counts.astype(float) / max(1, cur_counts.sum())

    ref_pct = np.clip(ref_pct, eps, 1.0)
    cur_pct = np.clip(cur_pct, eps, 1.0)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_on_sparse_mean(X_ref, X_cur, eps: float = 1e-12) -> float:
    """
    Practical PSI for text features:
    Use per-sample mean TF-IDF value as a stable 1D summary.
    """
    ref = np.asarray(X_ref.mean(axis=1)).ravel()
    cur = np.asarray(X_cur.mean(axis=1)).ravel()
    return psi(ref, cur, bins=10, eps=eps)
