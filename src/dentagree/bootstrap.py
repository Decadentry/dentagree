"""Resampling weights for case-level and clustered (e.g. teeth within skulls) designs."""

from __future__ import annotations

import numpy as np

__all__ = ["resample_weights", "percentile_ci", "two_sided_p"]

SCHEMES = ("case", "cluster", "two-stage")


def resample_weights(
    clusters,
    n_boot: int,
    rng: np.random.Generator | int | None = None,
    scheme: str = "two-stage",
) -> np.ndarray:
    """Bootstrap case weights, shape ``(n_boot, n_cases)``.

    Parameters
    ----------
    clusters:
        Cluster label of every case (e.g. skull or patient id).  Ignored for
        ``scheme="case"``.
    scheme:
        ``"case"``: ordinary bootstrap of cases (assumes independent cases).
        ``"cluster"``: draw clusters with replacement and keep all their cases
        (Davison & Hinkley 1997, strategy 1 / Field & Welsh 2007).
        ``"two-stage"``: draw clusters, then draw cases with replacement inside each
        drawn cluster.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    rng = np.random.default_rng(rng)
    clusters = np.asarray(clusters)
    n = clusters.size
    if n == 0:
        raise ValueError("no cases")
    if scheme == "case":
        return rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(float)
    labels, idx = np.unique(clusters, return_inverse=True)
    g = labels.size
    draws = rng.multinomial(g, np.full(g, 1.0 / g), size=n_boot)  # (B, g) times each cluster drawn
    if scheme == "cluster":
        return draws[:, idx].astype(float)
    # two-stage: for each time a cluster is drawn, resample its cases
    w = np.zeros((n_boot, n))
    members = [np.flatnonzero(idx == j) for j in range(g)]
    for j, m in enumerate(members):
        size = m.size
        w[:, m] = rng.multinomial(size * draws[:, j], np.full(size, 1.0 / size))
    return w


def percentile_ci(samples, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of the finite bootstrap replicates."""
    s = np.asarray(samples, dtype=float)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return (float("nan"), float("nan"))
    a = (1 - level) / 2
    lo, hi = np.quantile(s, [a, 1 - a])
    return (float(lo), float(hi))


def two_sided_p(diffs) -> float:
    """Bootstrap two-sided p-value for H0: difference = 0 (percentile inversion).

    ``p = min(1, 2 * min((1 + #{d <= 0}) / (B + 1), (1 + #{d >= 0}) / (B + 1)))`` over the
    ``B`` finite replicates, so p is never exactly 0 (Davison & Hinkley 1997, eq. 4.11).
    """
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float("nan")
    b = d.size
    p = 2 * min((1 + (d <= 0).sum()) / (b + 1), (1 + (d >= 0).sum()) / (b + 1))
    return float(min(1.0, p))
