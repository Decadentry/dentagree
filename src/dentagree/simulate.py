"""Simulation of clustered multi-observer ratings, for precision and power planning.

Generating model ("accuracy mixture"): every case has a true category drawn from
``prevalence``.  Each observer reports the true category with probability ``s`` and
otherwise a category drawn at random from ``prevalence``.  For two observers with
the same ``s`` the population Cohen kappa equals ``s**2`` exactly (chance agreement
is ``sum(prevalence**2)`` and observed agreement is ``s**2 + (1-s**2) * sum(prev**2)``).
Clustering: each cluster (skull/patient) shifts ``s`` by a normal random effect with
SD ``tau`` (clipped to [0, 1]), so cases in a cluster are easier or harder together.
Two conditions (e.g. dose protocols) rate the same cases: same true category and same
cluster effect, different ``s``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import coefficients as co
from .bootstrap import percentile_ci, resample_weights

__all__ = ["Design", "cluster_sizes", "simulate_ratings", "population_kappa", "precision_power"]


@dataclass(frozen=True)
class Design:
    """A study design: cases nested in clusters, observers, categories."""

    cluster_sizes: tuple[int, ...]
    n_observers: int = 2
    prevalence: tuple[float, ...] = (0.7, 0.3)

    @property
    def n_cases(self) -> int:
        return int(sum(self.cluster_sizes))

    @property
    def q(self) -> int:
        return len(self.prevalence)


def cluster_sizes(n_cases: int, n_clusters: int) -> tuple[int, ...]:
    """Split ``n_cases`` into ``n_clusters`` near-equal clusters (larger ones first)."""
    if n_clusters < 1 or n_cases < n_clusters:
        raise ValueError("need 1 <= n_clusters <= n_cases")
    base, extra = divmod(n_cases, n_clusters)
    return tuple(base + 1 if i < extra else base for i in range(n_clusters))


def _labels(sizes) -> np.ndarray:
    return np.repeat(np.arange(len(sizes)), sizes)


def simulate_ratings(
    design: Design,
    s_by_condition: tuple[float, ...],
    tau: float = 0.0,
    rng: np.random.Generator | int | None = None,
):
    """Simulate ratings.

    Returns ``(ratings, clusters)`` where ``ratings`` has shape
    ``(n_conditions, n_cases, n_observers)`` with category codes.
    """
    if tau < 0:
        raise ValueError("tau must be >= 0")
    rng = np.random.default_rng(rng)
    prev = np.asarray(design.prevalence, dtype=float)
    prev = prev / prev.sum()
    cl = _labels(design.cluster_sizes)
    n, k = design.n_cases, design.n_observers
    truth = rng.choice(design.q, size=n, p=prev)
    u = rng.normal(0.0, tau, size=len(design.cluster_sizes))[cl] if tau > 0 else np.zeros(n)
    out = np.empty((len(s_by_condition), n, k), dtype=int)
    for c, s in enumerate(s_by_condition):
        s_case = np.clip(s + u, 0.0, 1.0)
        correct = rng.random((n, k)) < s_case[:, None]
        noise = rng.choice(design.q, size=(n, k), p=prev)
        out[c] = np.where(correct, truth[:, None], noise)
    return out, cl


def population_kappa(design: Design, s: float, tau: float = 0.0) -> float:
    """Population (mean pairwise) Cohen kappa under the model: ``E[clip(s + U, 0, 1)**2]``, U ~ N(0, tau^2).

    Given the cluster effect, two observers agree beyond chance with probability ``s_c**2`` and
    every observer's marginal equals the prevalence, so the pooled kappa is ``E[s_c**2]``
    (``s**2`` when ``tau == 0``).  Computed by numerical integration.
    """
    if tau == 0:
        return s**2
    from scipy import integrate, stats

    def f(u):
        return min(max(s + u, 0.0), 1.0) ** 2 * stats.norm.pdf(u, 0.0, tau)

    lo, hi = -10 * tau, 10 * tau
    breaks = [x for x in (-s, 1 - s) if lo < x < hi]
    val, _ = integrate.quad(f, lo, hi, points=breaks or None, limit=200)
    return float(val)


def _mean_pairwise_kappa(R: np.ndarray, q: int, W: np.ndarray | None):
    k = R.shape[1]
    vals = [np.atleast_1d(co.cohen_kappa(R[:, i], R[:, j], q, None, W)) for i in range(k) for j in range(i + 1, k)]
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(np.vstack(vals), axis=0)


def precision_power(
    design: Design,
    kappa_a: float,
    kappa_b: float,
    tau: float = 0.0,
    n_sim: int = 300,
    n_boot: int = 1000,
    scheme: str = "two-stage",
    level: float = 0.95,
    seed: int = 2026,
) -> dict:
    """Monte Carlo summary for a two-condition paired design.

    ``kappa_a`` / ``kappa_b`` are the target pairwise kappas (``s = sqrt(kappa)``).
    Reports, over ``n_sim`` simulated studies: mean estimate and mean CI width of
    kappa in condition A, coverage of the A interval for the population value, and
    the share of studies whose paired CI for ``kappa_a - kappa_b`` excludes 0 (power,
    or type I error when ``kappa_a == kappa_b``).
    """
    rng = np.random.default_rng(seed)
    sa, sb = np.sqrt(kappa_a), np.sqrt(kappa_b)
    true_a = population_kappa(design, sa, tau)
    true_b = population_kappa(design, sb, tau)
    est, width, cover, reject, undefined = [], [], [], [], 0
    for _ in range(n_sim):
        R, cl = simulate_ratings(design, (sa, sb), tau, rng)
        W = resample_weights(cl, n_boot, rng, scheme)
        ka = _mean_pairwise_kappa(R[0], design.q, None)[0]
        if not np.isfinite(ka):
            undefined += 1
            continue
        ba = _mean_pairwise_kappa(R[0], design.q, W)
        bb = _mean_pairwise_kappa(R[1], design.q, W)
        lo, hi = percentile_ci(ba, level)
        dlo, dhi = percentile_ci(ba - bb, level)
        est.append(ka)
        width.append(hi - lo)
        cover.append(lo <= true_a <= hi)
        reject.append(not (dlo <= 0 <= dhi))
    k = len(est)
    return {
        "n_cases": design.n_cases,
        "n_clusters": len(design.cluster_sizes),
        "n_observers": design.n_observers,
        "prevalence": list(design.prevalence),
        "tau": tau,
        "scheme": scheme,
        "kappa_a_target": kappa_a,
        "kappa_b_target": kappa_b,
        "kappa_a_population": true_a,
        "kappa_b_population": true_b,
        "n_sim_used": k,
        "n_sim_undefined": undefined,
        "mean_estimate_a": float(np.mean(est)) if k else float("nan"),
        "mean_ci_width_a": float(np.nanmean(width)) if k else float("nan"),
        "coverage_a": float(np.mean(cover)) if k else float("nan"),
        "reject_rate": float(np.mean(reject)) if k else float("nan"),
        "n_boot": n_boot,
        "level": level,
        "seed": seed,
    }
