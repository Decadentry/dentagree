"""Chance-corrected agreement coefficients for categorical ratings.

All coefficients are computed from *case-level sufficient statistics* with optional
case weights.  Case weights make bootstrap resampling a matrix product (a resampled
data set is the same cases with integer weights), so the same code serves point
estimates and cluster bootstrap distributions.

Conventions
-----------
* Categories are coded ``0 .. q-1``.  Missing ratings are ``-1``.
* Agreement weights ``W`` are ``q x q`` with ``W[k, k] = 1`` (identity = unweighted).
* Formulas follow Cohen (1960, 1968), Fleiss (1971), Gwet (2008, 2014) and
  Krippendorff (2004/2011); see the technical note for references.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "weight_matrix",
    "pair_table",
    "cohen_kappa",
    "gwet_ac_pair",
    "pabak",
    "percent_agreement",
    "category_counts",
    "fleiss_kappa",
    "gwet_ac",
    "krippendorff_alpha",
    "prevalence_bias_index",
]


def weight_matrix(q: int, kind: str | None = None) -> np.ndarray:
    """Agreement weight matrix.

    Parameters
    ----------
    q:
        Number of categories (>= 2).
    kind:
        ``None``/``"identity"`` (unweighted), ``"linear"`` or ``"quadratic"``.
    """
    if q < 2:
        raise ValueError("need at least 2 categories")
    k = np.arange(q)
    d = np.abs(k[:, None] - k[None, :]) / (q - 1)
    if kind in (None, "identity", "none", "unweighted"):
        return np.eye(q)
    if kind == "linear":
        return 1.0 - d
    if kind == "quadratic":
        return 1.0 - d**2
    raise ValueError(f"unknown weights {kind!r}; use None, 'linear' or 'quadratic'")


def _as_weights(n: int, w: np.ndarray | None) -> np.ndarray:
    if w is None:
        return np.ones((1, n))
    w = np.asarray(w, dtype=float)
    if w.ndim == 1:
        w = w[None, :]
    if w.shape[1] != n:
        raise ValueError("case weights do not match number of cases")
    return w


def pair_table(a: np.ndarray, b: np.ndarray, q: int, case_weights: np.ndarray | None = None) -> np.ndarray:
    """Weighted ``q x q`` contingency table(s) for two raters.

    Cases where either rating is missing (``-1``) are dropped.  Returns shape
    ``(B, q, q)`` where ``B`` is the number of rows of ``case_weights`` (1 if None).
    """
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    if a.shape != b.shape:
        raise ValueError("raters must rate the same cases")
    if a.size and (a.max() >= q or b.max() >= q):
        raise ValueError("rating code >= number of categories")
    ok = (a >= 0) & (b >= 0)
    w = _as_weights(a.size, case_weights)[:, ok]
    onehot = np.zeros((ok.sum(), q * q))
    onehot[np.arange(ok.sum()), a[ok] * q + b[ok]] = 1.0
    return (w @ onehot).reshape(-1, q, q)


def _pair_parts(tables: np.ndarray, W: np.ndarray):
    n = tables.sum(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        p = tables / n[:, None, None]
    po = np.einsum("bkl,kl->b", p, W)
    pa_row = p.sum(axis=2)
    pa_col = p.sum(axis=1)
    return n, p, po, pa_row, pa_col


def _ratio(po: np.ndarray, pe: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (po - pe) / (1.0 - pe)
    # perfect expected agreement (single category used by both raters): undefined
    out = np.where(np.isclose(pe, 1.0), np.nan, out)
    return out


def _squeeze(x: np.ndarray, case_weights) -> np.ndarray | float:
    if case_weights is None or np.asarray(case_weights).ndim == 1:
        return float(x[0])
    return x


def cohen_kappa(a, b, q: int, weights: str | None = None, case_weights=None):
    """Cohen's kappa (weighted if ``weights`` is given) for two raters."""
    W = weight_matrix(q, weights)
    t = pair_table(a, b, q, case_weights)
    _, _, po, r, c = _pair_parts(t, W)
    pe = np.einsum("bk,bl,kl->b", r, c, W)
    return _squeeze(_ratio(po, pe), case_weights)


def gwet_ac_pair(a, b, q: int, weights: str | None = None, case_weights=None):
    """Gwet's AC1 (unweighted) / AC2 (weighted) for two raters."""
    W = weight_matrix(q, weights)
    t = pair_table(a, b, q, case_weights)
    _, _, po, r, c = _pair_parts(t, W)
    pi = (r + c) / 2.0
    pe = W.sum() / (q * (q - 1)) * (pi * (1 - pi)).sum(axis=1)
    return _squeeze(_ratio(po, pe), case_weights)


def percent_agreement(a, b, q: int, weights: str | None = None, case_weights=None):
    """Observed (weighted) proportion of agreement for two raters."""
    W = weight_matrix(q, weights)
    t = pair_table(a, b, q, case_weights)
    _, _, po, _, _ = _pair_parts(t, W)
    return _squeeze(po, case_weights)


def pabak(a, b, q: int, case_weights=None):
    """Prevalence- and bias-adjusted kappa, ``(q*po - 1)/(q - 1)`` (Byrt et al. 1993 for q=2)."""
    po = np.atleast_1d(percent_agreement(a, b, q, None, case_weights))
    out = (q * po - 1.0) / (q - 1.0)
    return _squeeze(out, case_weights)


def prevalence_bias_index(a, b) -> dict:
    """Prevalence index and bias index of a binary 2x2 table (Byrt, Bishop & Carlin 1993).

    With category 1 = "yes": PI = (both yes - both no)/N and BI = (A yes & B no - A no & B yes)/N.
    """
    t = pair_table(a, b, 2)[0]
    n = t.sum()
    if n == 0:
        return {"prevalence_index": float("nan"), "bias_index": float("nan")}
    return {
        "prevalence_index": float((t[1, 1] - t[0, 0]) / n),
        "bias_index": float((t[1, 0] - t[0, 1]) / n),
    }


# ----------------------------------------------------------------------------- multi-rater


def category_counts(ratings: np.ndarray, q: int) -> np.ndarray:
    """``n x q`` matrix: number of raters assigning each case to each category.

    ``ratings`` is ``n_cases x n_raters`` with ``-1`` for missing.
    """
    R = np.asarray(ratings, dtype=int)
    if R.ndim != 2:
        raise ValueError("ratings must be cases x raters")
    if R.size and R.max() >= q:
        raise ValueError("rating code >= number of categories")
    counts = np.zeros((R.shape[0], q))
    for k in range(q):
        counts[:, k] = (R == k).sum(axis=1)
    return counts


def _multi_parts(counts: np.ndarray, W: np.ndarray, case_weights):
    counts = np.asarray(counts, dtype=float)
    n_case = counts.shape[0]
    w = _as_weights(n_case, case_weights)
    ri = counts.sum(axis=1)
    star = counts @ W.T  # r*_ik = sum_l w_kl r_il
    use = ri >= 2
    with np.errstate(invalid="ignore", divide="ignore"):
        pa_i = np.where(use, (counts * (star - 1)).sum(axis=1) / (ri * (ri - 1)), 0.0)
        pi_ik = np.where(ri[:, None] > 0, counts / ri[:, None], 0.0)
        pa = (w @ pa_i) / (w @ use.astype(float))
        pi = (w @ pi_ik) / (w @ (ri > 0).astype(float))[:, None]
    return pa, pi


def fleiss_kappa(ratings: np.ndarray, q: int, weights: str | None = None, case_weights=None):
    """Fleiss' kappa (generalised, Gwet 2014 notation) for any number of raters.

    Allows missing ratings (``-1``); cases rated by fewer than two raters do not
    contribute to observed agreement.  Weighted version as in Gwet (2014).
    """
    W = weight_matrix(q, weights)
    pa, pi = _multi_parts(category_counts(ratings, q), W, case_weights)
    pe = np.einsum("bk,bl,kl->b", pi, pi, W)
    return _squeeze(_ratio(pa, pe), case_weights)


def gwet_ac(ratings: np.ndarray, q: int, weights: str | None = None, case_weights=None):
    """Gwet's AC1 (unweighted) / AC2 (weighted) for any number of raters."""
    W = weight_matrix(q, weights)
    pa, pi = _multi_parts(category_counts(ratings, q), W, case_weights)
    pe = W.sum() / (q * (q - 1)) * (pi * (1 - pi)).sum(axis=1)
    return _squeeze(_ratio(pa, pe), case_weights)


def _alpha_delta(q: int, level: str, marg: np.ndarray | None = None) -> np.ndarray:
    k = np.arange(q, dtype=float)
    if level == "nominal":
        return 1.0 - np.eye(q)
    if level == "interval":
        return (k[:, None] - k[None, :]) ** 2
    if level == "ordinal":
        if marg is None:
            raise ValueError("ordinal alpha needs marginal totals")
        d = np.zeros((q, q))
        cum = np.concatenate([[0.0], np.cumsum(marg)])
        for c in range(q):
            for kk in range(q):
                lo, hi = min(c, kk), max(c, kk)
                s = cum[hi + 1] - cum[lo] - (marg[c] + marg[kk]) / 2.0
                d[c, kk] = s**2
        return d
    raise ValueError("level must be 'nominal', 'ordinal' or 'interval'")


def krippendorff_alpha(ratings: np.ndarray, q: int, level: str = "nominal", case_weights=None):
    """Krippendorff's alpha from the coincidence matrix (Krippendorff 2011).

    ``level`` is ``"nominal"``, ``"ordinal"`` or ``"interval"`` (interval treats the
    category codes 0..q-1 as equally spaced values).
    """
    counts = category_counts(ratings, q)
    w = _as_weights(counts.shape[0], case_weights)
    mu = counts.sum(axis=1)
    use = mu >= 2
    out = np.empty(w.shape[0])
    # per-case coincidence contributions: n_ck = sum_u (n_uc n_uk - [c==k] n_uc)/(m_u - 1)
    C_case = np.zeros((counts.shape[0], q, q))
    nu = counts[use]
    C_case[use] = (nu[:, :, None] * nu[:, None, :] - np.einsum("uc,ck->uck", nu, np.eye(q))) / (mu[use] - 1)[
        :, None, None
    ]
    for b in range(w.shape[0]):
        C = np.einsum("u,uck->ck", w[b], C_case)
        nc = C.sum(axis=1)
        n = nc.sum()
        if n <= 1:
            out[b] = np.nan
            continue
        delta = _alpha_delta(q, level, nc)
        Do = (C * delta).sum() / n
        De = (np.outer(nc, nc) * delta).sum() / (n * (n - 1))
        out[b] = np.nan if De == 0 else 1.0 - Do / De
    return _squeeze(out, case_weights)
