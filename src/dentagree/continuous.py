"""Agreement for continuous measurements: ICC and Bland-Altman limits of agreement."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

__all__ = ["ICCResult", "icc", "BlandAltman", "bland_altman"]


@dataclass(frozen=True)
class ICCResult:
    """One ICC form (McGraw & Wong 1996 naming, Shrout & Fleiss equivalents in ``sf``)."""

    form: str
    sf: str
    value: float
    ci_low: float
    ci_high: float
    n_cases: int
    n_raters: int

    def as_dict(self) -> dict:
        return asdict(self)


def _mean_squares(Y: np.ndarray):
    n, k = Y.shape
    g = Y.mean()
    ssr = k * ((Y.mean(axis=1) - g) ** 2).sum()
    ssc = n * ((Y.mean(axis=0) - g) ** 2).sum()
    sst = ((Y - g) ** 2).sum()
    sse = sst - ssr - ssc
    msr = ssr / (n - 1)
    msc = ssc / (k - 1)
    mse = sse / ((n - 1) * (k - 1))
    msw = (sst - ssr) / (n * (k - 1))
    return msr, msc, mse, msw


def icc(Y, alpha: float = 0.05) -> list[ICCResult]:
    """All six ICC forms for an ``n_cases x n_raters`` matrix without missing values.

    Forms: one-way random single/average (ICC(1)/ICC(1,k)), two-way random absolute
    agreement single/average (ICC(A,1)/ICC(A,k); Shrout-Fleiss ICC(2,1)/ICC(2,k)) and
    two-way consistency single/average (ICC(C,1)/ICC(C,k); Shrout-Fleiss ICC(3,1)/ICC(3,k)).
    F-based confidence intervals follow McGraw & Wong (1996).
    """
    Y = np.asarray(Y, dtype=float)
    if Y.ndim != 2 or Y.shape[0] < 2 or Y.shape[1] < 2:
        raise ValueError("need a cases x raters matrix with >= 2 cases and >= 2 raters")
    if np.isnan(Y).any():
        raise ValueError("ICC needs complete data (drop cases with missing ratings first)")
    n, k = Y.shape
    msr, msc, mse, msw = _mean_squares(Y)
    q = 1 - alpha / 2
    out: list[ICCResult] = []

    # one-way
    icc1 = (msr - msw) / (msr + (k - 1) * msw)
    f1 = msr / msw
    fl = f1 / stats.f.ppf(q, n - 1, n * (k - 1))
    fu = f1 * stats.f.ppf(q, n * (k - 1), n - 1)
    out.append(ICCResult("ICC(1)", "ICC(1,1)", icc1, (fl - 1) / (fl + k - 1), (fu - 1) / (fu + k - 1), n, k))
    out.append(ICCResult("ICC(1,k)", "ICC(1,k)", (msr - msw) / msr, 1 - 1 / fl, 1 - 1 / fu, n, k))

    # two-way random, absolute agreement
    icc2 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    fj = msc / mse
    vn = (k - 1) * (n - 1) * (k * icc2 * fj + n * (1 + (k - 1) * icc2) - k * icc2) ** 2
    vd = (n - 1) * k**2 * icc2**2 * fj**2 + (n * (1 + (k - 1) * icc2) - k * icc2) ** 2
    v = vn / vd
    f2u = stats.f.ppf(q, n - 1, v)
    f2l = stats.f.ppf(q, v, n - 1)
    l2 = n * (msr - f2u * mse) / (f2u * (k * msc + (k * n - k - n) * mse) + n * msr)
    u2 = n * (f2l * msr - mse) / (k * msc + (k * n - k - n) * mse + n * f2l * msr)
    out.append(ICCResult("ICC(A,1)", "ICC(2,1)", icc2, l2, u2, n, k))
    icc2k = (msr - mse) / (msr + (msc - mse) / n)
    out.append(ICCResult("ICC(A,k)", "ICC(2,k)", icc2k, l2 * k / (1 + l2 * (k - 1)), u2 * k / (1 + u2 * (k - 1)), n, k))

    # two-way, consistency
    icc3 = (msr - mse) / (msr + (k - 1) * mse)
    f3 = msr / mse
    f3l = f3 / stats.f.ppf(q, n - 1, (n - 1) * (k - 1))
    f3u = f3 * stats.f.ppf(q, (n - 1) * (k - 1), n - 1)
    out.append(ICCResult("ICC(C,1)", "ICC(3,1)", icc3, (f3l - 1) / (f3l + k - 1), (f3u - 1) / (f3u + k - 1), n, k))
    out.append(ICCResult("ICC(C,k)", "ICC(3,k)", (msr - mse) / msr, 1 - 1 / f3l, 1 - 1 / f3u, n, k))
    return out


@dataclass(frozen=True)
class BlandAltman:
    """Bland-Altman summary for paired measurements (method/rater A minus B)."""

    n: int
    bias: float
    sd: float
    loa_low: float
    loa_high: float
    bias_ci: tuple[float, float]
    loa_low_ci: tuple[float, float]
    loa_high_ci: tuple[float, float]

    def as_dict(self) -> dict:
        return asdict(self)


def bland_altman(a, b, alpha: float = 0.05) -> BlandAltman:
    """Bias and 95% limits of agreement with approximate CIs (Bland & Altman 1999).

    The CI of each limit uses ``SE = sd * sqrt(1/n + z^2 / (2 (n-1)))``.
    Pairs with a missing value are dropped.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("a and b must have the same shape")
    ok = ~(np.isnan(a) | np.isnan(b))
    d = a[ok] - b[ok]
    n = d.size
    if n < 3:
        raise ValueError("need at least 3 complete pairs")
    z = stats.norm.ppf(0.975)
    t = stats.t.ppf(1 - alpha / 2, n - 1)
    bias = d.mean()
    sd = d.std(ddof=1)
    lo, hi = bias - z * sd, bias + z * sd
    se_b = sd / np.sqrt(n)
    se_l = sd * np.sqrt(1 / n + z**2 / (2 * (n - 1)))
    return BlandAltman(
        n=n,
        bias=float(bias),
        sd=float(sd),
        loa_low=float(lo),
        loa_high=float(hi),
        bias_ci=(float(bias - t * se_b), float(bias + t * se_b)),
        loa_low_ci=(float(lo - t * se_l), float(lo + t * se_l)),
        loa_high_ci=(float(hi - t * se_l), float(hi + t * se_l)),
    )
