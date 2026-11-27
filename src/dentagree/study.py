"""Observer-agreement analysis of a multi-observer, multi-condition imaging study.

Input is one *long* table, one row per rating::

    case  cluster  observer  condition  session  parameter  rating
    T01   S1       O1        LD-unitA   1        mc_contact  yes

``condition`` can be one column or several (e.g. ``["unit", "protocol"]``); they are
joined into one label.  ``cluster`` is the sampling unit above the case (skull,
patient); use the case id itself if cases are independent.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import coefficients as co
from .bootstrap import percentile_ci, resample_weights, two_sided_p

__all__ = ["ParameterSpec", "Study", "METRICS", "holm"]

METRICS = ("kappa", "fleiss", "ac", "alpha", "agreement")


@dataclass
class ParameterSpec:
    """How one rated parameter is scored.

    ``scale`` is ``"nominal"`` or ``"ordinal"``; ``categories`` fixes the category
    order (required for ordinal scales to be meaningful); ``weights`` is ``None``,
    ``"linear"`` or ``"quadratic"`` (default: None for nominal, linear for ordinal).
    """

    scale: str = "nominal"
    categories: list | None = None
    weights: str | None = field(default="auto")

    def resolved_weights(self) -> str | None:
        if self.weights == "auto":
            return None if self.scale == "nominal" else "linear"
        return self.weights


def label(x) -> str:
    """Canonical string label: 2.0 -> "2", 2 -> "2", "a" -> "a"."""
    if isinstance(x, (float, np.floating)) and float(x).is_integer():
        return str(int(x))
    return str(x)


def natural_sort(labels) -> list[str]:
    """Sort labels numerically when all are numbers, otherwise as text."""
    labels = list(labels)
    try:
        return sorted(labels, key=lambda v: float(v))
    except (TypeError, ValueError):
        return sorted(labels, key=str)


def holm(pvalues) -> np.ndarray:
    """Holm (1979) step-down adjusted p-values (NaNs are kept and ignored)."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if ok.size == 0:
        return out
    order = ok[np.argsort(p[ok])]
    m = order.size
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[j]))
        out[j] = running
    return out


def _statistic(metric: str, R: np.ndarray, q: int, weights, level: str, cw):
    """Agreement statistic for a cases x raters code matrix (vectorised over cw rows)."""
    if metric == "fleiss":
        return co.fleiss_kappa(R, q, weights, cw)
    if metric == "ac":
        return co.gwet_ac(R, q, weights, cw)
    if metric == "alpha":
        return co.krippendorff_alpha(R, q, level, cw)
    if metric in ("kappa", "agreement"):
        fn = co.cohen_kappa if metric == "kappa" else co.percent_agreement
        vals = [
            np.atleast_1d(fn(R[:, i], R[:, j], q, weights, cw)) for i, j in itertools.combinations(range(R.shape[1]), 2)
        ]
        if not vals:
            return np.full(1 if cw is None or np.ndim(cw) == 1 else np.shape(cw)[0], np.nan)
        with np.errstate(all="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                m = np.nanmean(np.vstack(vals), axis=0)
        return m
    raise ValueError(f"metric must be one of {METRICS}")


class Study:
    """Container for a long-format agreement study with analysis methods."""

    def __init__(
        self,
        data: pd.DataFrame,
        *,
        case: str = "case",
        cluster: str | None = "cluster",
        observer: str = "observer",
        rating: str = "rating",
        parameter: str | None = "parameter",
        condition: str | list[str] | None = "condition",
        session: str | None = "session",
        specs: dict[str, ParameterSpec] | None = None,
    ) -> None:
        df = data.copy()
        need = [case, observer, rating]
        for c in need:
            if c not in df.columns:
                raise KeyError(f"column {c!r} not found")
        out = pd.DataFrame({"case": df[case].astype(str), "observer": df[observer].astype(str)})
        if cluster and cluster not in df.columns:
            raise KeyError(f"column {cluster!r} not found (use cluster=None for independent cases)")
        if cluster:
            if df[cluster].isna().any():
                raise ValueError(f"column {cluster!r} has missing values; every case needs a cluster label")
            out["cluster"] = df[cluster].map(label)
        else:
            out["cluster"] = out["case"]
        out["parameter"] = df[parameter].astype(str) if parameter else "rating"
        if condition is None:
            out["condition"] = "all"
        else:
            cols = [condition] if isinstance(condition, str) else list(condition)
            for c in cols:
                if c not in df.columns:
                    raise KeyError(f"column {c!r} not found")
            out["condition"] = df[cols].astype(str).agg("/".join, axis=1)
        out["session"] = df[session].map(label) if session and session in df.columns else "1"
        out["rating"] = df[rating]
        out = out.dropna(subset=["rating"])
        out["rating"] = out["rating"].map(label)
        if out.empty:
            raise ValueError("no non-missing ratings")
        # one cluster per case
        bad = out.groupby("case")["cluster"].nunique()
        if (bad > 1).any():
            raise ValueError(f"case(s) in more than one cluster: {list(bad[bad > 1].index)[:5]}")
        dup = out.duplicated(["case", "observer", "parameter", "condition", "session"])
        if dup.any():
            raise ValueError(f"{int(dup.sum())} duplicate ratings (same case/observer/parameter/condition/session)")
        self.data = out
        self.specs: dict[str, ParameterSpec] = {}
        for p in out["parameter"].unique():
            spec = (specs or {}).get(p, ParameterSpec())
            if spec.scale not in ("nominal", "ordinal"):
                raise ValueError(f"scale for {p!r} must be 'nominal' or 'ordinal'")
            if spec.scale == "nominal" and spec.weights not in ("auto", None, "none", "identity"):
                raise ValueError(f"parameter {p!r} is nominal: weights {spec.weights!r} need an ordinal scale")
            cats = spec.categories
            if cats is None:
                observed = out.loc[out.parameter == p, "rating"].unique()
                cats = natural_sort(observed)
                if spec.scale == "ordinal":
                    try:
                        [float(c) for c in cats]
                    except ValueError:
                        raise ValueError(
                            f"ordinal parameter {p!r}: give the category order (labels are not numbers)"
                        ) from None
            cats = [label(c) for c in cats]
            if len(set(cats)) != len(cats):
                raise ValueError(f"parameter {p!r}: duplicate categories")
            unknown = set(out.loc[out.parameter == p, "rating"]) - set(cats)
            if unknown:
                raise ValueError(f"parameter {p!r}: ratings not in categories: {sorted(map(str, unknown))[:5]}")
            if len(cats) < 2:
                cats = cats + ["__other__"]
            self.specs[p] = ParameterSpec(spec.scale, cats, spec.weights)
        cases = out[["case", "cluster"]].drop_duplicates().sort_values("case")
        self.cases = cases["case"].to_numpy()
        self.clusters = cases["cluster"].to_numpy()
        self._case_index = {c: i for i, c in enumerate(self.cases)}

    # ------------------------------------------------------------------ helpers
    @property
    def parameters(self) -> list[str]:
        return list(self.specs)

    @property
    def conditions(self) -> list[str]:
        return natural_sort(self.data["condition"].unique())

    @property
    def sessions(self) -> list[str]:
        return natural_sort(self.data["session"].unique())

    def first_session(self) -> str:
        return self.sessions[0]

    def matrix(self, parameter: str, condition: str, session: str | None = None, observers=None) -> tuple:
        """Code matrix (all cases x observers, -1 = missing) for one parameter/condition/session."""
        spec = self.specs[parameter]
        session = self.first_session() if session is None else session
        d = self.data[
            (self.data.parameter == parameter) & (self.data.condition == condition) & (self.data.session == session)
        ]
        obs = sorted(d["observer"].unique()) if observers is None else list(observers)
        code = {c: i for i, c in enumerate(spec.categories)}
        R = np.full((self.cases.size, len(obs)), -1, dtype=int)
        oi = {o: j for j, o in enumerate(obs)}
        for c, o, r in zip(d["case"], d["observer"], d["rating"], strict=True):
            if o in oi:
                R[self._case_index[c], oi[o]] = code[r]
        return R, obs

    def _level(self, parameter: str) -> str:
        return "nominal" if self.specs[parameter].scale == "nominal" else "ordinal"

    def weights_for(self, n_boot: int, seed: int | None, scheme: str) -> np.ndarray:
        return resample_weights(self.clusters, n_boot, seed, scheme)

    # ------------------------------------------------------------------ analyses
    def inter(self, n_boot: int = 2000, seed: int | None = 2026, scheme: str = "two-stage", level: float = 0.95):
        """Inter-observer agreement per parameter and condition (first session only)."""
        W = self.weights_for(n_boot, seed, scheme) if n_boot else None
        rows = []
        for p in self.parameters:
            spec = self.specs[p]
            q = len(spec.categories)
            wts = spec.resolved_weights()
            lvl = self._level(p)
            for cond in self.conditions:
                R, obs = self.matrix(p, cond)
                rated = (R >= 0).sum(axis=1) >= 2
                if len(obs) < 2 or not rated.any():
                    continue
                row = {
                    "parameter": p,
                    "condition": cond,
                    "weights": wts or "none",
                    "n_cases": int(rated.sum()),
                    "n_clusters": int(np.unique(self.clusters[rated]).size),
                    "n_observers": len(obs),
                }
                pk = [co.cohen_kappa(R[:, i], R[:, j], q, wts) for i, j in itertools.combinations(range(len(obs)), 2)]
                row["kappa_pair_min"] = float(np.nanmin(pk)) if np.isfinite(pk).any() else np.nan
                row["kappa_pair_max"] = float(np.nanmax(pk)) if np.isfinite(pk).any() else np.nan
                for m in METRICS:
                    est = float(np.atleast_1d(_statistic(m, R, q, wts, lvl, None))[0])
                    row[m] = est
                    if W is not None:
                        lo, hi = percentile_ci(_statistic(m, R, q, wts, lvl, W), level)
                        row[f"{m}_lo"], row[f"{m}_hi"] = lo, hi
                pab = [co.pabak(R[:, i], R[:, j], q) for i, j in itertools.combinations(range(len(obs)), 2)]
                row["pabak"] = float(np.nanmean(pab)) if np.isfinite(pab).any() else np.nan
                if q == 2:
                    pbs = [
                        co.prevalence_bias_index(R[:, i], R[:, j])
                        for i, j in itertools.combinations(range(len(obs)), 2)
                    ]
                    row["prevalence_index_mean"] = float(np.nanmean([b["prevalence_index"] for b in pbs]))
                    row["bias_index_mean"] = float(np.nanmean([b["bias_index"] for b in pbs]))
                rows.append(row)
        return pd.DataFrame(rows)

    def intra(self, n_boot: int = 2000, seed: int | None = 2026, scheme: str = "two-stage", level: float = 0.95):
        """Intra-observer agreement (session 1 vs each later session) per observer."""
        if len(self.sessions) < 2:
            return pd.DataFrame()
        W = self.weights_for(n_boot, seed, scheme) if n_boot else None
        s0 = self.first_session()
        rows = []
        for p in self.parameters:
            spec = self.specs[p]
            q = len(spec.categories)
            wts = spec.resolved_weights()
            for cond in self.conditions:
                for s in self.sessions[1:]:
                    R1, obs1 = self.matrix(p, cond, s0)
                    R2, obs2 = self.matrix(p, cond, s, observers=obs1)
                    for j, o in enumerate(obs1):
                        a, b = R1[:, j], R2[:, j]
                        n = int(((a >= 0) & (b >= 0)).sum())
                        if n < 2:
                            continue
                        row = {
                            "parameter": p,
                            "condition": cond,
                            "observer": o,
                            "sessions": f"{s0} vs {s}",
                            "n_cases": n,
                        }
                        row["kappa"] = co.cohen_kappa(a, b, q, wts)
                        row["agreement"] = co.percent_agreement(a, b, q, wts)
                        row["ac"] = co.gwet_ac_pair(a, b, q, wts)
                        if W is not None:
                            row["kappa_lo"], row["kappa_hi"] = percentile_ci(co.cohen_kappa(a, b, q, wts, W), level)
                        rows.append(row)
        return pd.DataFrame(rows)

    def compare(
        self,
        parameter: str,
        condition_a: str,
        condition_b: str,
        metric: str = "kappa",
        n_boot: int = 2000,
        seed: int | None = 2026,
        scheme: str = "two-stage",
        level: float = 0.95,
        weights_matrix: np.ndarray | None = None,
    ) -> dict:
        """Paired bootstrap comparison of agreement between two conditions.

        The same resampled cases (clusters) are used for both conditions, so the
        correlation induced by rating the same teeth under both protocols is kept.
        Only observers present in both conditions are used.
        """
        spec = self.specs[parameter]
        q = len(spec.categories)
        wts = spec.resolved_weights()
        lvl = self._level(parameter)
        _, oa = self.matrix(parameter, condition_a)
        _, ob = self.matrix(parameter, condition_b)
        common = sorted(set(oa) & set(ob))
        if len(common) < 2:
            raise ValueError("need at least two observers rating both conditions")
        Ra, _ = self.matrix(parameter, condition_a, observers=common)
        Rb, _ = self.matrix(parameter, condition_b, observers=common)
        both = ((Ra >= 0).sum(axis=1) >= 2) & ((Rb >= 0).sum(axis=1) >= 2)
        Ra, Rb = Ra[both], Rb[both]
        if weights_matrix is None:
            W = resample_weights(self.clusters[both], n_boot, seed, scheme)
        else:
            W = np.asarray(weights_matrix)[:, both]
        ea = float(np.atleast_1d(_statistic(metric, Ra, q, wts, lvl, None))[0])
        eb = float(np.atleast_1d(_statistic(metric, Rb, q, wts, lvl, None))[0])
        da = _statistic(metric, Ra, q, wts, lvl, W)
        db = _statistic(metric, Rb, q, wts, lvl, W)
        d = da - db
        lo, hi = percentile_ci(d, level)
        return {
            "parameter": parameter,
            "metric": metric,
            "condition_a": condition_a,
            "condition_b": condition_b,
            "n_cases": int(both.sum()),
            "n_clusters": int(np.unique(self.clusters[both]).size),
            "observers": len(common),
            "estimate_a": ea,
            "estimate_b": eb,
            "difference": ea - eb,
            "diff_lo": lo,
            "diff_hi": hi,
            "p_boot": two_sided_p(d),
        }

    def compare_all(
        self,
        metric: str = "kappa",
        reference: str | None = None,
        n_boot: int = 2000,
        seed: int | None = 2026,
        scheme: str = "two-stage",
        level: float = 0.95,
    ) -> pd.DataFrame:
        """All condition contrasts (or each vs ``reference``) per parameter, Holm-adjusted per parameter."""
        conds = self.conditions
        if reference is not None and reference not in conds:
            raise ValueError(f"reference {reference!r} not among conditions {conds}")
        pairs = (
            [(reference, c) for c in conds if c != reference]
            if reference is not None
            else list(itertools.combinations(conds, 2))
        )
        W = resample_weights(self.clusters, n_boot, seed, scheme)
        rows = []
        for p in self.parameters:
            block = []
            for a, b in pairs:
                try:
                    block.append(self.compare(p, a, b, metric, level=level, weights_matrix=W))
                except ValueError:
                    continue
            adj = holm([r["p_boot"] for r in block])
            for r, pa in zip(block, adj, strict=True):
                r["p_holm"] = float(pa)
            rows.extend(block)
        return pd.DataFrame(rows)
