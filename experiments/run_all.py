"""Reproduce every number in results/ and every figure in docs/figures/.

Usage:  python experiments/run_all.py [--quick]

CPU only; about 5 minutes on 2 cores without --quick.  All randomness is seeded.
Reference packages for the cross-check (pip install -e ".[crosscheck]" and, optionally,
irrCAC, installed with `pip install --no-deps irrCAC`) are used when installed and reported as skipped otherwise.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

import dentagree
from dentagree import coefficients as co
from dentagree.continuous import icc
from dentagree.simulate import Design, cluster_sizes, precision_power
from dentagree.study import Study
from dentagree.synthetic import DEMO_SPECS, demo_study_data

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "docs" / "figures"


def dump(name: str, obj) -> None:
    RES.mkdir(exist_ok=True)
    (RES / name).write_text(json.dumps(obj, indent=2, default=float) + "\n")
    print("wrote", name)


def rand_ratings(rng, n, k, q, miss=0.0):
    truth = rng.integers(0, q, n)
    acc = rng.uniform(0.3, 0.95)
    R = np.where(rng.random((n, k)) < acc, truth[:, None], rng.integers(0, q, (n, k)))
    if miss:
        R = np.where(rng.random((n, k)) < miss, -1, R)
    return R


# ----------------------------------------------------------------------------- 1. cross-check
def crosscheck(n_sets: int) -> dict:
    rng = np.random.default_rng(11)
    out: dict = {"n_datasets_per_check": n_sets, "checks": {}}

    def record(name, diffs, ref):
        d = np.asarray([x for x in diffs if np.isfinite(x)])
        out["checks"][name] = {
            "reference": ref,
            "n_compared": int(d.size),
            "max_abs_diff": float(d.max()) if d.size else None,
        }

    try:
        from sklearn.metrics import cohen_kappa_score

        for wt in (None, "linear", "quadratic"):
            diffs = []
            for _ in range(n_sets):
                q = int(rng.integers(2, 6))
                R = rand_ratings(rng, int(rng.integers(10, 80)), 2, q)
                ref = cohen_kappa_score(R[:, 0], R[:, 1], weights=wt, labels=list(range(q)))
                diffs.append(abs(co.cohen_kappa(R[:, 0], R[:, 1], q, wt) - ref))
            record(f"cohen_kappa_{wt or 'unweighted'}", diffs, "scikit-learn cohen_kappa_score")
    except ImportError:
        out["checks"]["cohen_kappa"] = "skipped (scikit-learn not installed)"

    try:
        from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa

        diffs = []
        for _ in range(n_sets):
            q = int(rng.integers(2, 6))
            R = rand_ratings(rng, int(rng.integers(10, 80)), int(rng.integers(3, 7)), q)
            t, _ = aggregate_raters(R, n_cat=q)
            diffs.append(abs(co.fleiss_kappa(R, q) - fleiss_kappa(t, method="fleiss")))
        record("fleiss_kappa_complete", diffs, "statsmodels fleiss_kappa")
    except ImportError:
        out["checks"]["fleiss_kappa"] = "skipped (statsmodels not installed)"

    try:
        import krippendorff

        for level in ("nominal", "ordinal", "interval"):
            diffs = []
            for _ in range(n_sets):
                q = int(rng.integers(2, 6))
                R = rand_ratings(rng, int(rng.integers(10, 80)), int(rng.integers(2, 6)), q, miss=0.15)
                data = np.where(R < 0, np.nan, R).T.astype(float)
                try:
                    ref = krippendorff.alpha(
                        reliability_data=data, level_of_measurement=level, value_domain=list(range(q))
                    )
                except Exception:  # noqa: BLE001 - degenerate random set
                    continue
                diffs.append(abs(co.krippendorff_alpha(R, q, level) - ref))
            record(f"krippendorff_alpha_{level}_with_missing", diffs, "krippendorff package")
    except ImportError:
        out["checks"]["krippendorff_alpha"] = "skipped (krippendorff not installed)"

    try:
        import pingouin as pg

        diffs, cidiffs = [], []
        for _ in range(n_sets):
            n, k = int(rng.integers(8, 60)), int(rng.integers(2, 6))
            t = rng.normal(0, rng.uniform(0.5, 3), n)
            Y = t[:, None] + rng.normal(0, 1, (n, k)) + rng.normal(0, 0.5, k)
            long = pd.DataFrame({"t": np.repeat(np.arange(n), k), "r": np.tile(np.arange(k), n), "y": Y.ravel()})
            ref = pg.intraclass_corr(long, targets="t", raters="r", ratings="y").set_index("Type")
            ci_col = "CI95%" if "CI95%" in ref.columns else "CI95"
            old = {
                "ICC(1,1)": "ICC1",
                "ICC(2,1)": "ICC2",
                "ICC(3,1)": "ICC3",
                "ICC(1,k)": "ICC1k",
                "ICC(2,k)": "ICC2k",
                "ICC(3,k)": "ICC3k",
            }
            for r in icc(Y):
                name = "ICC(1,1)" if r.form == "ICC(1)" else r.form
                key = name if name in ref.index else old[r.sf]
                diffs.append(abs(r.value - ref.loc[key, "ICC"]))
                lo, hi = ref.loc[key, ci_col]
                cidiffs += [abs(r.ci_low - lo), abs(r.ci_high - hi)]
        record("icc_all_six_forms", diffs, "pingouin intraclass_corr")
        record("icc_ci_bounds (pingouin rounds to 2 dp)", cidiffs, "pingouin intraclass_corr")
    except ImportError:
        out["checks"]["icc"] = "skipped (pingouin not installed)"

    try:
        from irrCAC.raw import CAC

        res = {
            k: []
            for k in (
                "gwet_ac1",
                "gwet_ac2_linear",
                "gwet_ac2_quadratic",
                "fleiss_with_missing",
                "fleiss_weighted_quadratic",
                "krippendorff_nominal",
            )
        }
        for _ in range(n_sets):
            q = int(rng.integers(2, 6))
            R = rand_ratings(rng, int(rng.integers(10, 60)), int(rng.integers(2, 6)), q, miss=0.1)
            df = pd.DataFrame(np.where(R < 0, np.nan, R).astype(float))
            cats = list(range(q))
            try:
                c0 = CAC(df, categories=cats)
                res["gwet_ac1"].append(abs(co.gwet_ac(R, q) - c0.gwet()["est"]["coefficient_value"]))
                res["fleiss_with_missing"].append(abs(co.fleiss_kappa(R, q) - c0.fleiss()["est"]["coefficient_value"]))
                res["krippendorff_nominal"].append(
                    abs(co.krippendorff_alpha(R, q) - c0.krippendorff()["est"]["coefficient_value"])
                )
                for wt in ("linear", "quadratic"):
                    c = CAC(df, weights=wt, categories=cats)
                    res[f"gwet_ac2_{wt}"].append(abs(co.gwet_ac(R, q, wt) - c.gwet()["est"]["coefficient_value"]))
                    if wt == "quadratic":
                        res["fleiss_weighted_quadratic"].append(
                            abs(co.fleiss_kappa(R, q, wt) - c.fleiss()["est"]["coefficient_value"])
                        )
            except Exception:  # noqa: BLE001 - degenerate random set
                continue
        for k, v in res.items():
            record(k + " (irrCAC rounds to 5 dp)", v, "irrCAC 0.4 (Gwet's package, Python port)")
    except ImportError:
        out["checks"]["irrCAC"] = "skipped (irrCAC not installed)"
    return out


# ----------------------------------------------------------------------------- 2. kappa paradox
def paradox() -> dict:
    rows = []
    n = 100
    for p_yes in (0.5, 0.3, 0.2, 0.1, 0.05):
        # both raters agree on 90 cases; 10 disagreements split evenly; agreed 'yes' cases = n*p_yes - 5
        yes_yes = max(0, round(n * p_yes) - 5)
        no_no = 90 - yes_yes
        a = np.array([1] * yes_yes + [0] * no_no + [1] * 5 + [0] * 5)
        b = np.array([1] * yes_yes + [0] * no_no + [0] * 5 + [1] * 5)
        rows.append(
            {
                "prevalence_yes": float((a.mean() + b.mean()) / 2),
                "table": [[int(no_no), 5], [5, int(yes_yes)]],
                "agreement": float(co.percent_agreement(a, b, 2)),
                "cohen_kappa": float(co.cohen_kappa(a, b, 2)),
                "gwet_ac1": float(co.gwet_ac_pair(a, b, 2)),
                "pabak": float(co.pabak(a, b, 2)),
                "krippendorff_alpha": float(co.krippendorff_alpha(np.column_stack([a, b]), 2)),
                **co.prevalence_bias_index(a, b),
            }
        )
    return {"n_cases": n, "note": "Same 90% observed agreement, decreasing prevalence of 'yes'.", "rows": rows}


# ----------------------------------------------------------------------------- 3. coverage
def coverage(n_sim: int, n_boot: int) -> dict:
    rows = []
    # (cases, clusters, observers, prevalence, kappa, tau)
    configs = [
        (25, 9, 2, (0.7, 0.3), 0.6, 0.0),
        (25, 9, 2, (0.7, 0.3), 0.6, 0.2),
        (100, 36, 2, (0.7, 0.3), 0.6, 0.0),
        (100, 36, 2, (0.7, 0.3), 0.6, 0.2),
        (25, 9, 4, (0.7, 0.3), 0.8, 0.1),
    ]
    for n_cases, n_cl, k_obs, prev, kap, tau in configs:
        d = Design(cluster_sizes(n_cases, n_cl), k_obs, prev)
        for scheme in ("case", "cluster", "two-stage"):
            r = precision_power(d, kap, kap, tau=tau, n_sim=n_sim, n_boot=n_boot, scheme=scheme, seed=101)
            keep = (
                "n_cases",
                "n_clusters",
                "n_observers",
                "prevalence",
                "tau",
                "scheme",
                "kappa_a_population",
                "mean_estimate_a",
                "mean_ci_width_a",
                "coverage_a",
                "reject_rate",
                "n_sim_used",
                "n_sim_undefined",
            )
            rows.append({k: r[k] for k in keep})
            print("coverage", n_cases, k_obs, kap, tau, scheme, round(r["coverage_a"], 3), round(r["reject_rate"], 3))
    mcse = float(np.sqrt(0.95 * 0.05 / n_sim))
    return {
        "n_boot": n_boot,
        "n_sim": n_sim,
        "monte_carlo_se_at_0.95": mcse,
        "rows": rows,
        "note": "reject_rate is the type I error of the paired condition test (both conditions have equal kappa).",
    }


# ----------------------------------------------------------------------------- 4. design power
def design_power(n_sim: int, n_boot: int) -> dict:
    rows = []
    for n_cases, n_cl in ((25, 9), (50, 18), (100, 36)):
        for k_obs in (2, 4):
            for prev in ((0.7, 0.3), (0.9, 0.1)):
                d = Design(cluster_sizes(n_cases, n_cl), k_obs, prev)
                for kb in (0.8, 0.7, 0.6, 0.5, 0.4):
                    r = precision_power(d, 0.8, kb, tau=0.1, n_sim=n_sim, n_boot=n_boot, scheme="two-stage", seed=202)
                    rows.append(
                        {
                            k: r[k]
                            for k in (
                                "n_cases",
                                "n_clusters",
                                "n_observers",
                                "prevalence",
                                "kappa_a_target",
                                "kappa_b_target",
                                "kappa_a_population",
                                "kappa_b_population",
                                "mean_ci_width_a",
                                "coverage_a",
                                "reject_rate",
                                "n_sim_used",
                                "n_sim_undefined",
                            )
                        }
                    )
                print("power", n_cases, k_obs, prev, kb, round(r["reject_rate"], 3))
    return {"tau": 0.1, "scheme": "two-stage", "n_boot": n_boot, "level": 0.95, "rows": rows}


# ----------------------------------------------------------------------------- 5. demo
def demo(n_boot: int) -> dict:
    df = demo_study_data(seed=2026)
    st = Study(df, case="tooth", cluster="skull", condition=["unit", "protocol"], specs=DEMO_SPECS)
    inter = st.inter(n_boot=n_boot, seed=2026)
    comp = st.compare_all(reference="A/HD", n_boot=n_boot, seed=2026)
    inter.to_csv(RES / "demo_inter.csv", index=False)
    comp.to_csv(RES / "demo_compare.csv", index=False)
    return {
        "data": "SYNTHETIC (dentagree.synthetic.demo_study_data seed 2026; no true protocol effect)",
        "n_rows": len(df),
        "kappa_range": [float(inter.kappa.min()), float(inter.kappa.max())],
        "comparisons": len(comp),
        "comparisons_p_holm_below_0.05": int((comp.p_holm < 0.05).sum()),
        "comparisons_p_raw_below_0.05": int((comp.p_boot < 0.05).sum()),
    }


def figures(par: dict, cov: dict, pw: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    # paradox
    rows = par["rows"]
    x = [r["prevalence_yes"] for r in rows]
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for key, lab, ls, mk in (
        ("cohen_kappa", "Cohen kappa", "-", "o"),
        ("gwet_ac1", "Gwet AC1", "--", "s"),
        ("pabak", "PABAK", ":", "^"),
        ("agreement", "% agreement", "-.", "D"),
    ):
        ax.plot(x, [r[key] for r in rows], ls, marker=mk, ms=4, label=lab, color="0.15")
    ax.set_xlabel("prevalence of 'yes'")
    ax.set_ylabel("coefficient")
    ax.set_title("Same 90% agreement, different prevalence", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "kappa_paradox.png", dpi=200)
    plt.close(fig)

    # coverage: one group per design, one marker per bootstrap scheme
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    designs = []
    for r in cov["rows"]:
        key = (r["n_cases"], r["n_clusters"], r["n_observers"], r["tau"], round(r["kappa_a_population"], 2))
        if key not in designs:
            designs.append(key)
    marks = {
        "case": ("o", "0.65", "case bootstrap"),
        "cluster": ("s", "0.35", "cluster (one-stage)"),
        "two-stage": ("D", "0.0", "two-stage (default)"),
    }
    for j, (scheme, (m, col, lab)) in enumerate(marks.items()):
        xs, ys = [], []
        for r in cov["rows"]:
            if r["scheme"] != scheme:
                continue
            key = (r["n_cases"], r["n_clusters"], r["n_observers"], r["tau"], round(r["kappa_a_population"], 2))
            xs.append(designs.index(key) + (j - 1) * 0.18)
            ys.append(r["coverage_a"])
        ax.plot(xs, ys, m, color=col, ms=5, ls="none", label=lab)
    se = cov["monte_carlo_se_at_0.95"]
    ax.axhspan(0.95 - 2 * se, 0.95 + 2 * se, color="0.9", zorder=0)
    ax.axhline(0.95, color="k", lw=0.7, ls="--")
    ax.set_xticks(
        range(len(designs)),
        [f"{n} teeth/{c} skulls\n{k} obs, tau {t}\nkappa {kp}" for n, c, k, t, kp in designs],
        fontsize=6,
    )
    ax.set_ylabel("coverage of nominal 95% CI")
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(FIG / "ci_coverage.png", dpi=200)
    plt.close(fig)

    # power
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
    for ax, prev in zip(axes, ([0.7, 0.3], [0.9, 0.1]), strict=True):
        for (n, k), ls in zip(((25, 2), (25, 4), (50, 4), (100, 4)), ("-", "--", "-.", ":"), strict=True):
            rr = [r for r in pw["rows"] if r["n_cases"] == n and r["n_observers"] == k and r["prevalence"] == prev]
            rr.sort(key=lambda r: -r["kappa_b_target"])
            ax.plot(
                [0.8 - r["kappa_b_target"] for r in rr],
                [r["reject_rate"] for r in rr],
                ls,
                marker="o",
                ms=3,
                color="0.15",
                label=f"{n} cases, {k} obs",
            )
        ax.axhline(0.8, color="0.6", lw=0.6)
        ax.axhline(0.05, color="0.6", lw=0.6)
        ax.set_title(f"prevalence {prev[1]:.0%}", fontsize=9)
        ax.set_xlabel("true kappa difference (0.8 vs 0.8-x)")
    axes[0].set_ylabel("share of studies detecting it")
    axes[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "design_power.png", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small numbers of simulations (smoke test)")
    ap.add_argument("--figures-only", action="store_true", help="redraw figures from results/*.json")
    a = ap.parse_args()
    if a.figures_only:
        load = lambda n: json.loads((RES / n).read_text())  # noqa: E731
        figures(load("paradox.json"), load("coverage.json"), load("design_power.json"))
        return
    n_sets, n_sim, n_boot = (20, 20, 200) if a.quick else (200, 400, 1000)
    t0 = time.time()
    meta = {
        "dentagree": dentagree.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "quick": a.quick,
    }
    cc = crosscheck(n_sets)
    dump("crosscheck.json", {**meta, **cc})
    par = paradox()
    dump("paradox.json", {**meta, **par})
    cov = coverage(n_sim, n_boot)
    dump("coverage.json", {**meta, **cov})
    pw = design_power(max(200, n_sim // 2) if not a.quick else n_sim, n_boot)
    dump("design_power.json", {**meta, **pw})
    dm = demo(n_boot)
    dump("demo_summary.json", {**meta, **dm})
    figures(par, cov, pw)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
