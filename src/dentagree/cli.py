"""Command-line interface: ``dentagree <command> ...`` (see ``dentagree -h``)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from . import coefficients as co
from .bootstrap import percentile_ci, resample_weights
from .continuous import bland_altman, icc
from .study import METRICS, ParameterSpec, Study, natural_sort

MIN_BOOT = 200

DISCLAIMER = "dentagree: research and education use only; not a medical device."


def _read(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"error: file not found: {path}")
    sep = "\t" if p.suffix.lower() in (".tsv", ".tab") else ","
    try:
        df = pd.read_csv(p, sep=sep, dtype=str, keep_default_na=True)
    except pd.errors.EmptyDataError:
        raise SystemExit(f"error: file is empty: {path}") from None
    if df.empty:
        raise SystemExit(f"error: no data rows in {path}")
    return df


def _clean(obj):
    """Replace NaN/inf by None so the output is valid JSON."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def _print_json(obj) -> None:
    print(json.dumps(_clean(obj), indent=2, allow_nan=False))


def _need(df: pd.DataFrame, cols) -> None:
    missing = [c for c in cols if c and c not in df.columns]
    if missing:
        raise SystemExit(f"error: column(s) not found: {', '.join(missing)}; available: {', '.join(df.columns)}")


def _parse_specs(ordinal: list[str] | None, nominal: list[str] | None, weights: str | None) -> dict:
    specs = {}
    for scale, items in (("ordinal", ordinal or []), ("nominal", nominal or [])):
        for item in items:
            if ":" not in item:
                raise SystemExit(f"error: use NAME:cat1,cat2,... (got {item!r})")
            name, cats = item.split(":", 1)
            cat_list = [c.strip() for c in cats.split(",") if c.strip()]
            if len(cat_list) < 2:
                raise SystemExit(f"error: {name}: need at least two categories")
            specs[name] = ParameterSpec(scale, cat_list, "auto" if weights is None else _w(weights))
    return specs


def _w(x: str | None):
    if x in (None, "none"):
        return None
    return x


def cmd_pair(a: argparse.Namespace) -> int:
    df = _read(a.file)
    _need(df, [a.a, a.b])
    d = df[[a.a, a.b]].dropna()
    if d.empty:
        raise SystemExit("error: no rows with both ratings present")
    if a.categories:
        cats = [c.strip() for c in a.categories.split(",")]
    else:
        cats = natural_sort(set(d[a.a]) | set(d[a.b]))
        if a.weights not in (None, "none"):
            try:
                [float(c) for c in cats]
            except ValueError:
                raise SystemExit("error: weighted kappa needs the category order: give --categories") from None
    unknown = (set(d[a.a]) | set(d[a.b])) - set(cats)
    if unknown:
        raise SystemExit(f"error: ratings not in --categories: {sorted(unknown)}")
    q = max(2, len(cats))
    code = {c: i for i, c in enumerate(cats)}
    x = d[a.a].map(code).to_numpy()
    y = d[a.b].map(code).to_numpy()
    wts = _w(a.weights)
    cl = np.arange(len(d))
    if a.cluster:
        _need(df, [a.cluster])
        cl = df.loc[d.index, a.cluster].to_numpy()
    W = resample_weights(cl, a.n_boot, a.seed, "two-stage" if a.cluster else "case")
    out = {"n": int(len(d)), "categories": cats, "weights": wts or "none"}
    for name, fn in (("kappa", co.cohen_kappa), ("ac", co.gwet_ac_pair), ("agreement", co.percent_agreement)):
        out[name] = float(fn(x, y, q, wts))
        out[f"{name}_ci95"] = list(percentile_ci(fn(x, y, q, wts, W)))
    out["pabak"] = float(co.pabak(x, y, q))
    if q == 2:
        out.update(co.prevalence_bias_index(x, y))
    _print_json(out)
    return 0


def cmd_study(a: argparse.Namespace) -> int:
    df = _read(a.file)
    none = (None, "", "none")
    conds = None if a.condition in none else [c.strip() for c in a.condition.split(",")]
    cluster = None if a.cluster in none else a.cluster
    parameter = None if a.parameter in none else a.parameter
    session = a.session if a.session in df.columns else None
    _need(df, [a.case, cluster, a.observer, a.rating, parameter, *(conds or [])])
    specs = _parse_specs(a.ordinal, a.nominal, a.weights)
    try:
        st = Study(
            df,
            case=a.case,
            cluster=cluster,
            observer=a.observer,
            rating=a.rating,
            parameter=parameter,
            condition=conds,
            session=session,
            specs=specs,
        )
    except (KeyError, ValueError) as e:
        raise SystemExit(f"error: {e}") from None
    if a.weights and not specs:
        print("warning: --weights applies only to parameters listed with --ordinal/--nominal", file=sys.stderr)
    if a.reference is not None and a.reference not in st.conditions:
        raise SystemExit(
            f"error: --reference {a.reference!r} is not a condition; conditions: {', '.join(st.conditions)}"
        )
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    from .report import markdown_report

    try:
        st.inter(a.n_boot, a.seed, a.scheme).to_csv(out / "inter.csv", index=False)
        st.intra(a.n_boot, a.seed, a.scheme).to_csv(out / "intra.csv", index=False)
        st.compare_all(a.metric, a.reference, a.n_boot, a.seed, a.scheme).to_csv(out / "compare.csv", index=False)
        (out / "report.md").write_text(
            markdown_report(st, n_boot=a.n_boot, seed=a.seed, scheme=a.scheme, reference=a.reference, metric=a.metric)
        )
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None
    print(f"wrote {out}/inter.csv, intra.csv, compare.csv, report.md")
    return 0


def cmd_icc(a: argparse.Namespace) -> int:
    df = _read(a.file)
    cols = [c.strip() for c in a.cols.split(",")]
    _need(df, cols)
    try:
        Y = df[cols].apply(pd.to_numeric, errors="raise").dropna().to_numpy()
        with np.errstate(all="ignore"):
            res = icc(Y)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None
    _print_json([r.as_dict() for r in res])
    return 0


def cmd_ba(a: argparse.Namespace) -> int:
    df = _read(a.file)
    _need(df, [a.a, a.b])
    try:
        r = bland_altman(pd.to_numeric(df[a.a], errors="raise"), pd.to_numeric(df[a.b], errors="raise"))
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None
    _print_json(r.as_dict())
    return 0


def cmd_plan(a: argparse.Namespace) -> int:
    from .simulate import Design, cluster_sizes, precision_power

    try:
        prev = tuple(float(x) for x in a.prevalence.split(","))
    except ValueError:
        raise SystemExit("error: --prevalence must be numbers, e.g. 0.7,0.3") from None
    if len(prev) < 2 or any(p <= 0 for p in prev):
        raise SystemExit("error: --prevalence needs >= 2 positive numbers")
    for k in (a.kappa_a, a.kappa_b):
        if not 0 <= k <= 1:
            raise SystemExit("error: kappas must be in [0, 1] for this model")
    if not 1 <= a.clusters <= a.cases or a.observers < 2 or a.n_sim < 1:
        raise SystemExit("error: need 1 <= clusters <= cases, >= 2 observers and --n-sim >= 1")
    if a.tau < 0:
        raise SystemExit("error: --tau must be >= 0")
    d = Design(cluster_sizes(a.cases, a.clusters), a.observers, prev)
    r = precision_power(d, a.kappa_a, a.kappa_b, a.tau, a.n_sim, a.n_boot, a.scheme, seed=a.seed)
    _print_json(r)
    return 0


def cmd_demo(a: argparse.Namespace) -> int:
    from .report import markdown_report
    from .synthetic import DEMO_SPECS, demo_study_data

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = demo_study_data(seed=a.seed)
    df.to_csv(out / "demo_ratings.csv", index=False)
    st = Study(df, case="tooth", cluster="skull", condition=["unit", "protocol"], specs=DEMO_SPECS)
    (out / "demo_report.md").write_text(
        markdown_report(st, "Demo report (SYNTHETIC data)", n_boot=a.n_boot, seed=a.seed, reference="A/HD")
    )
    print(f"wrote {out}/demo_ratings.csv and {out}/demo_report.md (synthetic data)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dentagree", description=f"Observer-agreement analysis. {DISCLAIMER}")
    p.add_argument("--version", action="version", version=f"dentagree {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("pair", help="two raters, one categorical item (wide CSV)")
    s.add_argument("file")
    s.add_argument("--a", required=True, help="column of rater A")
    s.add_argument("--b", required=True, help="column of rater B")
    s.add_argument("--categories", help="ordered categories, comma separated (default: sorted labels)")
    s.add_argument("--weights", choices=["none", "linear", "quadratic"], default="none")
    s.add_argument("--cluster", help="optional cluster column (skull/patient) for the bootstrap")
    s.add_argument("--n-boot", type=int, default=2000)
    s.add_argument("--seed", type=int, default=2026)
    s.set_defaults(func=cmd_pair)

    s = sub.add_parser("study", help="full multi-observer / multi-condition analysis (long CSV)")
    s.add_argument("file")
    s.add_argument("--case", default="case")
    s.add_argument("--cluster", default="cluster", help="cluster column, or 'none' for independent cases")
    s.add_argument("--observer", default="observer")
    s.add_argument("--rating", default="rating")
    s.add_argument("--parameter", default="parameter")
    s.add_argument("--condition", default="condition", help="one or more columns, comma separated, or 'none'")
    s.add_argument("--session", default="session", help="session column (ignored if absent)")
    s.add_argument("--ordinal", action="append", metavar="NAME:c1,c2,..", help="ordinal parameter and its order")
    s.add_argument("--nominal", action="append", metavar="NAME:c1,c2,..", help="nominal parameter categories")
    s.add_argument("--weights", choices=["none", "linear", "quadratic"], help="override weights for listed params")
    s.add_argument("--metric", choices=METRICS, default="kappa")
    s.add_argument("--reference", help="compare every condition with this one (default: all pairs)")
    s.add_argument("--scheme", choices=["cluster", "two-stage", "case"], default="two-stage")
    s.add_argument("--n-boot", type=int, default=2000)
    s.add_argument("--seed", type=int, default=2026)
    s.add_argument("--out-dir", default="dentagree_out")
    s.set_defaults(func=cmd_study)

    s = sub.add_parser("icc", help="ICC (six forms) for continuous ratings (wide CSV)")
    s.add_argument("file")
    s.add_argument("--cols", required=True, help="rater columns, comma separated")
    s.set_defaults(func=cmd_icc)

    s = sub.add_parser("bland-altman", help="bias and limits of agreement (wide CSV)")
    s.add_argument("file")
    s.add_argument("--a", required=True)
    s.add_argument("--b", required=True)
    s.set_defaults(func=cmd_ba)

    s = sub.add_parser("plan", help="simulate precision and power of a clustered two-condition design")
    s.add_argument("--cases", type=int, default=25)
    s.add_argument("--clusters", type=int, default=9)
    s.add_argument("--observers", type=int, default=2)
    s.add_argument("--kappa-a", type=float, default=0.8)
    s.add_argument("--kappa-b", type=float, default=0.6)
    s.add_argument("--prevalence", default="0.7,0.3")
    s.add_argument("--tau", type=float, default=0.0, help="SD of the cluster effect on observer accuracy")
    s.add_argument("--scheme", choices=["cluster", "two-stage", "case"], default="two-stage")
    s.add_argument("--n-sim", type=int, default=200)
    s.add_argument("--n-boot", type=int, default=500)
    s.add_argument("--seed", type=int, default=2026)
    s.set_defaults(func=cmd_plan)

    s = sub.add_parser("demo", help="write synthetic demo data and a full report")
    s.add_argument("--out-dir", default="dentagree_demo")
    s.add_argument("--n-boot", type=int, default=1000)
    s.add_argument("--seed", type=int, default=2026)
    s.set_defaults(func=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "n_boot", MIN_BOOT) < MIN_BOOT:
        raise SystemExit(f"error: --n-boot must be >= {MIN_BOOT} for usable percentile intervals")
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
