import json

import numpy as np
import pandas as pd
import pytest

from dentagree import ParameterSpec, Study, holm
from dentagree.cli import main
from dentagree.report import landis_koch, markdown_report, paradox_flags
from dentagree.synthetic import DEMO_SPECS, demo_study_data


@pytest.fixture(scope="module")
def demo():
    return demo_study_data(seed=1)


@pytest.fixture(scope="module")
def study(demo):
    return Study(demo, case="tooth", cluster="skull", condition=["unit", "protocol"], specs=DEMO_SPECS)


def test_demo_shape(demo):
    # 25 teeth x 3 params x 9 conditions x (2 observers x 2 sessions + 2 observers x 1)
    assert len(demo) == 25 * 3 * 9 * 6
    assert demo["tooth"].nunique() == 25 and demo["skull"].nunique() == 9


def test_study_basics(study):
    assert study.cases.size == 25
    assert len(study.conditions) == 9 and "A/HD" in study.conditions
    assert study.sessions == ["1", "2"]
    R, obs = study.matrix("canal_contact", "A/HD")
    assert R.shape == (25, 4) and obs == ["O1", "O2", "O3", "O4"]


def test_inter_intra(study):
    inter = study.inter(n_boot=200, seed=1)
    assert len(inter) == 27
    assert ((inter.kappa_lo <= inter.kappa) & (inter.kappa <= inter.kappa_hi)).all()
    assert (inter.kappa_pair_min <= inter.kappa).all() and (inter.kappa <= inter.kappa_pair_max).all()
    intra = study.intra(n_boot=100, seed=1)
    assert set(intra.observer) == {"O1", "O2"} and len(intra) == 2 * 27


def test_compare_identical_condition_is_zero(study):
    r = study.compare("canal_contact", "A/HD", "A/HD", n_boot=200)
    assert r["difference"] == 0 and r["diff_lo"] == 0 and r["diff_hi"] == 0 and r["p_boot"] == 1.0


def test_compare_all_reference_and_holm(study):
    c = study.compare_all(reference="A/HD", n_boot=200)
    assert len(c) == 3 * 8
    assert (c.p_holm >= c.p_boot - 1e-12).all()
    with pytest.raises(ValueError):
        study.compare_all(reference="nope", n_boot=10)


def test_seed_reproducible(study):
    a = study.inter(n_boot=100, seed=3)
    b = study.inter(n_boot=100, seed=3)
    pd.testing.assert_frame_equal(a, b)


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    out = holm([0.2, np.nan])
    assert out[0] == pytest.approx(0.2) and np.isnan(out[1])


def test_study_validation():
    df = pd.DataFrame({"case": ["1", "1"], "cluster": ["a", "b"], "observer": ["x", "y"], "rating": ["0", "1"]})
    with pytest.raises(ValueError, match="more than one cluster"):
        Study(df, parameter=None, condition=None, session=None)
    df2 = pd.DataFrame({"case": ["1", "1"], "cluster": ["a", "a"], "observer": ["x", "x"], "rating": ["0", "1"]})
    with pytest.raises(ValueError, match="duplicate"):
        Study(df2, parameter=None, condition=None, session=None)
    df3 = pd.DataFrame({"case": ["1", "2"], "cluster": ["a", "a"], "observer": ["x", "x"], "rating": ["0", "7"]})
    with pytest.raises(ValueError, match="not in categories"):
        Study(df3, parameter=None, condition=None, session=None, specs={"rating": ParameterSpec("nominal", ["0", "1"])})
    with pytest.raises(KeyError):
        Study(df3, cluster="skull", parameter=None, condition=None)


def test_report_and_labels(study):
    md = markdown_report(study, n_boot=50, reference="A/HD")
    assert "GRRAS item 13" in md and "Research and education use only" in md
    assert landis_koch(0.85) == "almost perfect" and landis_koch(0.7) == "substantial"
    assert landis_koch(float("nan")) == "undefined" and landis_koch(-0.1) == "poor"
    flags = paradox_flags(pd.Series({"agreement": 0.9, "kappa": 0.4, "ac": 0.85, "prevalence_index_mean": 0.8}))
    assert len(flags) == 3


def test_cli_pair(tmp_path, capsys):
    f = tmp_path / "pair.csv"
    pd.DataFrame(
        {
            "r1": ["no", "yes", "yes", "no", "no", "yes"],
            "r2": ["no", "yes", "no", "no", "no", "yes"],
            "skull": ["a", "a", "b", "b", "c", "c"],
        }
    ).to_csv(f, index=False)
    assert main(["pair", str(f), "--a", "r1", "--b", "r2", "--cluster", "skull", "--n-boot", "200"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n"] == 6 and out["agreement"] == pytest.approx(5 / 6)
    with pytest.raises(SystemExit):
        main(["pair", str(f), "--a", "r1", "--b", "missing"])
    with pytest.raises(SystemExit):
        main(["pair", str(f), "--a", "r1", "--b", "r2", "--categories", "no"])
    with pytest.raises(SystemExit):
        main(["pair", str(tmp_path / "none.csv"), "--a", "r1", "--b", "r2"])


def test_cli_study_and_demo(tmp_path, demo, capsys):
    f = tmp_path / "long.csv"
    demo.to_csv(f, index=False)
    rc = main(
        [
            "study",
            str(f),
            "--case",
            "tooth",
            "--cluster",
            "skull",
            "--condition",
            "unit,protocol",
            "--ordinal",
            "resorption_grade:none,enamel,dentin,pulp",
            "--reference",
            "A/HD",
            "--n-boot",
            "200",
            "--out-dir",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 0
    for name in ("inter.csv", "intra.csv", "compare.csv", "report.md"):
        assert (tmp_path / "out" / name).exists()
    inter = pd.read_csv(tmp_path / "out" / "inter.csv")
    assert set(inter.loc[inter.parameter == "resorption_grade", "weights"]) == {"linear"}
    with pytest.raises(SystemExit):
        main(["study", str(f), "--case", "nope"])
    with pytest.raises(SystemExit):
        main(["study", str(f), "--case", "tooth", "--cluster", "skull", "--ordinal", "badformat"])
    assert main(["demo", "--out-dir", str(tmp_path / "demo"), "--n-boot", "200"]) == 0


def test_cli_icc_ba_plan(tmp_path, capsys):
    f = tmp_path / "cont.csv"
    rng = np.random.default_rng(0)
    t = rng.normal(5, 1, 20)
    pd.DataFrame({"a": t + rng.normal(0, 0.2, 20), "b": t + rng.normal(0, 0.2, 20)}).to_csv(f, index=False)
    assert main(["icc", str(f), "--cols", "a,b"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 6
    assert main(["bland-altman", str(f), "--a", "a", "--b", "b"]) == 0
    assert "loa_low" in json.loads(capsys.readouterr().out)
    assert main(["plan", "--n-sim", "3", "--n-boot", "200"]) == 0
    assert json.loads(capsys.readouterr().out)["n_cases"] == 25
    for bad in (
        ["plan", "--kappa-a", "1.5"],
        ["plan", "--prevalence", "1"],
        ["plan", "--clusters", "30"],
        ["demo", "--n-boot", "0"],
    ):
        with pytest.raises(SystemExit):
            main(bad)


def test_labels_sorting_and_type_coercion():
    df = pd.DataFrame(
        {
            "case": list("aabbccdd"),
            "observer": ["x", "y"] * 4,
            "rating": [1, 1, 2, 10, 10, 10, 2, 2],
            "session": [10] * 8,
        }
    )
    st = Study(df, cluster=None, parameter=None, condition=None, specs={"rating": ParameterSpec("ordinal")})
    assert st.specs["rating"].categories == ["1", "2", "10"]
    st2 = Study(
        df, cluster=None, parameter=None, condition=None, specs={"rating": ParameterSpec("ordinal", ["1", "2", "10"])}
    )
    assert st2.specs["rating"].categories == ["1", "2", "10"]
    df["session"] = [2, 10] * 4
    df["case"] = list("aabbccdd")
    df["observer"] = ["x"] * 8
    st3 = Study(df, cluster=None, parameter=None, condition=None)
    assert st3.sessions == ["2", "10"]


def test_ordinal_without_order_and_nominal_weights_rejected():
    df = pd.DataFrame({"case": list("aabb"), "observer": ["x", "y"] * 2, "rating": ["lo", "hi", "hi", "hi"]})
    with pytest.raises(ValueError, match="category order"):
        Study(
            df, cluster=None, parameter=None, condition=None, session=None, specs={"rating": ParameterSpec("ordinal")}
        )
    with pytest.raises(ValueError, match="nominal"):
        Study(
            df,
            cluster=None,
            parameter=None,
            condition=None,
            session=None,
            specs={"rating": ParameterSpec("nominal", ["lo", "hi"], "quadratic")},
        )
    df["cl"] = ["s1", None, "s2", "s2"]
    with pytest.raises(ValueError, match="missing values"):
        Study(df, cluster="cl", parameter=None, condition=None, session=None)


def test_cli_error_paths(tmp_path, demo):
    f = tmp_path / "long.csv"
    demo.to_csv(f, index=False)
    with pytest.raises(SystemExit, match="reference"):
        main(
            [
                "study",
                str(f),
                "--case",
                "tooth",
                "--cluster",
                "skull",
                "--condition",
                "unit,protocol",
                "--reference",
                "Z",
            ]
        )
    with pytest.raises(SystemExit, match="n-boot"):
        main(["study", str(f), "--case", "tooth", "--cluster", "skull", "--n-boot", "1"])
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    with pytest.raises(SystemExit, match="empty"):
        main(["pair", str(empty), "--a", "a", "--b", "b"])
    header = tmp_path / "header.csv"
    header.write_text("a,b\n")
    with pytest.raises(SystemExit, match="no data"):
        main(["pair", str(header), "--a", "a", "--b", "b"])
    lab = tmp_path / "lab.csv"
    pd.DataFrame({"a": ["lo", "hi", "hi"], "b": ["lo", "hi", "lo"]}).to_csv(lab, index=False)
    with pytest.raises(SystemExit, match="categories"):
        main(["pair", str(lab), "--a", "a", "--b", "b", "--weights", "linear"])


def test_cli_json_valid_with_nan(tmp_path, capsys):
    f = tmp_path / "const.csv"
    pd.DataFrame({"a": ["x"] * 5, "b": ["x"] * 5}).to_csv(f, index=False)
    assert main(["pair", str(f), "--a", "a", "--b", "b", "--n-boot", "200"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["kappa"] is None
