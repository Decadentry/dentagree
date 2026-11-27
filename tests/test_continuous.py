import numpy as np
import pytest

from dentagree import bland_altman, icc


def _data(seed=0, n=30, k=3):
    rng = np.random.default_rng(seed)
    true = rng.normal(10, 3, n)
    return true[:, None] + rng.normal(0, 1, (n, k)) + np.arange(k) * 0.3


def test_icc_forms_and_ranges():
    res = {r.form: r for r in icc(_data())}
    assert set(res) == {"ICC(1)", "ICC(1,k)", "ICC(A,1)", "ICC(A,k)", "ICC(C,1)", "ICC(C,k)"}
    for r in res.values():
        assert r.ci_low <= r.value <= r.ci_high
    assert res["ICC(C,1)"].value >= res["ICC(A,1)"].value  # systematic rater offsets lower agreement


def test_icc_errors():
    with pytest.raises(ValueError):
        icc(np.ones((1, 3)))
    Y = _data()
    Y[0, 0] = np.nan
    with pytest.raises(ValueError):
        icc(Y)


@pytest.mark.parametrize("seed", range(3))
def test_icc_against_pingouin(seed):
    pg = pytest.importorskip("pingouin")
    import pandas as pd

    Y = _data(seed)
    n, k = Y.shape
    long = pd.DataFrame({"t": np.repeat(np.arange(n), k), "r": np.tile(np.arange(k), n), "y": Y.ravel()})
    ref = pg.intraclass_corr(long, targets="t", raters="r", ratings="y").set_index("Type")
    ci_col = "CI95%" if "CI95%" in ref.columns else "CI95"
    mine = icc(Y)
    # pingouin < 0.6 uses Shrout-Fleiss names (ICC1, ICC2k ...), newer versions McGraw-Wong names
    old_names = {
        "ICC(1,1)": "ICC1",
        "ICC(2,1)": "ICC2",
        "ICC(3,1)": "ICC3",
        "ICC(1,k)": "ICC1k",
        "ICC(2,k)": "ICC2k",
        "ICC(3,k)": "ICC3k",
    }
    for r in mine:
        new_name = "ICC(1,1)" if r.form == "ICC(1)" else r.form
        key = new_name if new_name in ref.index else old_names[r.sf]
        assert r.value == pytest.approx(ref.loc[key, "ICC"], abs=1e-9)
        lo, hi = ref.loc[key, ci_col]
        assert r.ci_low == pytest.approx(lo, abs=0.006)
        assert r.ci_high == pytest.approx(hi, abs=0.006)


def test_bland_altman():
    a = np.array([10.0, 12, 11, 13, 9, 10.5])
    b = a - 0.5 + np.array([0.1, -0.1, 0.2, -0.2, 0.0, 0.0])
    r = bland_altman(a, b)
    d = a - b
    assert r.bias == pytest.approx(d.mean())
    assert r.loa_high - r.loa_low == pytest.approx(2 * 1.959963984540054 * d.std(ddof=1))
    assert r.bias_ci[0] < r.bias < r.bias_ci[1]
    assert r.loa_low_ci[0] < r.loa_low < r.loa_low_ci[1]
    with pytest.raises(ValueError):
        bland_altman([1, 2], [1, 2])
