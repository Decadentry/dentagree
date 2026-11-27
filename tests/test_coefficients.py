import numpy as np
import pytest

from dentagree import coefficients as co


def test_weight_matrices():
    assert np.allclose(co.weight_matrix(3), np.eye(3))
    assert np.allclose(co.weight_matrix(3, "linear"), [[1, 0.5, 0], [0.5, 1, 0.5], [0, 0.5, 1]])
    assert np.allclose(co.weight_matrix(3, "quadratic")[0], [1, 0.75, 0])
    with pytest.raises(ValueError):
        co.weight_matrix(1)
    with pytest.raises(ValueError):
        co.weight_matrix(3, "cubic")


def test_cohen_kappa_hand_example():
    # 2x2 table [[20, 5], [10, 15]]: po=0.7, pe=0.5*0.6+0.5*0.4=0.5 -> kappa 0.4
    a = np.array([0] * 25 + [1] * 25)
    b = np.array([0] * 20 + [1] * 5 + [0] * 10 + [1] * 15)
    assert co.cohen_kappa(a, b, 2) == pytest.approx(0.4)
    assert co.percent_agreement(a, b, 2) == pytest.approx(0.7)
    assert co.pabak(a, b, 2) == pytest.approx(0.4)
    # AC1: pi1=(0.5+0.4)/2=0.45 ; pe=2*0.45*0.55=0.495 ; (0.7-0.495)/(0.505)
    assert co.gwet_ac_pair(a, b, 2) == pytest.approx((0.7 - 0.495) / 0.505)


def test_perfect_and_undefined():
    a = np.array([0, 1, 2, 1, 0])
    assert co.cohen_kappa(a, a, 3) == pytest.approx(1.0)
    same = np.zeros(5, dtype=int)
    assert np.isnan(co.cohen_kappa(same, same, 2))  # pe = 1


def test_missing_dropped():
    a = np.array([0, 1, -1, 1])
    b = np.array([0, 1, 1, -1])
    assert co.cohen_kappa(a, b, 2) == pytest.approx(1.0)


def test_kappa_paradox_ac1_stable():
    # 90% agreement, very skewed prevalence: kappa collapses, AC1 does not
    a = np.array([0] * 85 + [1] * 5 + [0] * 5 + [1] * 5)
    b = np.array([0] * 85 + [0] * 5 + [1] * 5 + [1] * 5)
    k = co.cohen_kappa(a, b, 2)
    ac = co.gwet_ac_pair(a, b, 2)
    assert co.percent_agreement(a, b, 2) == pytest.approx(0.9)
    assert k < 0.5 < ac


def test_prevalence_bias_index():
    a = np.array([0] * 25 + [1] * 25)
    b = np.array([0] * 20 + [1] * 5 + [0] * 10 + [1] * 15)
    pb = co.prevalence_bias_index(a, b)
    assert pb["prevalence_index"] == pytest.approx((15 - 20) / 50)
    # Byrt et al.: (A yes & B no - A no & B yes) / N = (10 - 5) / 50
    assert pb["bias_index"] == pytest.approx((10 - 5) / 50)


def test_case_weights_equal_duplication():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 3, 30)
    b = np.where(rng.random(30) < 0.7, a, rng.integers(0, 3, 30))
    w = rng.integers(0, 3, 30)
    dup_a, dup_b = np.repeat(a, w), np.repeat(b, w)
    for wt in (None, "linear", "quadratic"):
        assert co.cohen_kappa(a, b, 3, wt, w) == pytest.approx(co.cohen_kappa(dup_a, dup_b, 3, wt))
    R = np.column_stack([a, b, b[::-1]])
    Rd = np.repeat(R, w, axis=0)
    assert co.fleiss_kappa(R, 3, None, w) == pytest.approx(co.fleiss_kappa(Rd, 3))
    assert co.gwet_ac(R, 3, "linear", w) == pytest.approx(co.gwet_ac(Rd, 3, "linear"))
    assert co.krippendorff_alpha(R, 3, "ordinal", w) == pytest.approx(co.krippendorff_alpha(Rd, 3, "ordinal"))


def test_vectorised_weights_shape():
    a = np.array([0, 1, 1, 0, 1])
    W = np.ones((4, 5))
    out = co.cohen_kappa(a, a, 2, None, W)
    assert out.shape == (4,) and np.allclose(out, 1)


def test_multi_rater_two_raters_match_pair_versions():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 4, 60)
    b = np.where(rng.random(60) < 0.6, a, rng.integers(0, 4, 60))
    R = np.column_stack([a, b])
    # with two raters Gwet's multi-rater AC equals the two-rater AC
    assert co.gwet_ac(R, 4) == pytest.approx(co.gwet_ac_pair(a, b, 4))
    assert co.gwet_ac(R, 4, "quadratic") == pytest.approx(co.gwet_ac_pair(a, b, 4, "quadratic"))


def test_errors():
    with pytest.raises(ValueError):
        co.cohen_kappa(np.array([0, 1]), np.array([0]), 2)
    with pytest.raises(ValueError):
        co.cohen_kappa(np.array([0, 3]), np.array([0, 1]), 2)
    with pytest.raises(ValueError):
        co.category_counts(np.array([0, 1]), 2)
    with pytest.raises(ValueError):
        co.krippendorff_alpha(np.array([[0, 1], [1, 1]]), 2, "ratio")


# ---------------------------------------------------------------- reference implementations


def _random_data(seed, n=40, k=3, q=3, miss=0.0):
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, q, n)
    R = np.where(rng.random((n, k)) < 0.7, truth[:, None], rng.integers(0, q, (n, k)))
    if miss:
        R = np.where(rng.random((n, k)) < miss, -1, R)
    return R


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("weights", [None, "linear", "quadratic"])
def test_against_sklearn(seed, weights):
    sk = pytest.importorskip("sklearn.metrics")
    R = _random_data(seed, k=2, q=4)
    ref = sk.cohen_kappa_score(R[:, 0], R[:, 1], weights=weights, labels=[0, 1, 2, 3])
    assert co.cohen_kappa(R[:, 0], R[:, 1], 4, weights) == pytest.approx(ref, abs=1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_against_statsmodels_fleiss(seed):
    irr = pytest.importorskip("statsmodels.stats.inter_rater")
    R = _random_data(seed, k=5, q=3)
    table, _ = irr.aggregate_raters(R, n_cat=3)
    assert co.fleiss_kappa(R, 3) == pytest.approx(irr.fleiss_kappa(table, method="fleiss"), abs=1e-12)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("level", ["nominal", "ordinal", "interval"])
def test_against_krippendorff_package(seed, level):
    kr = pytest.importorskip("krippendorff")
    R = _random_data(seed, k=4, q=4, miss=0.15)
    data = np.where(R < 0, np.nan, R).T.astype(float)
    ref = kr.alpha(reliability_data=data, level_of_measurement=level, value_domain=[0, 1, 2, 3])
    assert co.krippendorff_alpha(R, 4, level) == pytest.approx(ref, abs=1e-9)
