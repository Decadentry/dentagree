import numpy as np
import pytest

from dentagree.bootstrap import percentile_ci, resample_weights, two_sided_p
from dentagree.simulate import Design, cluster_sizes, population_kappa, precision_power, simulate_ratings


def test_resample_weights_sum_and_cluster_structure():
    cl = np.array(["a", "a", "b", "b", "b", "c"])
    for scheme in ("case", "cluster", "two-stage"):
        W = resample_weights(cl, 50, 1, scheme)
        assert W.shape == (50, 6)
        assert (W >= 0).all()
    W = resample_weights(cl, 200, 1, "cluster")
    # all cases of one cluster get identical weights
    assert np.allclose(W[:, 0], W[:, 1]) and np.allclose(W[:, 2], W[:, 4])
    assert np.allclose(resample_weights(np.arange(5), 10, 3, "case").sum(axis=1), 5)
    W2 = resample_weights(cl, 100, 2, "two-stage")
    assert set(np.unique(W2.sum(axis=1))) <= set(range(1, 19))
    with pytest.raises(ValueError):
        resample_weights(cl, 10, 1, "jackknife")
    with pytest.raises(ValueError):
        resample_weights([], 10, 1)


def test_same_seed_same_weights():
    cl = np.repeat(np.arange(9), 3)
    assert np.array_equal(resample_weights(cl, 20, 5), resample_weights(cl, 20, 5))


def test_percentile_and_p():
    s = np.arange(1, 101, dtype=float)
    lo, hi = percentile_ci(s, 0.9)
    assert lo == pytest.approx(np.quantile(s, 0.05)) and hi == pytest.approx(np.quantile(s, 0.95))
    assert np.isnan(percentile_ci([np.nan])[0])
    assert two_sided_p(np.ones(10)) == pytest.approx(2 / 11)
    assert two_sided_p(np.ones(999)) == pytest.approx(2 / 1000)
    assert two_sided_p(np.array([-1.0, 1.0])) == 1.0
    assert np.isnan(two_sided_p([]))


def test_cluster_sizes():
    assert cluster_sizes(25, 9) == (3, 3, 3, 3, 3, 3, 3, 2, 2)
    assert sum(cluster_sizes(100, 7)) == 100
    with pytest.raises(ValueError):
        cluster_sizes(3, 5)


def test_population_kappa_equals_s_squared():
    from dentagree.coefficients import cohen_kappa

    d = Design(cluster_sizes(200_000, 200_000), 2, (0.7, 0.3))
    R, _ = simulate_ratings(d, (0.9,), 0.0, 1)
    assert cohen_kappa(R[0, :, 0], R[0, :, 1], 2) == pytest.approx(0.81, abs=0.01)
    assert population_kappa(d, 0.9) == pytest.approx(0.81)
    # with a cluster effect: E[clip(s+U,0,1)^2]; check against Monte Carlo
    u = np.random.default_rng(0).normal(0, 0.1, 2_000_000)
    mc = np.mean(np.clip(0.9 + u, 0, 1) ** 2)
    assert population_kappa(d, 0.9, 0.1) == pytest.approx(mc, abs=5e-4)
    with pytest.raises(ValueError):
        simulate_ratings(d, (0.9,), -0.1, 0)


def test_simulate_shapes_and_shared_truth():
    d = Design((3, 3, 2), 3, (0.5, 0.3, 0.2))
    R, cl = simulate_ratings(d, (1.0, 1.0), 0.0, 0)
    assert R.shape == (2, 8, 3) and cl.tolist() == [0, 0, 0, 1, 1, 1, 2, 2]
    # perfect observers: all agree, both conditions identical (same true category)
    assert (R[0] == R[0][:, :1]).all() and np.array_equal(R[0], R[1])


def test_precision_power_small_run():
    d = Design(cluster_sizes(25, 9), 2, (0.7, 0.3))
    r = precision_power(d, 0.8, 0.8, n_sim=20, n_boot=100, seed=1)
    assert r["n_sim_used"] + r["n_sim_undefined"] == 20
    assert 0 <= r["reject_rate"] <= 1 and r["mean_ci_width_a"] > 0
    r2 = precision_power(d, 0.9, 0.1, n_sim=20, n_boot=100, seed=1)
    assert r2["reject_rate"] > r["reject_rate"]
