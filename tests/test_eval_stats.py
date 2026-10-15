"""The statistical machinery must do what it claims, on data where the answer is known.

  conformal     on exchangeable data, empirical coverage >= 1 - alpha (and not
                wildly above it -- a method that returns every label also
                "covers")
  significance  a real difference is detected, identical models are not
  prior         tau = 1 recovers the natural-distribution Bayes rule
  splits        the purged split really leaves a gap and contains lifetimes
"""
import numpy as np

from flowprism.data.splits import device_split, hold_out_classes, temporal_split
from flowprism.eval import conformal as cp
from flowprism.eval.metrics import accuracy, log_prior, macro_f1, prior_correction, softmax
from flowprism.eval.significance import bootstrap_ci, mcnemar, paired_bootstrap


def _synthetic(n=20000, C=6, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, C, n)
    logits = rng.normal(0, 1, (n, C))
    logits[np.arange(n), y] += rng.uniform(0, 3, n)       # informative but imperfect
    return softmax(logits), y


def test_conformal_coverage_holds_on_exchangeable_data():
    p, y = _synthetic()
    cal, test = slice(0, 10000), slice(10000, None)
    for calib, sets in ((cp.lac_calibrate, cp.lac_sets), (cp.aps_calibrate, cp.aps_sets)):
        q = calib(p[cal], y[cal], alpha=0.1)
        r = cp.evaluate_sets(sets(p[test], q), y[test])
        assert 0.89 <= r["coverage"] <= 0.93, (calib.__name__, r["coverage"])
        assert r["mean_size"] < p.shape[1], "sets must be informative, not every label"
    qs = cp.mondrian_calibrate(p[cal], y[cal], alpha=0.1)
    r = cp.evaluate_sets(cp.mondrian_sets(p[test], qs), y[test])
    assert r["worst_class_coverage"] >= 0.87


def test_aps_sets_are_nested_top_classes():
    p, y = _synthetic(n=500)
    sets = cp.aps_sets(p, 0.8)
    order = np.argsort(-p, 1)
    for i in range(50):
        k = sets[i].sum()
        assert set(np.flatnonzero(sets[i])) == set(order[i, :k])


def test_qos_rule_only_promotes_all_priority_sets():
    sets = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1], [0, 0, 0]], bool)
    prio = np.array([True, True, False])
    r = cp.qos_rule(sets, np.array([0, 1, 2, 0]), prio)
    assert r["promoted_frac"] == 0.5 and r["precision"] == 1.0


def test_mcnemar_and_paired_bootstrap_detect_a_real_gap_only():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 5, 5000)
    good = np.where(rng.random(5000) < 0.80, y, (y + 1) % 5)
    worse = np.where(rng.random(5000) < 0.75, y, (y + 1) % 5)
    assert mcnemar(y, good, worse)["p_value"] < 1e-3
    assert paired_bootstrap(y, good, worse, n_boot=300)["significant"]
    same = mcnemar(y, good, good)
    assert same["p_value"] == 1.0 and same["a_only"] == 0
    ci = bootstrap_ci(y, good, n_boot=300)
    assert ci["lo"] < ci["value"] < ci["hi"]


def test_macro_f1_matches_hand_computation():
    y = np.array([0, 0, 1, 1, 2])
    pred = np.array([0, 1, 1, 1, 0])
    # class 0: tp1 fp1 fn1 -> .5 ; class 1: tp2 fp1 fn0 -> .8 ; class 2: tp0 -> 0
    assert abs(macro_f1(y, pred) - (0.5 + 0.8 + 0.0) / 3) < 1e-9


def test_prior_correction_tau1_is_the_bayes_rule():
    rng = np.random.default_rng(2)
    prior = np.array([0.7, 0.2, 0.1])
    lik = rng.normal(0, 1, (4000, 3))           # log p(x|y), balanced "posterior"
    y = rng.choice(3, 4000, p=prior)
    lik[np.arange(4000), y] += 1.0
    bayes = (lik + np.log(prior)).argmax(1)
    assert np.array_equal(prior_correction(lik, np.log(prior), 1.0).argmax(1), bayes)
    assert accuracy(y, bayes) > accuracy(y, lik.argmax(1))


def test_purged_split_leaves_a_gap_and_contains_lifetimes():
    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(0, 48 * 3600, 50_000))
    dur = rng.exponential(30, t.size)
    sp = temporal_split(t, dur, gap_s=900)
    assert sp.dropped > 0
    assert (t[sp.train] + dur[sp.train]).max() + 900 <= t[sp.val].min() + 1e-6
    assert (t[sp.val] + dur[sp.val]).max() + 900 <= t[sp.test].min() + 1e-6
    assert not (set(sp.train) & set(sp.test))


def test_device_and_holdout_splits():
    dev = np.array(["a"] * 60 + ["b"] * 40)
    sp = device_split(dev)
    assert len(set(dev[sp.test])) == 1 and set(dev[sp.train]) == set(dev[sp.val])
    assert set(dev[sp.test]).isdisjoint(dev[sp.train])
    y = np.arange(100) % 4
    h = hold_out_classes(sp, y, [3])
    assert not np.isin(y[np.r_[h.train, h.val, h.test]], [3]).any()
    assert (y[h.novel] == 3).all() and h.novel.size > 0


def test_log_prior_is_normalised():
    assert abs(np.exp(log_prior(np.array([10, 0, 90]))).sum() - 1) < 1e-9
