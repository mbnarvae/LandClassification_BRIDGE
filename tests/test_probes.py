import numpy as np
import pytest

pytest.importorskip("sklearn")

from bridge_lc.evaluation.probes import adjudicate, boundary_auc, neighbour_pairs, probe_cv, site_block_folds


def test_site_block_folds_keep_blocks_and_sites_apart():
    # two sites with identical local coordinates: blocks must not be merged across sites
    x = np.tile(np.arange(0, 40_000, 1000.0), 2)
    y = np.zeros_like(x)
    site = np.repeat(["a", "b"], len(x) // 2)
    f = site_block_folds(site, x, y, block_m=10_000, n_folds=3, seed=0)
    for s in ("a", "b"):
        for b0 in range(0, 40_000, 10_000):
            m = (site == s) & (x >= b0) & (x < b0 + 10_000)
            assert len(np.unique(f[m])) == 1
    assert set(np.unique(f)) <= {0, 1, 2}


def test_probe_cv_learns_separable_classes_and_drops_rare_ones():
    rng = np.random.default_rng(0)
    n = 600
    y = np.array(["p", "q"] * (n // 2), dtype=object)
    X = rng.normal(size=(n, 5)) + (y == "p")[:, None] * 4.0
    y[:5] = "rare"
    y[5:10] = None
    folds = np.arange(n) % 4
    r = probe_cv(X, y, folds, min_class_n=30, pca_dims=None)
    assert r["n_classes"] == 2
    assert r["n"] == n - 10
    assert r["balanced_accuracy"] > 0.95
    assert all(p == "" for p in r["pred"][:10])


def test_adjudicate_sides_with_the_map_that_matches_the_features():
    rng = np.random.default_rng(1)
    n = 2000
    truth = rng.choice(["grass", "forest"], n)
    X = rng.normal(size=(n, 4)) + (truth == "forest")[:, None] * 5.0
    official = truth.copy()
    rebuilt = truth.copy()
    flip = rng.random(n) < 0.2  # the rebuild is wrong on 20 % of samples
    rebuilt[flip] = np.where(truth[flip] == "grass", "forest", "grass")
    r = adjudicate(X, official, rebuilt, np.arange(n) % 5, min_class_n=50, pca_dims=None)
    assert r["n_disagree"] == flip.sum()
    assert r["official"] > 0.9 and r["rebuilt"] < 0.1


def test_adjudicate_does_not_score_classes_absent_from_agreement():
    n = 400
    X = np.random.default_rng(2).normal(size=(n, 3))
    official = np.array(["grass"] * 300 + ["savanna"] * 100, dtype=object)
    rebuilt = np.array(["grass"] * 400, dtype=object)  # rebuild never maps savanna
    official[:100] = "forest"
    rebuilt[:100] = "forest"
    r = adjudicate(X, official, rebuilt, np.arange(n) % 4, min_class_n=50, pca_dims=None)
    assert r["n_disagree"] == 100 and r["n_scored"] == 0


def test_neighbour_pairs_and_boundary_auc():
    r, c = np.meshgrid(np.arange(3), np.arange(4), indexing="ij")
    r, c = r.ravel(), c.ravel()
    a, b = neighbour_pairs(r, c)
    assert len(a) == 3 * 3 + 2 * 4  # right pairs + down pairs
    assert np.all((np.abs(r[a] - r[b]) + np.abs(c[a] - c[b])) == 1)
    # two sites on the same grid: no pairs across sites
    a2, _ = neighbour_pairs(np.r_[r, r], np.r_[c, c], group=np.repeat(["s1", "s2"], len(r)))
    assert len(a2) == 2 * len(a)
    # features jump exactly where labels change → AUC 1
    lab = np.where(c < 2, "x", "y")
    X = (c >= 2).astype(float)[:, None] * 10 + np.random.default_rng(3).normal(0, 0.01, (len(c), 1))
    res = boundary_auc(X, lab, a, b)
    assert res["auc"] == pytest.approx(1.0)
    assert 0 < res["boundary_share"] < 1
