"""EXP005 building blocks: sliding-window alignment, window statistics, Ward levels, detectability."""

import numpy as np
import pytest

from bridge_lc.evaluation.hierarchy import best_cluster_f1, trivial_f1, ward_levels
from bridge_lc.features.dense import (
    PCA,
    cell_mean,
    dense_geometry,
    dense_map,
    window_means,
    window_valid_frac,
)


def _window_mean_encoder(P=16):
    """Fake frozen encoder: one 'token' per P×P patch = mean of band 0, frame 0 (and of band 1 as 2nd dim)."""

    def embed(xb):
        B, C, T, h, w = xb.shape
        a = xb[:, :2, 0].reshape(B, 2, h // P, P, w // P, P).mean(axis=(3, 5))
        return {7: a.transpose(0, 2, 3, 1)}

    return embed


def _direct(img, stride, P):
    H, W = img.shape
    Hc, Wc, pad0 = dense_geometry(H, W, stride, P)
    out = np.zeros((Hc, Wc))
    for i in range(Hc):
        for j in range(Wc):
            r0, c0 = stride * i - pad0, stride * j - pad0
            win = img[max(r0, 0) : max(r0 + P, 0), max(c0, 0) : max(c0 + P, 0)]
            out[i, j] = win.sum() / (P * P)  # zeros outside the image
    return out


@pytest.mark.parametrize("stride", [4, 8, 16])
def test_dense_map_windows_are_centred_on_cells(stride):
    rng = np.random.default_rng(0)
    H, W, tile = 70, 101, 32
    x = rng.normal(size=(3, 2, H, W)).astype(np.float32)
    out = dense_map(_window_mean_encoder(), x, stride=stride, tile=tile, batch_size=3)
    assert out[7].shape == (*dense_geometry(H, W, stride)[:2], 2)
    np.testing.assert_allclose(out[7][..., 0], _direct(x[0, 0], stride, 16), atol=1e-5)
    np.testing.assert_allclose(
        window_means(x[:1, 0], np.ones((H, W), bool), stride)[..., 0]
        * window_valid_frac(np.ones((H, W), bool), stride),
        _direct(x[0, 0], stride, 16),
        atol=1e-5,
    )


def test_projection_applied_per_batch():
    x = np.ones((2, 1, 40, 40), np.float32)
    out = dense_map(_window_mean_encoder(), x, stride=8, tile=32, project=lambda ly, f: f[..., :1] * 2)
    assert out[7].shape[-1] == 1


def test_valid_frac_and_cell_mean():
    v = np.zeros((32, 32), bool)
    v[:16, :16] = True
    vf = window_valid_frac(v, stride=16)  # stride = P: windows are the plain 16-px patches
    np.testing.assert_allclose(vf, [[1, 0], [0, 0]])
    np.testing.assert_allclose(cell_mean(v.astype(float), 16), [[1, 0], [0, 0]])


def test_ward_levels_merge_nearest_first():
    centers = np.array([[0.0], [0.1], [10.0], [10.2]])
    maps = ward_levels(centers, np.array([5, 5, 5, 5]))
    assert len(set(maps[4])) == 4 and len(set(maps[1])) == 1
    assert maps[2][0] == maps[2][1] != maps[2][2] == maps[2][3]


def test_best_cluster_f1_and_trivial():
    groups = np.array([0, 0, 0, 1, 1, 1])
    pos = np.array([1, 1, 0, 0, 0, 0], bool)
    neg = ~pos
    r = best_cluster_f1(groups, pos, neg, 2)
    assert r["group"] == 0 and r["recall"] == 1 and abs(r["f1"] - 0.8) < 1e-9
    assert abs(trivial_f1(2, 4) - 0.5) < 1e-9


def test_pca_recovers_main_axis():
    rng = np.random.default_rng(1)
    X = np.c_[rng.normal(0, 10, 500), rng.normal(0, 0.1, 500)]
    p = PCA(1).fit(X)
    assert abs(abs(p.components_[0, 0]) - 1) < 1e-3 and p.transform(X).shape == (500, 1)


def test_kmeans_separates_blobs():
    torch = pytest.importorskip("torch")  # noqa: F841
    from bridge_lc.evaluation.hierarchy import kmeans

    rng = np.random.default_rng(2)
    X = np.r_[rng.normal(0, 0.1, (200, 2)), rng.normal(5, 0.1, (100, 2))]
    lab, C, _ = kmeans(X, 2, seed=3)
    assert np.bincount(lab).tolist() == [200, 100]


def test_best_cluster_f1_restricted_to_allowed_groups():
    groups = np.array([0, 0, 0, 0, 1, 1])
    pos = np.array([1, 1, 0, 0, 1, 0], bool)
    r = best_cluster_f1(groups, pos, ~pos, 2, allowed=np.array([False, True]))
    assert r["group"] == 1 and abs(r["f1"] - 0.4) < 1e-9  # TP 1, FP 1, FN 2
    assert best_cluster_f1(groups, pos, ~pos, 2, allowed=np.array([False, False]))["group"] == -1


@pytest.mark.parametrize("margin", [1, 2])
def test_dense_map_with_margin_keeps_alignment(margin):
    """Overlapping tiles (central tokens kept) must give the same window features as abutting tiles."""
    rng = np.random.default_rng(1)
    H, W = 70, 101
    x = rng.normal(size=(3, 2, H, W)).astype(np.float32)
    out = dense_map(_window_mean_encoder(), x, stride=4, tile=96, batch_size=5, margin=margin)
    np.testing.assert_allclose(out[7][..., 0], _direct(x[0, 0], 4, 16), atol=1e-5)


def test_dense_map_margin_never_keeps_edge_tokens():
    """Fake encoder that flags tokens on the tile border: with margin ≥ 1 none of them reaches the map."""

    def embed(xb):
        B, _, _, h, w = xb.shape
        g = h // 16
        f = np.zeros((B, g, g, 1), np.float32)
        f[:, [0, -1], :, 0] = 1
        f[:, :, [0, -1], 0] = 1
        return {7: f}

    x = np.zeros((1, 1, 90, 130), np.float32)
    assert dense_map(embed, x, stride=4, tile=96, margin=0)[7].max() == 1
    assert dense_map(embed, x, stride=4, tile=96, margin=1)[7].max() == 0
    with pytest.raises(ValueError):
        dense_map(embed, x, stride=4, tile=96, margin=3)
