"""Unsupervised grouping for EXP005: k-means over-segmentation + Ward tree, and target detectability.

1. ``kmeans``: many small clusters (e.g. 64) on all cells — torch, so it runs on CUDA / MPS / CPU.
2. ``ward_levels``: merge those clusters bottom-up with Ward's criterion weighted by cluster size, which gives
   a partition for every number of groups L = 1 … k from one tree (no k chosen in advance).
3. ``best_cluster_f1``: for a target class (positive / negative cells), the single group that matches it best.
   "The encoder detects páramo by itself" ⇔ at some level one group alone has a high F1 for páramo.
"""

from __future__ import annotations

import numpy as np


def kmeans(
    X: np.ndarray,
    k: int,
    n_init: int = 3,
    iters: int = 100,
    seed: int = 0,
    device: str = "cpu",
    init_sample: int = 50_000,
    chunk: int = 262_144,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Lloyd k-means with k-means++ seeding (on a sample). Returns labels, centres, inertia.

    Labels are renumbered by decreasing cluster size so ids are stable between runs.
    """
    import torch

    gen = torch.Generator().manual_seed(seed)
    Xt = torch.as_tensor(np.ascontiguousarray(X, np.float32), device=device)
    N = Xt.shape[0]

    def assign(C):
        labels = torch.empty(N, dtype=torch.long, device=device)
        inertia = 0.0
        cn = (C * C).sum(1)
        for s in range(0, N, chunk):
            x = Xt[s : s + chunk]
            d = (x * x).sum(1, keepdim=True) - 2 * x @ C.T + cn
            m, idx = d.min(1)
            labels[s : s + chunk] = idx
            inertia += float(m.clamp_min(0).sum())
        return labels, inertia

    best = None
    for _ in range(n_init):
        samp = Xt[torch.randperm(N, generator=gen)[: min(init_sample, N)].to(device)]
        C = samp[torch.randint(len(samp), (1,), generator=gen).to(device)]
        dmin = ((samp - C[0]) ** 2).sum(1)
        for _ in range(1, k):  # k-means++
            p = (dmin / dmin.sum()).cpu()
            nxt = samp[torch.multinomial(p, 1, generator=gen).to(device)]
            C = torch.cat([C, nxt])
            dmin = torch.minimum(dmin, ((samp - nxt[0]) ** 2).sum(1))
        prev = None
        for _ in range(iters):
            labels, inertia = assign(C)
            sums = torch.zeros_like(C).index_add_(0, labels, Xt)
            cnt = torch.bincount(labels, minlength=k).to(C.dtype)
            empty = cnt == 0
            C = torch.where(empty[:, None], C, sums / cnt.clamp_min(1)[:, None])
            if prev is not None and torch.equal(prev, labels):
                break
            prev = labels
        labels, inertia = assign(C)
        if best is None or inertia < best[2]:
            best = (labels, C, inertia)
    labels, C, inertia = best
    lab = labels.cpu().numpy()
    order = np.argsort(-np.bincount(lab, minlength=k), kind="stable")
    remap = np.empty(k, np.int64)
    remap[order] = np.arange(k)
    return remap[lab], C.cpu().numpy()[order], inertia


def ward_levels(centers: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Ward merge tree over clusters (centres + sizes). Returns ``maps`` of shape (k + 1, k):
    ``maps[L][c]`` is the group (0 … L−1) of fine cluster ``c`` when the tree is cut into ``L`` groups.
    """
    k = len(centers)
    cent = {i: np.asarray(centers[i], np.float64) for i in range(k)}
    size = {i: float(sizes[i]) for i in range(k)}
    members = {i: [i] for i in range(k)}
    maps = np.zeros((k + 1, k), np.int64)

    def record(L):
        groups = sorted(members.values(), key=lambda m: min(m))
        for g, m in enumerate(groups):
            maps[L, m] = g

    record(k)
    while len(members) > 1:
        ids = list(members)
        best = None
        for a_i, a in enumerate(ids):
            for b in ids[a_i + 1 :]:
                na, nb = size[a], size[b]
                cost = na * nb / max(na + nb, 1e-12) * float(((cent[a] - cent[b]) ** 2).sum())
                if best is None or cost < best[0]:
                    best = (cost, a, b)
        _, a, b = best
        n = size[a] + size[b]
        cent[a] = (cent[a] * size[a] + cent[b] * size[b]) / max(n, 1e-12)
        size[a] = n
        members[a] += members.pop(b)
        del cent[b], size[b]
        record(len(members))
    return maps


def best_cluster_f1(
    groups: np.ndarray, pos: np.ndarray, neg: np.ndarray, n_groups: int, allowed: np.ndarray | None = None
) -> dict:
    """Best single group for a target: F1 = 2TP / (2TP + FP + FN) over positive and negative cells only.

    ``allowed`` (bool per group) restricts the choice, e.g. to small groups: a wetland detector should be a
    specific group, not a split of the landscape in two.
    """
    tp = np.bincount(groups[pos], minlength=n_groups).astype(np.float64)
    fp = np.bincount(groups[neg], minlength=n_groups).astype(np.float64)
    n_pos = float(pos.sum())
    fn = n_pos - tp
    f1 = np.where(tp > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), 0.0)
    if allowed is not None:
        f1 = np.where(allowed, f1, -1.0)
    c = int(np.argmax(f1))
    if f1[c] < 0:  # no allowed group
        return {
            "f1": 0.0,
            "group": -1,
            "precision": 0.0,
            "recall": 0.0,
            "n_pos": int(n_pos),
            "n_neg": int(neg.sum()),
        }
    return {
        "f1": float(f1[c]),
        "group": c,
        "precision": float(tp[c] / max(tp[c] + fp[c], 1e-12)),
        "recall": float(tp[c] / max(n_pos, 1e-12)),
        "n_pos": int(n_pos),
        "n_neg": int(neg.sum()),
    }


def trivial_f1(n_pos: int, n_neg: int) -> float:
    """F1 of calling every scored cell positive — the floor a 'detecting' group must beat."""
    p = n_pos / max(n_pos + n_neg, 1)
    return 2 * p / (1 + p) if p > 0 else 0.0
