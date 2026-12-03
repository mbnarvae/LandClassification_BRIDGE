"""Frozen-feature diagnostics: spatially blocked linear probes, probe adjudication of two maps, boundary AUC.

All validation is spatial (blocks inside each site, or whole groups held out); see ``spatial_cv``.
sklearn is imported lazily so the core package works without it.
"""

from __future__ import annotations

import numpy as np


def site_block_folds(
    site: np.ndarray, x: np.ndarray, y: np.ndarray, block_m: float, n_folds: int = 5, seed: int = 42
) -> np.ndarray:
    """Fold per sample: square blocks of ``block_m`` inside each site (sites have their own projected
    coordinates), blocks assigned to folds at random. All samples of a block share a fold."""
    from bridge_lc.evaluation.spatial_cv import block_ids

    site = np.asarray(site).astype(str)
    key = np.empty(len(site), dtype=object)
    for s in np.unique(site):
        m = site == s
        key[m] = [f"{s}|{b}" for b in block_ids(np.asarray(x)[m], np.asarray(y)[m], block_m)]
    uniq = np.unique(key.astype(str))
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(uniq), np.arange(len(uniq)) % n_folds, strict=True))
    return np.array([fold_of[k] for k in key.astype(str)])


def _clean_labels(y) -> np.ndarray:
    y = np.asarray(y, dtype=object)
    bad = np.array(
        [v is None or (isinstance(v, float) and np.isnan(v)) or str(v) in ("-1", "nan", "None") for v in y]
    )
    out = y.astype(str)
    out[bad] = ""
    return out


def _fit_predict(Xtr, ytr, Xte, pca_dims: int | None = 64, C: float = 1.0, seed: int = 42) -> np.ndarray:
    """standardise → PCA (fitted on the training samples) → class-balanced multinomial logistic regression."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if pca_dims and Xtr.shape[1] > pca_dims:
        p = PCA(pca_dims, random_state=seed).fit(Xtr)
        Xtr, Xte = p.transform(Xtr), p.transform(Xte)
    # balanced class weights: a common class (grassland) must not win by prevalence alone
    return LogisticRegression(C=C, max_iter=500, class_weight="balanced").fit(Xtr, ytr).predict(Xte)


def probe_cv(
    X: np.ndarray,
    y,
    folds: np.ndarray,
    min_class_n: int = 30,
    max_train: int | None = 40_000,
    pca_dims: int | None = 64,
    C: float = 1.0,
    seed: int = 42,
) -> dict:
    """Linear probe (standardise → PCA fitted on the training fold → multinomial logistic regression),
    evaluated fold by fold. Classes with fewer than ``min_class_n`` labelled samples are dropped.

    Returns balanced accuracy, macro F1, accuracy, n, n_classes and the out-of-fold predictions ('' where a
    sample was not predicted)."""
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    y = _clean_labels(y)
    vals, cnt = np.unique(y[y != ""], return_counts=True)
    keep = set(vals[cnt >= min_class_n])
    use = np.array([v in keep for v in y])
    pred = np.full(len(y), "", dtype=object)
    rng = np.random.default_rng(seed)
    for k in np.unique(folds):
        tr = np.flatnonzero(use & (folds != k))
        te = np.flatnonzero(use & (folds == k))
        if len(te) == 0 or len(np.unique(y[tr])) < 2:
            continue
        if max_train and len(tr) > max_train:
            tr = rng.choice(tr, max_train, replace=False)
        pred[te] = _fit_predict(X[tr], y[tr], X[te], pca_dims, C, seed)
    ok = use & (pred != "")
    if ok.sum() == 0:
        return {
            "n": 0,
            "n_classes": len(keep),
            "balanced_accuracy": np.nan,
            "macro_f1": np.nan,
            "accuracy": np.nan,
            "pred": pred,
        }
    yt, yp = y[ok], pred[ok].astype(str)
    return {
        "n": int(ok.sum()),
        "n_classes": len(keep),
        "balanced_accuracy": balanced_accuracy_score(yt, yp),
        "macro_f1": f1_score(yt, yp, average="macro"),
        "accuracy": accuracy_score(yt, yp),
        "pred": pred,
    }


def adjudicate(
    X: np.ndarray,
    official,
    rebuilt,
    folds: np.ndarray,
    min_class_n: int = 50,
    **probe_kw,
) -> dict:
    """Which map do the features side with where two maps disagree?

    A probe is trained only on agreement samples (official == rebuilt) of the other folds and predicts the
    held-out DISAGREEMENT samples. Each is counted as siding with the official class, the rebuilt class, or
    neither. A disagreement sample is scored only if both its classes have ≥ ``min_class_n`` agreement samples
    (a class the rebuild hardly maps cannot be learned from agreement; such samples are 'unscorable')."""
    off, reb = _clean_labels(official), _clean_labels(rebuilt)
    both = (off != "") & (reb != "")
    agree = both & (off == reb)
    target = np.where(agree, off, "")
    vals, cnt = np.unique(target[target != ""], return_counts=True)
    learnable = set(vals[cnt >= min_class_n])
    # train on agreement samples of the other folds, predict the held-out disagreement samples
    pred = np.full(len(off), "", dtype=object)
    rng = np.random.default_rng(probe_kw.get("seed", 42))
    use = np.array([v in learnable for v in target])
    mt = probe_kw.pop("max_train", 40_000)
    for k in np.unique(folds):
        tr = np.flatnonzero(use & (folds != k))
        te = np.flatnonzero(both & ~agree & (folds == k))
        if len(te) == 0 or len(np.unique(target[tr])) < 2:
            continue
        if mt and len(tr) > mt:
            tr = rng.choice(tr, mt, replace=False)
        pred[te] = _fit_predict(X[tr], target[tr], X[te], **probe_kw)
    dis = both & ~agree
    scorable = dis & np.array([o in learnable and r in learnable for o, r in zip(off, reb, strict=True)])
    s = scorable & (pred != "")
    n = int(s.sum())
    side_off = int((pred[s] == off[s]).sum())
    side_reb = int((pred[s] == reb[s]).sum())
    return {
        "n_disagree": int(dis.sum()),
        "n_scored": n,
        "official": side_off / n if n else np.nan,
        "rebuilt": side_reb / n if n else np.nan,
        "neither": (n - side_off - side_reb) / n if n else np.nan,
        "pred": pred,
        "scored": s,
    }


def neighbour_pairs(r: np.ndarray, c: np.ndarray, group=None) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs (a, b) of 4-neighbours (right and down) among samples on an integer grid; ``group`` keeps
    pairs inside the same group (site / segment)."""
    r, c = np.asarray(r, np.int64), np.asarray(c, np.int64)
    g = (
        np.zeros(len(r), np.int64)
        if group is None
        else np.unique(np.asarray(group).astype(str), return_inverse=True)[1]
    )
    W = int(c.max()) + 3
    H = int(r.max()) + 3
    key = (g * H + r) * W + c
    order = np.argsort(key)
    ks = key[order]
    A, B = [], []
    for dr, dc in ((0, 1), (1, 0)):
        nk = (g * H + r + dr) * W + c + dc
        pos = np.searchsorted(ks, nk)
        pos = np.clip(pos, 0, len(ks) - 1)
        hit = ks[pos] == nk
        A.append(np.flatnonzero(hit))
        B.append(order[pos[hit]])
    return np.concatenate(A), np.concatenate(B)


def boundary_auc(X: np.ndarray, labels, a: np.ndarray, b: np.ndarray) -> dict:
    """How well feature distance between neighbours marks the boundaries of a reference map.

    Pairs with both labels known; boundary = labels differ. AUC of ‖X_a − X_b‖ (standardised features)
    for separating boundary from interior pairs (0.5 = no relation)."""
    from sklearn.metrics import roc_auc_score

    lab = _clean_labels(labels)
    ok = (lab[a] != "") & (lab[b] != "")
    a, b = a[ok], b[ok]
    is_b = lab[a] != lab[b]
    if is_b.all() or (~is_b).all():
        return {
            "pairs": int(len(a)),
            "boundary_share": float(is_b.mean()) if len(a) else np.nan,
            "auc": np.nan,
        }
    Z = (X - X.mean(0)) / (X.std(0) + 1e-6)
    dist = np.linalg.norm(Z[a] - Z[b], axis=1)
    return {
        "pairs": int(len(a)),
        "boundary_share": float(is_b.mean()),
        "auc": float(roc_auc_score(is_b, dist)),
    }
