"""Dense sliding-window features from a frozen patch encoder (EXP005).

A ViT gives one token per 16×16-pixel patch (480 m at 30 m). Running the encoder ``(P / stride)²`` times on
copies of the image shifted by ``stride`` pixels gives one token every ``stride`` pixels: a feature map at
``stride`` × 30 m spacing in which every feature still describes a 16-pixel (480 m) window, now centred on its
own cell. Nothing is trained: this is still the frozen encoder.

Geometry: dense cell ``(i, j)`` covers original pixels ``[stride·i, stride·(i+1))``; its feature is the token
of the window that starts at pixel ``stride·i − pad0`` with ``pad0 = P/2 − stride/2`` (window centre = cell
centre).

Pure numpy; the encoder is passed in as a function, so the alignment is testable without torch.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def dense_geometry(H: int, W: int, stride: int = 4, P: int = 16) -> tuple[int, int, int]:
    """Dense grid size ``(Hc, Wc)`` and the window offset ``pad0`` (pixels) for an ``H × W`` image."""
    if P % stride:
        raise ValueError(f"stride {stride} must divide the patch size {P}")
    return -(-H // stride), -(-W // stride), P // 2 - stride // 2


def dense_transform(transform, stride: int):
    """Affine transform of the dense grid (each cell = ``stride × stride`` source pixels)."""
    from affine import Affine

    return transform * Affine.scale(stride)


def _tokens_needed(n_cells: int, offset: int, stride: int, k: int) -> int:
    return -(-(n_cells - offset // stride) // k)


def dense_map(
    embed: Callable[[np.ndarray], dict],
    x: np.ndarray,
    stride: int = 4,
    tile: int = 224,
    P: int = 16,
    batch_size: int = 8,
    project: Callable[[int, np.ndarray], np.ndarray] | None = None,
    progress: Callable[[int, int], None] | None = None,
    margin: int = 0,
) -> dict:
    """Sliding-window token maps.

    ``x``: (C, T, H, W) standardised image (gaps already filled). ``embed(xb)`` takes a (B, C, T, tile, tile)
    float32 batch and returns ``{layer: (B, tile/P, tile/P, D)}`` arrays. ``project(layer, a)`` maps the last
    axis D → d (e.g. PCA) batch by batch, so full-width features are never held for the whole image.
    ``margin`` (tokens): tiles overlap and only their central ``tile/P − 2·margin`` tokens are kept, so no
    kept token sits at a tile edge with truncated context (0 = abutting tiles, as in EXP005; seams then show
    in the maps: EXP009 measured feature steps 1.5–1.9× larger across seams than inside tiles at 120 m).
    Returns ``{layer: (Hc, Wc, d)}`` float32.
    """
    C, T, H, W = x.shape
    Hc, Wc, pad0 = dense_geometry(H, W, stride, P)
    k, g = P // stride, tile // P
    keep = g - 2 * margin
    if keep < 1:
        raise ValueError(f"margin {margin} leaves no token of a {g}-token tile")
    step = keep * P
    m = margin * P
    shifts = list(range(0, P, stride))
    plan = {}
    for oy in shifts:
        for ox in shifts:
            ny, nx = _tokens_needed(Hc, oy, stride, k), _tokens_needed(Wc, ox, stride, k)
            plan[(oy, ox)] = (ny, nx, -(-ny // keep), -(-nx // keep))  # token rows/cols, tile rows/cols
    # image at (pad0 + m) in the padded array: kept token t of tile a starts at image pixel
    # oy + a·step + t·P − pad0
    need_h = max(max(oy + (th - 1) * step + tile for (oy, _), (_, _, th, _) in plan.items()), m + pad0 + H)
    need_w = max(max(ox + (tw - 1) * step + tile for (_, ox), (_, _, _, tw) in plan.items()), m + pad0 + W)
    xp = np.zeros((C, T, need_h, need_w), np.float32)
    xp[:, :, m + pad0 : m + pad0 + H, m + pad0 : m + pad0 + W] = x
    out: dict = {}
    done, total = 0, sum(th * tw for (_, _, th, tw) in plan.values())
    for (oy, ox), (ny, nx, th, tw) in plan.items():
        origins = [(oy + a * step, ox + b * step, a, b) for a in range(th) for b in range(tw)]
        grids: dict = {}
        for s in range(0, len(origins), batch_size):
            batch = origins[s : s + batch_size]
            xb = np.stack([xp[:, :, r : r + tile, c : c + tile] for r, c, _, _ in batch])
            feats = embed(xb)
            for ly, f in feats.items():
                f = np.asarray(f, np.float32)[:, margin : margin + keep, margin : margin + keep]
                if project is not None:
                    f = project(ly, f)
                if ly not in grids:
                    grids[ly] = np.zeros((th * keep, tw * keep, f.shape[-1]), np.float32)
                for n, (_, _, a, b) in enumerate(batch):
                    grids[ly][a * keep : (a + 1) * keep, b * keep : (b + 1) * keep] = f[n]
            done += len(batch)
            if progress:
                progress(done, total)
        for ly, G in grids.items():
            if ly not in out:
                out[ly] = np.zeros((Hc, Wc, G.shape[-1]), np.float32)
            out[ly][oy // stride :: k, ox // stride :: k] = G[:ny, :nx]
    return out


def _window_sums(a: np.ndarray, Hc: int, Wc: int, stride: int, P: int, pad0: int) -> np.ndarray:
    """Sum of ``a`` (H, W) over each dense cell's P×P window (zero outside the image)."""
    H, W = a.shape
    ap = np.zeros((stride * Hc + P + 1, stride * Wc + P + 1), np.float64)
    ap[1 + pad0 : 1 + pad0 + H, 1 + pad0 : 1 + pad0 + W] = a
    S = ap.cumsum(0).cumsum(1)
    r0 = np.arange(Hc) * stride
    c0 = np.arange(Wc) * stride
    return S[np.ix_(r0 + P, c0 + P)] - S[np.ix_(r0, c0 + P)] - S[np.ix_(r0 + P, c0)] + S[np.ix_(r0, c0)]


def window_valid_frac(valid: np.ndarray, stride: int = 4, P: int = 16) -> np.ndarray:
    """Share of valid pixels in each dense cell's window."""
    Hc, Wc, pad0 = dense_geometry(*valid.shape, stride, P)
    return (_window_sums(valid.astype(np.float64), Hc, Wc, stride, P, pad0) / (P * P)).astype(np.float32)


def window_means(img: np.ndarray, valid: np.ndarray, stride: int = 4, P: int = 16) -> np.ndarray:
    """Per-band mean over valid pixels of each dense cell's window: (B, H, W) → (Hc, Wc, B), NaN if none."""
    Hc, Wc, pad0 = dense_geometry(*valid.shape, stride, P)
    n = _window_sums(valid.astype(np.float64), Hc, Wc, stride, P, pad0)
    out = np.empty((Hc, Wc, img.shape[0]), np.float32)
    for b in range(img.shape[0]):
        s = _window_sums(np.where(valid, img[b], 0.0), Hc, Wc, stride, P, pad0)
        with np.errstate(all="ignore"):
            out[..., b] = np.where(n > 0, s / n, np.nan)
    return out


def cell_mean(mask: np.ndarray, stride: int = 4) -> np.ndarray:
    """Mean of a 30 m raster over each dense cell's own footprint (stride × stride pixels)."""
    H, W = mask.shape
    Hc, Wc = -(-H // stride), -(-W // stride)
    a = np.zeros((Hc * stride, Wc * stride), np.float32)
    a[:H, :W] = mask
    return a.reshape(Hc, stride, Wc, stride).mean(axis=(1, 3))


class PCA:
    """Plain PCA (numpy eigh on the covariance); fit on a sample, applied batch by batch."""

    def __init__(self, dims: int):
        self.dims = dims

    def fit(self, X: np.ndarray) -> PCA:
        X = np.asarray(X, np.float64)
        self.mean_ = X.mean(0)
        Xc = X - self.mean_
        cov = Xc.T @ Xc / max(len(X) - 1, 1)
        w, V = np.linalg.eigh(cov)
        order = np.argsort(w)[::-1][: self.dims]
        self.components_ = V[:, order].astype(np.float32)
        self.explained_variance_ratio_ = (w[order] / w.sum()).astype(np.float32)
        self.mean_ = self.mean_.astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, np.float32) - self.mean_) @ self.components_
