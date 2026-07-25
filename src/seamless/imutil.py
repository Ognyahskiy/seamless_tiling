"""Low-level image helpers shared by the analyser, the synthesiser and the baselines."""
from __future__ import annotations
import numpy as np
import cv2


# --------------------------------------------------------------------------- io
def imread(path: str) -> np.ndarray:
    """Read as float32 BGR in [0, 1] (alpha dropped — it is opaque in our inputs)."""
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    im = im[:, :, :3]
    if im.dtype == np.uint16:
        return im.astype(np.float32) / 65535.0
    return im.astype(np.float32) / 255.0


def imwrite(path: str, img: np.ndarray, max_side: int | None = None,
            quality: int = 92) -> None:
    """Write float BGR. `max_side` downscales previews so the repo stays small —
    the full-resolution deliverable (the tile itself) is always written unscaled."""
    out = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if max_side and max(out.shape[:2]) > max_side:
        k = max_side / max(out.shape[:2])
        out = cv2.resize(out, (max(1, int(out.shape[1] * k)), max(1, int(out.shape[0] * k))),
                         interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, quality]
                if path.lower().endswith(('.jpg', '.jpeg')) else [])


def gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# ------------------------------------------------------------------- shading fix
def illumination_field(img: np.ndarray, order: int = 2) -> np.ndarray:
    """Smooth multiplicative light field (vignetting / uneven scan lighting).

    A low-order 2-D polynomial is fitted to log-luminance.  It is far too smooth to
    absorb genuine plank-to-plank colour differences (those have sharp edges), but it
    does capture the scanner's gradient, which is the usual cause of a visible seam
    even when the geometry is perfect.
    """
    g = np.maximum(gray(img), 1e-4)
    h, w = g.shape
    ys, xs = np.mgrid[0:h, 0:w]
    step = max(1, min(h, w) // 256)
    Y = (ys[::step, ::step] / h - 0.5).ravel()
    X = (xs[::step, ::step] / w - 0.5).ravel()
    terms = [X ** i * Y ** j for i in range(order + 1) for j in range(order + 1 - i)]
    A = np.stack(terms, 1)
    b = np.log(g[::step, ::step]).ravel()
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    Yf = ys / h - 0.5
    Xf = xs / w - 0.5
    f = sum(c * Xf ** i * Yf ** j
            for c, (i, j) in zip(coef, [(i, j) for i in range(order + 1)
                                        for j in range(order + 1 - i)]))
    field = np.exp(f).astype(np.float32)
    return field / float(field.mean())


def flatten_illumination(img: np.ndarray, order: int = 2):
    """Divide out the smooth light field.  Returns (flat_image, field)."""
    field = illumination_field(img, order)
    return np.clip(img / field[:, :, None], 0, 4), field


# ------------------------------------------------------------------- resampling
def remap(img: np.ndarray, mx: np.ndarray, my: np.ndarray, wrap: bool = False,
          interp: int = cv2.INTER_LANCZOS4) -> np.ndarray:
    """Lanczos-4 by default: the whole pipeline resamples exactly once, and Lanczos
    keeps the MTF far closer to the source than bicubic for sub-pixel shifts."""
    border = cv2.BORDER_WRAP if wrap else cv2.BORDER_REFLECT_101
    return cv2.remap(img, mx.astype(np.float32), my.astype(np.float32),
                     interp, borderMode=border)


def sample_rect(img: np.ndarray, x0: float, y0: float, w: int, h: int,
                sx: float = 1.0, sy: float = 1.0) -> np.ndarray:
    """Bicubic crop of `w x h` output pixels starting at the float corner (x0, y0)."""
    mx = x0 + (np.arange(w, dtype=np.float32) + 0.5) * sx - 0.5
    my = y0 + (np.arange(h, dtype=np.float32) + 0.5) * sy - 0.5
    return remap(img, np.tile(mx, (h, 1)), np.repeat(my[:, None], w, 1))


# --------------------------------------------------------------------- blending
def laplacian_blend(a: np.ndarray, b: np.ndarray, mask: np.ndarray, levels: int = 6) -> np.ndarray:
    """Multi-band blend of `a` and `b`; mask==1 keeps `a`."""
    levels = max(1, min(levels, int(np.log2(min(a.shape[:2]))) - 2))
    ga, gb, gm = [a.astype(np.float32)], [b.astype(np.float32)], [mask.astype(np.float32)]
    for _ in range(levels):
        ga.append(cv2.pyrDown(ga[-1]))
        gb.append(cv2.pyrDown(gb[-1]))
        gm.append(cv2.pyrDown(gm[-1]))
    out = ga[-1] * gm[-1][..., None] + gb[-1] * (1 - gm[-1])[..., None]
    for i in range(levels - 1, -1, -1):
        sz = (ga[i].shape[1], ga[i].shape[0])
        la = ga[i] - cv2.pyrUp(ga[i + 1], dstsize=sz)
        lb = gb[i] - cv2.pyrUp(gb[i + 1], dstsize=sz)
        m = gm[i][..., None]
        out = cv2.pyrUp(out, dstsize=sz) + la * m + lb * (1 - m)
    return out


def min_error_cut(err: np.ndarray) -> np.ndarray:
    """Efros-Freeman minimum-error boundary cut.

    `err` is (H, Wov).  Returns a bool mask (H, Wov), True left of the cut.
    """
    H, W = err.shape
    acc = err.astype(np.float64).copy()
    back = np.zeros((H, W), np.int32)
    for i in range(1, H):
        left = np.r_[np.inf, acc[i - 1, :-1]]
        mid = acc[i - 1]
        right = np.r_[acc[i - 1, 1:], np.inf]
        stack = np.stack([left, mid, right])
        k = np.argmin(stack, 0)
        back[i] = k - 1
        acc[i] += stack[k, np.arange(W)]
    path = np.zeros(H, np.int32)
    path[-1] = int(np.argmin(acc[-1]))
    for i in range(H - 1, 0, -1):
        path[i - 1] = path[i] + back[i, path[i]]
    cols = np.arange(W)[None, :]
    return cols < path[:, None]


# ------------------------------------------------------------------------ tiling
def tile(img: np.ndarray, nx: int, ny: int | None = None) -> np.ndarray:
    ny = nx if ny is None else ny
    return np.tile(img, (ny, nx, 1))


def draw_label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (14 * len(text) + 20, 46), (1, 1, 1), -1)
    cv2.putText(out, text, (10, 33), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    return out
