"""Reference methods, implemented so the report can compare against real output
rather than against a description of them."""
from __future__ import annotations
import numpy as np
import cv2

from .imutil import gray, laplacian_blend, min_error_cut


def mirror_tile(img: np.ndarray) -> np.ndarray:
    """4-way mirror. Trivially seamless, but adds mirror symmetry the eye picks up
    immediately, and doubles every plank across the mirror axis."""
    top = np.concatenate([img, img[:, ::-1]], 1)
    return np.concatenate([top, top[::-1]], 0)


def offset_feather(img: np.ndarray, band_frac: float = 0.18) -> np.ndarray:
    """'Offset by half, cross-fade the cross' — the classic quick fix."""
    h, w = img.shape[:2]
    a = np.roll(np.roll(img, h // 2, 0), w // 2, 1)
    bw = max(4, int(w * band_frac))
    bh = max(4, int(h * band_frac))
    out = a.copy()
    # vertical seam sits at x = w//2 in the rolled image
    ramp = np.linspace(0, 1, 2 * bw, dtype=np.float32)[None, :, None]
    x0 = w // 2 - bw
    left = a[:, x0:x0 + 2 * bw]
    right = np.roll(a, -w // 2, 1)[:, x0:x0 + 2 * bw]
    out[:, x0:x0 + 2 * bw] = left * (1 - ramp) + right * ramp
    ramp = np.linspace(0, 1, 2 * bh, dtype=np.float32)[:, None, None]
    y0 = h // 2 - bh
    top = out[y0:y0 + 2 * bh]
    bot = np.roll(out, -h // 2, 0)[y0:y0 + 2 * bh]
    out[y0:y0 + 2 * bh] = top * (1 - ramp) + bot * ramp
    return np.clip(out, 0, 1)


def offset_quilt(img: np.ndarray, band_frac: float = 0.18, levels: int = 6) -> np.ndarray:
    """Offset, then repair the cross with an Efros-Freeman minimum-error cut plus a
    multi-band blend — the strongest purely image-based method we tried."""
    h, w = img.shape[:2]
    a = np.roll(np.roll(img, h // 2, 0), w // 2, 1)
    b = np.roll(a, w // 2, 1)                      # same picture, seam elsewhere
    bw = max(8, int(w * band_frac))
    x0, x1 = w // 2 - bw, w // 2 + bw
    err = ((gray(a[:, x0:x1]) - gray(b[:, x0:x1])) ** 2).astype(np.float64)
    m = min_error_cut(err).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 2.0)
    mask = np.ones((h, w), np.float32)
    mask[:, x0:x1] = m
    out = laplacian_blend(a, b, mask, levels)

    c = np.roll(out, h // 2, 0)
    bh = max(8, int(h * band_frac))
    y0, y1 = h // 2 - bh, h // 2 + bh
    err = ((gray(out[y0:y1]) - gray(c[y0:y1])) ** 2).astype(np.float64).T
    m = min_error_cut(err).astype(np.float32).T
    m = cv2.GaussianBlur(m, (0, 0), 2.0)
    mask = np.ones((h, w), np.float32)
    mask[y0:y1] = m
    out = laplacian_blend(out, c, mask, levels)
    return np.clip(out, 0, 1)


def frequency_wrap(img: np.ndarray, sigma_frac: float = 0.06) -> np.ndarray:
    """Make only the low frequencies wrap (high frequencies are already 'stochastic
    enough'): low band replaced by its periodic reconstruction, detail kept."""
    h, w = img.shape[:2]
    s = max(4.0, sigma_frac * min(h, w))
    lo = cv2.GaussianBlur(img, (0, 0), s, borderType=cv2.BORDER_REFLECT)
    hi = img - lo
    # cv2 has no BORDER_WRAP for separable filters: tile 3x3 and take the centre
    big = np.tile(img, (3, 3, 1))
    lo_w = cv2.GaussianBlur(big, (0, 0), s)[h:2 * h, w:2 * w]
    return np.clip(lo_w + hi, 0, 1)
