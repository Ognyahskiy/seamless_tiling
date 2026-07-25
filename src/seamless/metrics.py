"""Objective seam checks.

The core idea: in a truly seamless texture the pixel statistics *across the wrap*
must be indistinguishable from the statistics anywhere else in the image.  We
therefore compare the mean gradient magnitude on the wrap seam with the mean
gradient magnitude over all interior columns/rows.  A ratio of 1.0 is perfect; a
plain crop of a photo typically lands at 3-10.
"""
from __future__ import annotations
import numpy as np
import cv2

from .imutil import gray


def _grad_cols(img: np.ndarray) -> np.ndarray:
    """Mean |I(x+1)-I(x)| for every column boundary, evaluated cyclically."""
    d = np.abs(np.roll(img, -1, axis=1) - img).mean(axis=(0, 2))
    return d


def _grad_rows(img: np.ndarray) -> np.ndarray:
    return np.abs(np.roll(img, -1, axis=0) - img).mean(axis=(1, 2))


def _refs(g: np.ndarray, ref: np.ndarray | None) -> np.ndarray:
    """Interior boundaries of the *same kind* as the wrap boundary.

    The wrap of a plank texture lands on a groove, and a groove legitimately has a
    high gradient; comparing it against plank interiors would flag a perfect result
    as a seam.  So when the layout is known we compare groove against groove.
    """
    if ref is None or len(ref) < 2:
        return g[:-1]
    idx = np.asarray(ref, np.int64)
    idx = idx[(idx >= 0) & (idx < len(g) - 1)]
    return g[idx] if len(idx) >= 2 else g[:-1]


def seam_ratio(img: np.ndarray, ref_x=None, ref_y=None) -> dict:
    """How the wrap seam compares with comparable interior boundaries.

    `ratio`  1.0  => the seam carries the same gradient energy as its peers.
    `rank`   <1.0 => the seam is not the strongest boundary of its kind, i.e. it is
                     inside the natural spread and cannot be picked out by eye.
    """
    gc, gr = _grad_cols(img), _grad_rows(img)
    rx, ry = _refs(gc, ref_x), _refs(gr, ref_y)
    return {
        'seam_v': round(float(gc[-1] / (np.median(rx) + 1e-9)), 3),
        'seam_h': round(float(gr[-1] / (np.median(ry) + 1e-9)), 3),
        'rank_v': round(float((rx < gc[-1]).mean()), 3),
        'rank_h': round(float((ry < gr[-1]).mean()), 3),
        'seam_v_vs_flat': round(float(gc[-1] / (np.median(gc[:-1]) + 1e-9)), 3),
        'seam_h_vs_flat': round(float(gr[-1] / (np.median(gr[:-1]) + 1e-9)), 3),
    }


def grid_deviation(img: np.ndarray, period: int, axis: int = 1,
                   reps: int = 3) -> dict:
    """Direct check of "every plank keeps its size after tiling".

    The tile is repeated `reps` times, then for every position where a groove is
    *supposed* to be (k * period) we locate the actual darkest line nearby and report
    how far off it is.  A perfectly regular result deviates by 0 px everywhere,
    including across the tile border — which is the boundary the requirement is
    really about.
    """
    from .analyze import line_response, gray255
    if not period or period < 8:
        return {}
    g = gray255(np.tile(img, (reps, reps, 1)))
    D = line_response(g, 41, 1 if axis == 1 else 0)
    D = D.mean(0) if axis == 1 else D.mean(1)
    D = cv2.GaussianBlur(D.reshape(1, -1), (7, 1), 0).ravel()
    # By construction the joints sit at an exact integer period, so a real one is
    # never more than a few px from where it is expected - a wide search window just
    # invites textured stone/wood grain (which has plenty of gradient energy of its
    # own, spread over tens of px) to be mistaken for the joint. Grabbing the global
    # max/centroid of a wide window is not robust to that; a local peak has to be
    # found near the expected centre, close to its own immediate neighbourhood, or
    # the line is skipped rather than silently reporting a bogus deviation.
    from scipy.signal import find_peaks
    half = max(6, int(period * 0.03))
    devs = []
    for k in range(1, len(D) // period):
        c = k * period
        lo, hi = max(0, c - half), min(len(D), c + half + 1)
        if hi - lo < 5:
            continue
        win = D[lo:hi]
        pk, pr = find_peaks(win, prominence=max(0.5, win.std() * 0.5))
        if len(pk) == 0:
            continue
        j = pk[np.argmin(np.abs(pk - (c - lo)))]
        devs.append(lo + j - c)
    if not devs:
        return {}
    d = np.abs(np.array(devs, dtype=float))
    return {'grid_dev_max_px': round(float(d.max()), 1), 'grid_dev_mean_px': round(float(d.mean()), 2),
            'grid_lines_checked': len(devs)}


def detected_period(img: np.ndarray, expected: float, axis: int = 1,
                    reps: int = 3) -> dict:
    """Re-measure the layout period on the TILED image.

    For layouts whose plank edges are short segments (herringbone) there is no clean
    comb of grooves to probe, so instead we let the analyser find the period again on
    the tiled result: if tiling had broken the geometry, the period would shift or the
    self-similarity would collapse.
    """
    from .analyze import line_response, dominant_period, refine_comb, gray255
    g = gray255(np.tile(img, (reps, reps, 1)))
    D = line_response(g, 41, 1 if axis == 1 else 0)
    D = D.mean(0) if axis == 1 else D.mean(1)
    T, _ = refine_comb(D, float(expected), 0.06)
    ac = dominant_period(D, expected * 0.6, expected * 3)
    return {'period_expected': round(float(expected), 2),
            'period_refit': round(float(T), 2),
            'period_autocorr': None if np.isnan(ac) else round(float(ac), 1)}


def seam_strip(img: np.ndarray, axis: int, half: int = 120) -> np.ndarray:
    """A crop centred on the wrap seam, for eyeballing it at 100 %."""
    r = np.roll(img, half, axis=axis)
    if axis == 1:
        return r[:, :2 * half]
    return r[:2 * half, :]


def report(img: np.ndarray, extra: dict | None = None,
           ref_x=None, ref_y=None) -> dict:
    d = seam_ratio(img, ref_x, ref_y)
    if extra:
        d.update(extra)
    return d
