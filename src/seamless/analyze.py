"""Structure analysis: find the *construction grid* of the floor decor.

Everything downstream depends on these numbers, so the detectors are deliberately
conservative: a "line" is only accepted when it is dark over the whole span it is
supposed to cross (a real groove / butt joint), which rejects wood grain.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import cv2

from .imutil import gray


def gray255(img: np.ndarray) -> np.ndarray:
    """Analysis works in 0..255 units so that every threshold below is in
    familiar 8-bit levels regardless of the working float range."""
    g = gray(img)
    return g * 255.0 if g.max() <= 1.5 else g


# ----------------------------------------------------------------- line response
def line_response(g: np.ndarray, k: int = 41, axis: int = 1) -> np.ndarray:
    """How much darker a pixel is than its neighbourhood *across* a line.

    axis=1 -> response of vertical lines, axis=0 -> horizontal lines.
    """
    ker = (k, 1) if axis == 1 else (1, k)
    return np.clip(cv2.blur(g, ker) - g, 0, None)


def _smooth1(v: np.ndarray, k: int = 7) -> np.ndarray:
    return cv2.GaussianBlur(v.reshape(1, -1), (k, 1), 0).ravel()


def dominant_period(D: np.ndarray, lo: float, hi: float) -> float:
    """Strongest self-similarity lag of a 1-D line-response profile."""
    from scipy.signal import find_peaks
    x = _smooth1(D)
    x = x - x.mean()
    n = len(x)
    F = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(F * np.conj(F))[:n]
    ac /= ac[0] + 1e-9
    lo_i, hi_i = int(lo), min(int(hi), n - 1)
    pk, pr = find_peaks(ac[:hi_i], prominence=0.01, distance=max(8, lo_i // 3))
    pk = pk[pk >= lo_i]
    if len(pk) == 0:
        return float('nan')
    vals = ac[pk]
    best = pk[int(np.argmax(vals))]
    # prefer the fundamental if a sub-multiple is nearly as strong
    for d in (2, 3):
        cand = pk[(pk > best / d - 6) & (pk < best / d + 6)]
        if len(cand) and ac[cand].max() > 0.7 * ac[best]:
            best = cand[int(np.argmax(ac[cand]))]
    return float(best)


def refine_comb(D: np.ndarray, T0: float, span: float = 0.12) -> tuple[float, float]:
    """Least-squares-ish fit of an evenly spaced comb  x_i = phase + i*T  to `D`."""
    W = len(D)
    x = _smooth1(D)
    x = (x - x.mean()) / (x.std() + 1e-9)
    best, best_s = (T0, 0.0), -1e9
    for T in np.arange(T0 * (1 - span), T0 * (1 + span) + 1e-9, 0.05):
        n = int(np.ceil(W / T)) + 1
        phs = np.arange(0, T, 0.5)
        idx = np.round(phs[:, None] + np.arange(n)[None, :] * T).astype(int)
        m = (idx >= 0) & (idx < W)
        vals = np.where(m, x[np.clip(idx, 0, W - 1)], 0.0)
        sc = vals.sum(1) / np.maximum(m.sum(1), 1)
        j = int(np.argmax(sc))
        if sc[j] > best_s:
            best, best_s = (float(T), float(phs[j])), float(sc[j])
    return best


# ------------------------------------------------------------------------- skew
def estimate_skew(img: np.ndarray, rng: float = 1.5, step: float = 0.05) -> float:
    """Small rotation (deg) that makes the grooves exactly axis aligned."""
    g = gray255(img)
    h, w = g.shape
    m = int(min(h, w) * 0.12)
    best, best_s = 0.0, -1e9
    for a in np.arange(-rng, rng + 1e-9, step):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), float(a), 1.0)
        r = cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT)[m:-m, m:-m]
        s = line_response(r, 41, 1).mean(0).std() + line_response(r, 41, 0).mean(1).std()
        if s > best_s:
            best, best_s = float(a), float(s)
    return best


def rotate(img: np.ndarray, ang: float) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), float(ang), 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REFLECT)


# ----------------------------------------------------------------- line finding
def spanning_lines(resp: np.ndarray, axis: int, pct: float = 20.0,
                   prom: float = 3.0, min_dist: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """Positions of lines that are dark along their *whole* extent.

    Wood grain produces a high mean response but a low percentile response, because it
    never covers the full span; a real groove / butt joint covers all of it.
    """
    from scipy.signal import find_peaks
    p = np.percentile(resp, pct, axis=1 if axis == 0 else 0)
    p = cv2.GaussianBlur(p.reshape(-1, 1), (1, 5), 0).ravel()
    pk, pr = find_peaks(p, prominence=prom * 0.5, distance=min_dist)
    keep = pr['prominences'] >= prom
    return pk[keep], pr['prominences'][keep]


# ---------------------------------------------------------------------- results
@dataclass
class Groove:
    """Averaged cross-section of a construction joint, as a multiplicative shading."""
    radius: int
    profile: np.ndarray          # (2*radius+1, 3) multiplier, 1.0 == plank surface

    def as_lut(self, dist: np.ndarray) -> np.ndarray:
        """Shading for a field of distances-to-nearest-plank-edge (0 == on the edge)."""
        r = self.radius
        t = np.clip(dist, 0, r)
        idx = np.clip(r + t, 0, 2 * r).astype(np.int32)
        return self.profile[idx]


@dataclass
class Structure:
    kind: str                       # 'plank' | 'grid' | 'herringbone'
    skew: float = 0.0               # deg, applied before everything else
    plank_w: float = 0.0            # across-grain size, px
    plank_l: float = 0.0            # along-grain size, px (0 => unknown / larger than scan)
    x0: float = 0.0                 # phase of the across-grain grid
    y0: float = 0.0
    joints: dict = field(default_factory=dict)   # column index -> [y, ...]
    free_runs: list = field(default_factory=list)  # (x_left, y_top, y_bottom) joint-free
    groove: Groove | None = None
    joint_groove: Groove | None = None
    notes: list = field(default_factory=list)


# ------------------------------------------------------------------- classifier
def classify(img: np.ndarray) -> str:
    g = gray255(img)
    h, w = g.shape
    m = int(min(h, w) * 0.18)
    def strength(a):
        r = rotate(g, a)[m:-m, m:-m]
        return line_response(r, 31, 1).mean(0).std() + line_response(r, 31, 0).mean(1).std()
    s0, s45 = strength(0.0), max(strength(45.0), strength(-45.0))
    if s45 > 1.35 * s0:
        return 'herringbone'
    # full-width horizontal lines => rectangular grid of tiles, not staggered planks
    resp_h = line_response(g, 41, 0)
    ys, _ = spanning_lines(resp_h, 0, pct=20, prom=2.5, min_dist=int(min(h, w) * 0.1))
    return 'grid' if len(ys) >= 2 else 'plank'


# ------------------------------------------------------------- groove extraction
def extract_groove(img: np.ndarray, positions: np.ndarray, axis: int,
                   radius: int, span: slice = slice(None)) -> Groove:
    """Average multiplicative cross-section over a set of detected joint positions."""
    prof = []
    for p in positions:
        p = int(round(p))
        if p - radius - 4 < 0:
            continue
        if axis == 1 and p + radius + 5 > img.shape[1]:
            continue
        if axis == 0 and p + radius + 5 > img.shape[0]:
            continue
        band = (img[span, p - radius:p + radius + 1] if axis == 1
                else img[p - radius:p + radius + 1, span].transpose(1, 0, 2))
        prof.append(band.mean(0))
    if not prof:
        return Groove(radius, np.ones((2 * radius + 1, 3), np.float32))
    q = np.median(np.stack(prof), 0)                       # (2r+1, 3)
    ref = 0.5 * (q[:3].mean(0) + q[-3:].mean(0))           # plank surface level
    q = q / np.maximum(ref, 1e-4)
    q = cv2.GaussianBlur(q.reshape(-1, 1, 3), (1, 3), 0).reshape(-1, 3)
    q[:2] = 1.0
    q[-2:] = 1.0
    return Groove(radius, q.astype(np.float32))
