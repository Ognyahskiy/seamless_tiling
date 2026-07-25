"""Texture supply + rendering.

Two rasterisers, both of which touch the source exactly once:

* rotated layouts (herringbone) use a single inverse map — for every output pixel we
  know its plank and the position inside it, so the source pixel is computed directly
  and read with one Lanczos-4 `remap`, with the 45-degree rotation and the de-skew
  already folded in;
* axis-aligned layouts build explicit plank textures first and then gather them with
  integer indexing, which costs no image quality at all.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import cv2

from .imutil import remap, gray, laplacian_blend, min_error_cut
from .analyze import Groove
from .layout import Located


@dataclass
class Patch:
    """Affine map from plank-local (u along length, v across width) to source pixels."""
    ox: float; oy: float
    dux: float; duy: float
    dvx: float; dvy: float
    group: str = ''          # identity of the physical plank this came from
    flip: str = ''

    def as_row(self):
        return (self.ox, self.oy, self.dux, self.duy, self.dvx, self.dvy)

    def flipped(self, along: bool, across: bool, L: float, W: float) -> 'Patch':
        ox, oy = self.ox, self.oy
        dux, duy, dvx, dvy = self.dux, self.duy, self.dvx, self.dvy
        tag = self.flip
        if along:
            ox += dux * L; oy += duy * L; dux, duy = -dux, -duy; tag += 'U'
        if across:
            ox += dvx * W; oy += dvy * W; dvx, dvy = -dvx, -dvy; tag += 'V'
        return Patch(ox, oy, dux, duy, dvx, dvy, self.group, tag)


# ------------------------------------------------------------------- assignment
def assign_patches(n_planks: int, patches: list[Patch], neighbours,
                   seed: int = 0) -> np.ndarray:
    """Greedy: never put two pieces of the same physical plank next to each other,
    and spread the usage of the available source planks evenly."""
    rng = np.random.default_rng(seed)
    groups = [p.group for p in patches]
    used: dict[str, int] = {}
    out = np.full(n_planks, -1, np.int32)
    order = list(range(n_planks))
    for pl in order:
        nb_groups = {groups[out[q]] for q in neighbours(pl) if out[q] >= 0}
        nb_full = {(groups[out[q]], patches[out[q]].flip) for q in neighbours(pl) if out[q] >= 0}
        cost = np.array([
            8.0 * (g in nb_groups)
            + 3.0 * ((g, patches[i].flip) in nb_full)
            + 1.0 * used.get(g, 0)
            + 0.3 * rng.random()
            for i, g in enumerate(groups)])
        pick = int(np.argmin(cost))
        out[pl] = pick
        used[groups[pick]] = used.get(groups[pick], 0) + 1
    return out


# ---------------------------------------------------------------------- render
def render(src: np.ndarray, layout, patches: list[Patch], assign: np.ndarray,
           groove_across: Groove | None, groove_along: Groove | None,
           post_affine: np.ndarray | None = None) -> np.ndarray:
    """`post_affine` (2x3) maps the analysis frame back to raw source pixels, so the
    de-skew rotation costs no extra resampling step."""
    Ht, Wt = layout.size
    Y, X = np.mgrid[0:Ht, 0:Wt].astype(np.float32)
    loc: Located = layout.locate(X + 0.5, Y + 0.5)
    P = np.array([p.as_row() for p in patches], np.float32)[assign]     # (n_planks, 6)
    ox, oy, dux, duy, dvx, dvy = [P[:, i][loc.pid] for i in range(6)]
    sx = ox + dux * loc.u + dvx * loc.v
    sy = oy + duy * loc.u + dvy * loc.v
    if post_affine is not None:
        a = post_affine
        sx, sy = (a[0, 0] * sx + a[0, 1] * sy + a[0, 2],
                  a[1, 0] * sx + a[1, 1] * sy + a[1, 2])
    out = remap(src, sx, sy)

    L, W = loc.L, loc.Wp
    if groove_across is not None:
        d = np.minimum(loc.v, W - loc.v)
        out = out * groove_across.as_lut(d)
    if groove_along is not None:
        d = np.minimum(loc.u, L - loc.u)
        out = out * groove_along.as_lut(d)
    return np.clip(out, 0, 1)


# ----------------------------------------------------- source patch enumeration
def cell_patches(cw_f: float, ch_f: float, cw: int, ch: int,
                 gx: np.ndarray, gy: np.ndarray, shape) -> list[Patch]:
    """Whole cells of a rectangular grid (stone / ceramic decors)."""
    H, W = shape[:2]
    out = []
    for i, x in enumerate(gx[:-1]):
        for j, y in enumerate(gy[:-1]):
            if x < 0 or y < 0 or x + cw_f > W or y + ch_f > H:
                continue
            base = Patch(float(x), float(y), 0.0, ch_f / ch, cw_f / cw, 0.0,
                         group=f'g{i}_{j}')
            for along in (False, True):
                for across in (False, True):
                    out.append(base.flipped(along, across, ch, cw))
    return out


def herringbone_patches(Minv: np.ndarray, Wp: float, L: float,
                        ox: float, oy: float, rot_shape, margin: float = 8.0
                        ) -> list[Patch]:
    """Source planks of a herringbone decor, expressed directly in original pixels."""
    H, W = rot_shape[:2]
    e = np.array([Minv[0, 0], Minv[1, 0]])          # rotated +a  -> original
    f = np.array([Minv[0, 1], Minv[1, 1]])          # rotated +b  -> original
    def to_src(a, b):
        return (Minv[0, 0] * a + Minv[0, 1] * b + Minv[0, 2],
                Minv[1, 0] * a + Minv[1, 1] * b + Minv[1, 2])
    out = []
    k = int(round(L / Wp))
    for m in range(-2, int(W / (2 * L)) + 3):
        for n in range(-int(2 * W / Wp) - 2, int(2 * H / Wp) + 3):
            px = ox + m * 2 * L - n * Wp
            py = oy + n * Wp
            rects = [((px, py), e, f, 'H'), ((px + L, py), f, e, 'V')]
            for (a0, b0), du, dv, tag in rects:
                # keep only planks fully inside the valid (non-border) area
                corners = [(a0, b0), (a0 + (L if tag == 'H' else Wp), b0),
                           (a0, b0 + (Wp if tag == 'H' else L)),
                           (a0 + (L if tag == 'H' else Wp), b0 + (Wp if tag == 'H' else L))]
                if any(not (margin < ca < W - margin and margin < cb < H - margin)
                       for ca, cb in corners):
                    continue
                sxy = to_src(a0, b0)
                base = Patch(sxy[0], sxy[1], du[0], du[1], dv[0], dv[1],
                             group=f'{tag}{m}_{n}')
                for along in (False, True):
                    for across in (False, True):
                        out.append(base.flipped(along, across, L, Wp))
    return out


# =============================================================================
#  Plank atlas: axis-aligned decors are assembled as explicit L x w textures.
#  This buys two things over the direct inverse map: a plank may be longer than
#  anything contiguous in the scan (assembled with a minimum-error cut), and the
#  final rasterisation is a pure integer gather, so it costs no image quality.
# =============================================================================
def _reflect(i: np.ndarray, n: int) -> np.ndarray:
    """BORDER_REFLECT_101 index mapping."""
    p = 2 * n - 2
    i = np.abs(i) % max(p, 1)
    return np.where(i >= n, p - i, i)


def sample_strip(src: np.ndarray, x_left: float, y_top: float, length: int,
                 w_i: int, sx: float, post: np.ndarray | None) -> np.ndarray:
    """One read of a full-width source column run -> (length, w_i, 3).

    When the scan needs no de-skew, the read is snapped to whole pixels and becomes a
    pure integer gather.  That matters a lot: a half-pixel Lanczos-4 shift costs ~24 %
    of the Laplacian energy on the sharpest of these scans (bicubic would cost 38 %).
    The price of snapping is that a groove centre may sit up to half a pixel off, which
    is invisible in a groove more than ten pixels wide.
    """
    if post is None and abs(sx - 1.0) < 0.01:
        H, W = src.shape[:2]
        yi = _reflect(int(round(y_top)) + np.arange(length), H)[:, None]
        xi = _reflect(int(round(x_left)) + np.arange(w_i), W)[None, :]
        return src[yi, xi]

    u = np.arange(length, dtype=np.float32)[:, None]
    v = (np.arange(w_i, dtype=np.float32)[None, :] + 0.5) * sx - 0.5
    mx = x_left + v + 0.0 * u
    my = y_top + u + 0.0 * v
    if post is not None:
        mx, my = (post[0, 0] * mx + post[0, 1] * my + post[0, 2],
                  post[1, 0] * mx + post[1, 1] * my + post[1, 2])
    return remap(src, mx, my)


def sample_cell(src: np.ndarray, x: float, y: float, ch_f: float, cw_f: float,
                ch: int, cw: int, post: np.ndarray | None) -> np.ndarray:
    """One read of a `ch x cw` grid cell starting at the float corner (x, y)."""
    u = (np.arange(ch, dtype=np.float32)[:, None] + 0.5) * (ch_f / ch) - 0.5
    v = (np.arange(cw, dtype=np.float32)[None, :] + 0.5) * (cw_f / cw) - 0.5
    mx = x + v + 0.0 * u
    my = y + u + 0.0 * v
    if post is not None:
        mx, my = (post[0, 0] * mx + post[0, 1] * my + post[0, 2],
                  post[1, 0] * mx + post[1, 1] * my + post[1, 2])
    return remap(src, mx, my)


def equalize_cells(atlas: dict[str, np.ndarray], trim_frac: float = 0.15,
                   gain_limit: float = 0.16) -> dict[str, np.ndarray]:
    """Remove residual low-frequency shading between reused source cells.

    The whole-image illumination correction (`imutil.illumination_field`) is a
    smooth low-order polynomial and cannot fully absorb a scanner's edge falloff; a
    cell cropped near the border of the scan can end up a few percent darker than
    one cropped near the centre. With only a handful of unique cells being repeated
    across a tile, that residual difference stops looking like noise and reads as a
    faint but regular banding pattern once tiled. Each cell's mean colour (measured
    away from its border, where the joint bevel would bias it) is pulled towards the
    cross-cell median; `gain_limit` caps the correction so genuine per-cell colour
    variation in the material is not flattened away, only the shared scan bias.
    """
    keys = list(atlas)
    means = []
    for k in keys:
        c = atlas[k]
        h, w = c.shape[:2]
        ty, tx = int(h * trim_frac), int(w * trim_frac)
        means.append(c[ty:h - ty, tx:w - tx].mean(axis=(0, 1)))
    means = np.stack(means)
    ref = np.median(means, axis=0)
    out = {}
    for k, m in zip(keys, means):
        gain = np.clip(ref / np.maximum(m, 1e-4), 1 - gain_limit, 1 + gain_limit)
        out[k] = np.clip(atlas[k] * gain[None, None, :], 0, 1).astype(np.float32)
    return out


def normalize_cell_border(cell: np.ndarray, groove: Groove, feather: int) -> np.ndarray:
    """Replace each cell's own bevel with one shared, canonical one.

    A cell is cropped exactly at the true joint centre on all four sides, so two
    neighbouring cells' halves should combine into one continuous joint - the same
    trick that makes plank grooves free (`pipeline._build_plank`). It relies on every
    physical joint looking alike; on this decor it does not; the printed highlight
    that runs alongside each groove sits at a slightly different offset on different
    physical tiles (confirmed by profiling a real joint - a ~15 px swing). Two
    *different* physical cells placed side by side then show two mismatched
    highlights near the same seam, which reads as a faint double line.

    Fix: blur away each cell's own near-border detail (it is exactly the thing that
    does not match its neighbour) and fade in `groove`'s multiplicative profile,
    averaged from many real joints, over the same band. Every seam in the output then
    carries the one shared, correctly centred bevel instead of two competing ones.
    """
    h, w = cell.shape[:2]
    r = groove.radius
    band = max(feather, r + 2)
    blurred = cv2.GaussianBlur(cell, (0, 0), max(2.0, band * 0.4))
    uu = np.minimum(np.arange(h), h - 1 - np.arange(h)).astype(np.float32)[:, None]
    vv = np.minimum(np.arange(w), w - 1 - np.arange(w)).astype(np.float32)[None, :]
    d = np.minimum(uu, vv)
    mix = np.clip(1.0 - d / band, 0.0, 1.0) ** 2
    out = cell * (1 - mix[..., None]) + blurred * mix[..., None]
    out = out * groove.as_lut(np.minimum(d, r))
    return np.clip(out, 0, 1).astype(np.float32)


def splice(a: np.ndarray, b: np.ndarray, ov: int, levels: int = 3) -> np.ndarray:
    """Stack `a` over `b` with `ov` rows of overlap, cut along the path of least
    visual difference and merged with a Laplacian pyramid."""
    la, lb, w = a.shape[0], b.shape[0], a.shape[1]
    total = la + lb - ov
    ca = np.zeros((total, w, 3), np.float32); ca[:la] = a; ca[la:] = b[ov:]
    cb = np.zeros((total, w, 3), np.float32); cb[la - ov:] = b; cb[:la - ov] = a[:la - ov]
    err = ((gray(a[la - ov:]) - gray(b[:ov])) ** 2).T.astype(np.float64)   # (w, ov)
    m = min_error_cut(err).T.astype(np.float32)                            # (ov, w)
    m = cv2.GaussianBlur(m, (0, 0), 1.5)
    mask = np.ones((total, w), np.float32)
    mask[la - ov:la] = m
    mask[la:] = 0.0
    return laplacian_blend(ca, cb, mask, levels)


def assemble_plank(strips: dict, key: str, off: int, L: int,
                   rng: np.random.Generator, ov_frac: float = 0.10,
                   cell_frac: tuple[float, float] = (0.2, 0.38)) -> np.ndarray:
    """A texture exactly `L` long, built as a patchwork of standardised cells.

    Only a handful of joint-free physical planks exist in most scans (4-6 here), far
    fewer than the number of plank slots in a tile (10+). Taking one of them whole
    means the *same* grain figure (a knot, a streak) reappears identically a few
    boards apart, which reads as an obvious repeat even though every seam is
    geometrically perfect. Capping the initial cell at a random fraction of `L` forces
    the splicing loop below to always pull in material from at least one *other*
    physical plank, so every output board is a unique combination even though the
    source library is small — this is the "standardised cells, reassembled by
    structure" idea, just applied unconditionally rather than only to fill a gap.
    """
    cell_cap = int(rng.uniform(*cell_frac) * L)
    cur = strips[key][off:off + min(cell_cap, L)]
    n_pieces = 1
    if cur.shape[0] >= L:
        return cur[:L], n_pieces
    others = [k for k in strips if k != key] or list(strips)
    guard = 0
    while cur.shape[0] < L and guard < 6:
        guard += 1
        need = L - cur.shape[0]
        ov = int(max(24, min(ov_frac * L, cur.shape[0] * 0.6)))
        best = None
        tail = cur[-ov:]
        for k in others:
            s = strips[k]
            for flip in (False, True):
                cand = s[::-1] if flip else s
                if cand.shape[0] < ov + 16:
                    continue
                lim = cand.shape[0] - ov - need
                starts = ([0] if lim <= 0 else
                          list(rng.integers(0, lim + 1, size=min(12, lim + 1))) + [0, lim])
                for st in starts:
                    piece = cand[int(st):int(st) + ov + need]
                    if piece.shape[0] < ov + 8:
                        continue
                    d = float(np.mean((gray(tail) - gray(piece[:ov])) ** 2))
                    if best is None or d < best[0]:
                        best = (d, piece)
        if best is None:
            break
        cur = splice(cur, best[1], min(ov, best[1].shape[0] - 1))
        n_pieces += 1
    if cur.shape[0] < L:                       # last resort: mirror-extend
        pad = cur[::-1][:L - cur.shape[0]]
        cur = np.concatenate([cur, pad], 0)
    return cur[:L], n_pieces


def render_atlas(atlas: np.ndarray, layout, assign: np.ndarray,
                 groove_along: Groove | None) -> np.ndarray:
    """Integer gather — the atlas is already in output pixel space."""
    Ht, Wt = layout.size
    Y, X = np.mgrid[0:Ht, 0:Wt]
    loc = layout.locate(X.astype(np.float32), Y.astype(np.float32))
    iu = np.clip(loc.u.astype(np.int32), 0, atlas.shape[1] - 1)
    iv = np.clip(loc.v.astype(np.int32), 0, atlas.shape[2] - 1)
    out = atlas[assign[loc.pid], iu, iv]
    if groove_along is not None:
        d = np.minimum(loc.u, loc.L - loc.u)
        out = out * groove_along.as_lut(d)
    return np.clip(out, 0, 1)
