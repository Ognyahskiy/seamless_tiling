"""End-to-end: input scan -> analysed structure -> seamless tile."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import cv2

from .imutil import gray, flatten_illumination, imwrite
from . import analyze as A
from .layout import RunningBond, Grid, Herringbone, SQ2
from .synth import (Patch, cell_patches, herringbone_patches,
                    assign_patches, render, sample_strip, sample_cell,
                    equalize_cells, normalize_cell_border, assemble_plank,
                    render_atlas)


# ------------------------------------------------------------------ small utils
def _trim_groove(gr: A.Groove, tol: float = 0.012) -> A.Groove:
    """Shrink the extracted cross-section to where it actually differs from flat."""
    d = np.abs(gr.profile - 1.0).max(1)
    idx = np.where(d > tol)[0]
    if len(idx) == 0:
        return gr
    r = int(max(np.abs(idx - gr.radius).max(), 3))
    p = gr.profile[gr.radius - r: gr.radius + r + 1].copy()
    p = 0.5 * (p + p[::-1])                       # a bevel is symmetric
    return A.Groove(r, p.astype(np.float32))


def _comb(x0: float, T: float, n_lo: int, n_hi: int) -> np.ndarray:
    return x0 + np.arange(n_lo, n_hi + 1) * T


# --------------------------------------------------------------------- analysis
@dataclass
class Analysis:
    kind: str
    skew: float
    src: np.ndarray                 # illumination-flattened, de-skewed (analysis frame)
    render_src: np.ndarray          # illumination-flattened, NOT de-skewed (raw frame)
    post: np.ndarray | None         # 2x3, analysis frame -> raw frame
    field_range: float
    params: dict


def analyse(img: np.ndarray, kind: str | None = None, deskew: bool = True,
            flatten: bool = True) -> Analysis:
    auto = kind is None
    kind = kind or A.classify(img)
    H, W = img.shape[:2]

    if flatten:
        fieldmap = illum = None
        flat_raw, fieldmap = flatten_illumination(img)
        fr = float(fieldmap.max() / fieldmap.min())
        if fr < 1.02:                      # nothing worth correcting
            flat_raw, fr = img, 1.0
    else:
        flat_raw, fr = img, 1.0

    skew = A.estimate_skew(flat_raw) if deskew else 0.0
    if abs(skew) > 0.02:
        flat = A.rotate(flat_raw, skew)
        M = cv2.getRotationMatrix2D((W / 2, H / 2), float(skew), 1.0)
        post = cv2.invertAffineTransform(M)     # analysis pixel -> raw pixel
    else:
        skew, flat, post = 0.0, flat_raw, None

    g = A.gray255(flat)
    params = (_analyse_herringbone(flat, g) if kind == 'herringbone'
              else _analyse_rect(flat, g, kind))
    if auto and kind == 'plank' and _joints_are_aligned(params['joints']):
        # every column breaks at the same height -> it is a tile grid, not a bond
        kind = 'grid'
        params = _analyse_rect(flat, g, kind)
    params['shape'] = (H, W)
    return Analysis(kind, skew, flat, flat_raw, post, fr, params)


def _joints_are_aligned(joints: dict, tol: float = 12.0, frac: float = 0.6) -> bool:
    cols = [c for c, ys in joints.items() if ys]
    if len(cols) < 2 or len(joints) < 2:
        return False
    allys = sorted(y for ys in joints.values() for y in ys)
    for y in allys:
        hit = sum(any(abs(z - y) <= tol for z in joints[c]) for c in joints)
        if hit >= max(2, frac * len(joints)):
            return True
    return False


def _analyse_rect(flat, g, kind):
    H, W = g.shape
    Dv = A.line_response(g, 41, 1).mean(0)
    Tv = A.dominant_period(Dv, 60, W / 3)
    w_f, x0 = A.refine_comb(Dv, Tv, 0.12)
    gx = _comb(x0, w_f, -1, int(np.ceil(W / w_f)) + 1)
    gx = gx[(gx > -w_f) & (gx < W + w_f)]

    resp_h = A.line_response(g, 41, 0)
    p = {'w_f': w_f, 'gx': gx}

    if kind == 'grid':
        Dh = resp_h.mean(1)
        Th = A.dominant_period(Dh, 60, H / 3)
        h_f, y0 = A.refine_comb(Dh, Th, 0.12)
        gy = _comb(y0, h_f, -1, int(np.ceil(H / h_f)) + 1)
        gy = gy[(gy > -h_f) & (gy < H + h_f)]
        p.update(h_f=h_f, gy=gy)
        rad = int(round(max(6, 0.035 * min(w_f, h_f))))
        p['groove_x'] = _trim_groove(A.extract_groove(flat, gx, 1, rad))
        p['groove_y'] = _trim_groove(A.extract_groove(flat, gy, 0, rad))
        return p

    # ---- staggered planks: find butt joints column by column
    rad = int(round(max(6, 0.035 * w_f)))
    joints, runs = {}, {}
    margin = rad + 6
    for ci in range(len(gx) - 1):
        a, b = gx[ci], gx[ci + 1]
        ai, bi = int(np.ceil(max(a, 0))), int(np.floor(min(b, W)))
        if bi - ai < 0.93 * w_f:
            continue
        strip = resp_h[:, ai + rad: bi - rad]
        ys, _ = A.spanning_lines(strip, 0, pct=20, prom=3.0,
                                 min_dist=int(max(60, 0.6 * w_f)))
        joints[ci] = ys.tolist()
        bounds = [margin] + [int(y) for y in ys] + [H - margin]
        segs = []
        for k in range(len(bounds) - 1):
            lo = bounds[k] + (margin if k > 0 else 0)
            hi = bounds[k + 1] - (margin if k + 1 < len(bounds) - 1 else 0)
            if hi - lo > 40:
                segs.append((lo, hi))
        runs[ci] = segs
    p.update(joints=joints, runs=runs)
    p['groove_x'] = _trim_groove(A.extract_groove(flat, gx, 1, rad))
    ally = [y for v in joints.values() for y in v]
    p['groove_y'] = (_trim_groove(A.extract_groove(flat, np.array(ally), 0, rad))
                     if ally else p['groove_x'])
    return p


def _analyse_herringbone(flat, g):
    H, W = g.shape
    ang = -45.0
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
    rot = cv2.warpAffine(flat, M, (W, H), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REFLECT)
    gr = A.gray255(rot)
    b = int(min(H, W) * 0.17)
    core = gr[b:H - b, b:W - b]

    Dy = A.line_response(core, 41, 0).mean(1)
    Ty = A.dominant_period(Dy, 50, H / 5)
    Wp, y0 = A.refine_comb(Dy, Ty, 0.10)
    y0 += b

    # Inside one plank row the vertical seams sit at  x = ox - n*Wp + {0, L} + m*2L,
    # so shifting each row band by +n*Wp and folding modulo 2L makes them pile up on
    # two bins, L apart.  The sharpness of that pile-up identifies k = L/Wp.
    bands, n = [], 0
    while y0 + (n + 1) * Wp < H - b:
        a0, a1 = int(y0 + n * Wp) + 10, int(y0 + (n + 1) * Wp) - 10
        if a1 - a0 > 25 and a0 > b:
            D = A.line_response(gr[a0:a1, b:W - b], 41, 1).mean(0)
            bands.append((n, (D - D.mean()) / (D.std() + 1e-9)))
        n += 1

    best_k = (None, -1e9)
    for k in range(2, 7):
        L = k * Wp
        nb = int(round(2 * L))
        acc = np.zeros(nb); cnt = np.zeros(nb) + 1e-9
        for n_i, D in bands:
            idx = np.mod(np.arange(len(D)) + b + n_i * Wp, 2 * L).astype(int) % nb
            np.add.at(acc, idx, D)
            np.add.at(cnt, idx, 1.0)
        prof = cv2.GaussianBlur((acc / cnt).reshape(1, -1), (5, 1), 0).ravel()
        half = int(round(L))
        pair = prof + np.roll(prof, -half)
        j = int(np.argmax(pair))
        s = float(pair[j]) / 2.0
        if s > best_k[1]:
            best_k = ((k, float(j)), s)
    (k, ox), fit = best_k
    L = k * Wp
    oy = y0

    Minv = cv2.invertAffineTransform(M)
    rad = int(round(max(5, 0.035 * Wp)))
    # groove profile measured on the rotated image, along the fitted row seams
    ys = _comb(y0, Wp, 0, int((H - 2 * b) / Wp))
    ys = ys[(ys > b + rad + 2) & (ys < H - b - rad - 2)]
    gro = _trim_groove(A.extract_groove(rot, ys, 0, rad, slice(b, W - b)))
    return {'Wp': Wp, 'k': k, 'L': L, 'ox': ox, 'oy': oy, 'rot': rot,
            'M': M, 'Minv': Minv, 'groove_x': gro, 'groove_y': gro,
            'fit_score': fit}


# ---------------------------------------------------------------------- builders
def build(an: Analysis, *, n_cols: int | None = None, rows: int = 2,
          aspect: float = 3.2, seed: int = 0, px: int | None = None,
          qy: int | None = None, stagger: int | None = None) -> tuple[np.ndarray, dict]:
    if an.kind == 'herringbone':
        return _build_herringbone(an, px, qy, seed)
    if an.kind == 'grid':
        return _build_grid(an, n_cols, rows, seed)
    return _build_plank(an, n_cols, rows, aspect, seed, stagger)


def _build_plank(an, n_cols, rows, aspect, seed, stagger):
    """Assemble the tile from explicit plank textures.

    Every output plank is one `L x w` texture taken from a joint-free run of the
    scan.  When no run is long enough for the requested plank length, the texture is
    extended with a minimum-error cut *inside* the plank, where a small mismatch in
    the grain is invisible - as opposed to hiding a seam on an open surface.
    """
    p = an.params
    w_f = p['w_f']
    w_i = int(round(w_f))
    runs = {c: s for c, s in p['runs'].items() if s}
    if not runs:
        raise RuntimeError('no usable plank columns found')
    rng = np.random.default_rng(seed)

    L = int(round(aspect * w_f))
    longest = max(b - a for s in runs.values() for a, b in s)

    # one Lanczos read per source run -> everything after this is pure array work
    strips: dict[str, np.ndarray] = {}
    for ci, segs in runs.items():
        for si, (ya, yb) in enumerate(segs):
            if yb - ya < max(120, 0.35 * L):
                continue
            strips[f'c{ci}s{si}'] = sample_strip(an.render_src, float(p['gx'][ci]),
                                                 float(ya), int(yb - ya), w_i,
                                                 w_f / w_i, an.post)
    if not strips:
        raise RuntimeError('no source run long enough')

    # candidate textures: every window of every run, x every flip
    cands: list[tuple[str, str, int, bool, bool]] = []
    for key, s in strips.items():
        span = max(0, s.shape[0] - L)
        step = max(1, int(round(L * 0.45)))
        offs = sorted({*range(0, span + 1, step), span})
        for oi, off in enumerate(offs):
            for fu in (False, True):
                for fv in (False, True):
                    cands.append((key, f'o{oi}{"U" if fu else ""}{"V" if fv else ""}',
                                  off, fu, fv))

    n_cols = n_cols or max(4, len(strips))
    if stagger is None:
        stagger = 2
        while np.gcd(stagger, n_cols) != 1 and stagger < n_cols:
            stagger += 1
    total = rows * L
    offs_c = np.array([((c * stagger) % n_cols) * total // n_cols for c in range(n_cols)])
    lay = RunningBond(n_cols, w_i, L, rows, offs_c)

    def nb(pl):
        c, r = divmod(pl, rows)
        return [((c + 1) % n_cols) * rows + r, ((c - 1) % n_cols) * rows + r,
                c * rows + (r + 1) % rows, c * rows + (r - 1) % rows]

    fake = [Patch(0, 0, 0, 0, 0, 0, group=k, flip=f) for k, f, *_ in cands]
    asg = assign_patches(lay.n_planks, fake, nb, seed)

    n_spliced = 0
    n_pieces_total = 0
    atlas = np.zeros((lay.n_planks, L, w_i, 3), np.float32)
    for i, ci_ in enumerate(asg):
        key, _, off, fu, fv = cands[ci_]
        tex, n_pieces = assemble_plank(strips, key, off, L, rng)
        n_pieces_total += n_pieces
        if n_pieces > 1:
            n_spliced += 1
        if fu:
            tex = tex[::-1]
        if fv:
            tex = tex[:, ::-1]
        atlas[i] = tex

    tile = render_atlas(atlas, lay, np.arange(lay.n_planks), p['groove_y'])
    joints = sorted({int((o + r * L) % (rows * L)) for o in offs_c for r in range(rows)})
    info = dict(kind='plank', plank_w=w_i, plank_l=L, n_cols=n_cols, rows=rows,
                ref_x=[c * w_i - 1 for c in range(1, n_cols)],
                ref_y=[y - 1 for y in joints if y > 0],
                tile=lay.size, n_source_planks=len(strips),
                longest_free_run=int(longest), spliced_planks=n_spliced,
                aspect=round(L / w_i, 2), stagger=stagger)
    return tile, info


def _build_grid(an, n_cols, rows, seed):
    p = an.params
    cw_f, ch_f = p['w_f'], p['h_f']
    cw, ch = int(round(cw_f)), int(round(ch_f))
    pat = cell_patches(cw_f, ch_f, cw, ch, p['gx'], p['gy'], p['shape'])
    n_uni = len({q.group for q in pat})
    H, W = p['shape']
    # as many cells as the scan itself shows, but not so many that a single source
    # cell would have to appear more than a couple of times inside one tile
    n = int(min(max(2, round(W / cw_f)), max(2, np.sqrt(n_uni * 1.6))))
    n_cols, rows = n_cols or n, n
    lay = Grid(n_cols, rows, cw, ch)

    # one clean read per unique cell, brightness-equalised (see equalize_cells),
    # then gathered into the tile by integer indexing -> no shading artefacts and
    # no extra resampling loss beyond the single read
    uniq = {q.group: q for q in pat if not q.flip}
    raw = {g: sample_cell(an.render_src, q.ox, q.oy, ch_f, cw_f, ch, cw, an.post)
           for g, q in uniq.items()}
    eq = equalize_cells(raw)

    # one canonical bevel for every joint (see normalize_cell_border) instead of
    # each cell's own, slightly misaligned highlight
    r = min(p['groove_x'].radius, p['groove_y'].radius)
    prof = 0.5 * (p['groove_x'].profile[p['groove_x'].radius - r: p['groove_x'].radius + r + 1] +
                  p['groove_y'].profile[p['groove_y'].radius - r: p['groove_y'].radius + r + 1])
    canon_groove = A.Groove(r, prof.astype(np.float32))
    feather = int(round(canon_groove.radius * 2.2))
    eq = {g: normalize_cell_border(t, canon_groove, feather) for g, t in eq.items()}

    def nb(pl):
        c, r = divmod(pl, rows)
        return [((c + 1) % n_cols) * rows + r, ((c - 1) % n_cols) * rows + r,
                c * rows + (r + 1) % rows, c * rows + (r - 1) % rows]
    asg = assign_patches(lay.n_planks, pat, nb, seed)
    atlas = np.zeros((lay.n_planks, ch, cw, 3), np.float32)
    for i, ci_ in enumerate(asg):
        q = pat[ci_]
        tex = eq[q.group]
        if 'U' in q.flip:
            tex = tex[::-1]
        if 'V' in q.flip:
            tex = tex[:, ::-1]
        atlas[i] = tex
    tile = render_atlas(atlas, lay, np.arange(lay.n_planks), None)
    info = dict(kind='grid', cell=(cw, ch), n_cols=n_cols, rows=rows,
                ref_x=[c * cw - 1 for c in range(1, n_cols)],
                ref_y=[r * ch - 1 for r in range(1, rows)],
                tile=lay.size, n_source_planks=n_uni)
    return tile, info


def _build_herringbone(an, px, qy, seed):
    p = an.params
    Wp, k, L = p['Wp'], p['k'], p['L']
    H, W = p['shape']
    px = px or max(2, int(round(W / (Wp * SQ2))))
    qy = qy or max(1, int(round(H / (L * SQ2))))
    lay = Herringbone(Wp, k, px, qy, p['ox'], p['oy'])
    pat = herringbone_patches(p['Minv'], Wp, L, p['ox'], p['oy'], p['rot'].shape,
                              margin=6.0)
    if not pat:
        raise RuntimeError('no fully visible herringbone planks found')
    rng = np.random.default_rng(seed)
    def nb(pl):
        return [q for q in (pl - 1, pl + 1, pl - 2, pl + 2) if 0 <= q < lay.n_planks]
    asg = assign_patches(lay.n_planks, pat, nb, seed)
    tile = render(an.render_src, lay, pat, asg, None, None, an.post)
    info = dict(kind='herringbone', plank_w=round(Wp, 1), plank_l=round(L, 1), k=k,
                px=px, qy=qy, tile=lay.size, n_source_planks=len({q.group for q in pat}),
                fit_score=round(p['fit_score'], 3))
    return tile, info
