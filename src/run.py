#!/usr/bin/env python3
"""Build seamless floor textures from flat scans.

    python src/run.py                      # all images in input/, auto-detected layout
    python src/run.py --only 89436101_02   # a single image
    python src/run.py --baselines          # also render the comparison methods
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seamless.imutil import imread, imwrite, tile
from seamless import pipeline, metrics, baselines

IN, OUT = 'input', 'output'

# Only *taste* parameters live here — the layout type and every geometric number
# (plank width, butt joints, herringbone lattice) is detected from the image.
PRESETS = {
    '89436101_02': dict(n_cols=5, rows=2, aspect=4.5),
    '89438339':    dict(n_cols=5, rows=2, aspect=4.4),
}


def structure_overlay(an: pipeline.Analysis) -> np.ndarray:
    """Debug view: what the analyser believes the construction grid to be."""
    p = an.params
    if an.kind == 'herringbone':
        from seamless.layout import Herringbone
        rot = p['rot'].copy()
        H, W = rot.shape[:2]
        lay = Herringbone(p['Wp'], p['k'], 1, 1, p['ox'], p['oy'])
        Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
        loc = lay.locate(X, Y)
        d = np.minimum(np.minimum(loc.u, loc.L - loc.u), np.minimum(loc.v, loc.Wp - loc.v))
        rot[d < 1.5] = (0, 0, 1)
        return rot
    vis = an.src.copy()
    H, W = vis.shape[:2]
    for x in p['gx']:
        if 0 <= x < W:
            cv2.line(vis, (int(x), 0), (int(x), H), (0, 0, 1), 3)
    if an.kind == 'grid':
        for y in p['gy']:
            if 0 <= y < H:
                cv2.line(vis, (0, int(y)), (W, int(y)), (0, 0, 1), 3)
    else:
        for ci, ys in p['joints'].items():
            a = int(max(p['gx'][ci], 0)); b = int(min(p['gx'][ci + 1], W))
            for y in ys:
                cv2.line(vis, (a, int(y)), (b, int(y)), (0, 1, 0), 5)
    return vis


def seam_figure(t: np.ndarray) -> np.ndarray:
    """The tile rolled by half in both directions: whatever the wrap does now
    happens in the middle of the frame instead of at the border."""
    h, w = t.shape[:2]
    r = np.roll(np.roll(t, h // 2, 0), w // 2, 1).copy()
    cv2.line(r, (w // 2, 0), (w // 2, h), (0, 0, 1), 2)
    cv2.line(r, (0, h // 2), (w, h // 2), (0, 0, 1), 2)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None)
    ap.add_argument('--baselines', action='store_true')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--tiles', type=int, default=3)
    ap.add_argument('--preview-max', type=int, default=1800,
                    help='longest side of the JPEG previews written to output/')
    args = ap.parse_args()

    for d in ('', '/tiled', '/debug', '/baselines', '/compare'):
        os.makedirs(OUT + d, exist_ok=True)

    names = sorted(n[:-4] for n in os.listdir(IN) if n.endswith('.png'))
    if args.only:
        names = [n for n in names if args.only in n]
    summary = {}
    n = args.tiles

    for name in names:
        t0 = time.time()
        print(f'\n=== {name}')
        img = imread(f'{IN}/{name}.png')
        an = pipeline.analyse(img)
        print(f'  layout={an.kind}  skew={an.skew:+.2f} deg  '
              f'illumination range={an.field_range:.2f}x')
        t, info = pipeline.build(an, seed=args.seed, **PRESETS.get(name, {}))
        # interior boundaries of the same kind as the wrap, for a fair comparison
        rx, ry = info.pop('ref_x', None), info.pop('ref_y', None)
        print('  ', info)
        # x-period of the layout: for herringbone the pattern repeats every W*sqrt2
        px = (info['cell'][0] if 'cell' in info else
              round(info['plank_w'] * 2 ** 0.5) if an.kind == 'herringbone' else
              info.get('plank_w'))
        imwrite(f'{OUT}/{name}_seamless.png', t)
        PV = args.preview_max
        imwrite(f'{OUT}/debug/{name}_structure.jpg', structure_overlay(an), PV)
        imwrite(f'{OUT}/debug/{name}_seam_centred.jpg', seam_figure(t), PV)
        imwrite(f'{OUT}/tiled/{name}_seamless_{n}x{n}.jpg', tile(t, n), PV)

        m = metrics.report(t, {'ms': int((time.time() - t0) * 1000)}, rx, ry)
        m.update(info)
        if px:
            if an.kind == 'herringbone':
                m.update(metrics.detected_period(t, px))
            else:
                m.update(metrics.grid_deviation(t, int(px), axis=1))
                m.update(metrics.detected_period(t, px))

        # what a plain square crop of the scan does, for reference
        s = min(img.shape[:2])
        raw = img[:s, :s]
        imwrite(f'{OUT}/tiled/{name}_naive_{n}x{n}.jpg', tile(raw, n), PV)
        m['naive'] = metrics.seam_ratio(raw, rx, ry)
        print('   seamless:', {k: m[k] for k in ('seam_v', 'seam_h', 'rank_v', 'rank_h')},
              ' naive:', {k: m['naive'][k] for k in ('seam_v', 'seam_h')})

        # side-by-side quality comparison at 100 %
        c = min(520, s // 2, *t.shape[:2])
        y0 = x0 = 400 if s > 1000 else 100
        cmp = np.hstack([raw[y0:y0 + c, x0:x0 + c],
                         np.ones((c, 10, 3), np.float32),
                         t[y0:y0 + c, x0:x0 + c]])
        imwrite(f'{OUT}/compare/{name}_input_vs_output_100pct.jpg', cmp)

        if args.baselines:
            for fn in (baselines.mirror_tile, baselines.offset_feather,
                       baselines.offset_quilt, baselines.frequency_wrap):
                b = fn(raw)
                tag = fn.__name__
                imwrite(f'{OUT}/baselines/{name}_{tag}_{n}x{n}.jpg', tile(b, n), PV)
                m[tag] = metrics.seam_ratio(b, rx, ry)
                print(f'   baseline {tag:16s}', {k: m[tag][k] for k in ('seam_v', 'seam_h')})
        summary[name] = m

    with open(f'{OUT}/summary.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f'\nwrote {OUT}/summary.json')


if __name__ == '__main__':
    main()
