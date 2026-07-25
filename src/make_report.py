#!/usr/bin/env python3
"""Render the metric tables in README.md from output/summary.json.

Keeps the report honest: every number in the README is produced by this script from
the actual run, never typed by hand.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seamless.imutil import imread, gray

MARK = '<!--METRICS-->'
BASE = [('naive', 'наивный кроп'), ('mirror_tile', 'зеркальный тайлинг'),
        ('offset_feather', 'offset + растушёвка'),
        ('offset_quilt', 'offset + min-error cut + Laplacian'),
        ('frequency_wrap', 'низкочастотный wrap')]


def sharpness(path: str) -> float:
    g = gray(imread(path)) * 255.0
    return float(cv2.Laplacian(g, cv2.CV_32F).std())


def _between(text: str, open_tag: str, close_tag: str, body: str) -> str:
    a, b = text.index(open_tag), text.index(close_tag)
    return text[:a] + open_tag + '\n\n' + body + '\n\n' + text[b:]


def main():
    S = json.load(open('output/summary.json'))
    names = sorted(S)

    rows = ['| Изображение | Метод | seam_v | seam_h | rank_v | rank_h |',
            '|---|---|---|---|---|---|']
    for n in names:
        m = S[n]
        rows.append(f'| **{n}** | **structure-aware (выбран)** | **{m["seam_v"]}** | '
                    f'**{m["seam_h"]}** | {m["rank_v"]} | {m["rank_h"]} |')
        for key, label in BASE:
            if key in m:
                b = m[key]
                rows.append(f'| | {label} | {b["seam_v"]} | {b["seam_h"]} | '
                            f'{b.get("rank_v", "—")} | {b.get("rank_h", "—")} |')
    tbl_seam = '\n'.join(rows)

    rows = ['| Изображение | Раскладка (найдена) | Тайл | Плашек в тайле | '
            'Источников | Сшито | Период после 3×3 | Макс. отклонение фасок |',
            '|---|---|---|---|---|---|---|---|']
    for n in names:
        m = S[n]
        if m['kind'] == 'plank':
            geo = f'доски {m["plank_w"]}×{m["plank_l"]} px'
            cnt = m['n_cols'] * m['rows']
        elif m['kind'] == 'grid':
            geo = f'плитка {m["cell"][0]}×{m["cell"][1]} px'
            cnt = m['n_cols'] * m['rows']
        else:
            geo = f'ёлочка {m["plank_w"]}×{m["plank_l"]} px (k={m["k"]})'
            cnt = 2 * m['px'] * m['qy']
        t = m['tile'] if isinstance(m['tile'], (list, tuple)) else eval(m['tile'])
        per = f'{m.get("period_refit", "—")} / {m.get("period_expected", "—")}'
        dev = (f'**{m["grid_dev_max_px"]} px** ({m["grid_lines_checked"]} линий)'
               if 'grid_dev_max_px' in m else '—')
        rows.append(f'| {n} | {geo} | {t[1]}×{t[0]} | {cnt} | '
                    f'{m["n_source_planks"]} | {m.get("spliced_planks", "—")} | '
                    f'{per} px | {dev} |')
    tbl_geo = '\n'.join(rows)

    rows = ['| Изображение | Резкость входа | Резкость выхода | Отношение |',
            '|---|---|---|---|']
    for n in names:
        a = sharpness(f'input/{n}.png')
        b = sharpness(f'output/{n}_seamless.png')
        rows.append(f'| {n} | {a:.1f} | {b:.1f} | **{100 * b / a:.0f} %** |')
    tbl_q = '\n'.join(rows)

    body = ('**Шов относительно однотипных границ**\n\n' + tbl_seam +
            '\n\n**Что построено и проверка равномерности решётки**\n\n' + tbl_geo +
            '\n\nПоследние две колонки — прямая проверка требования «все плашки '
            'одинакового размера после тайлинга». Изображение повторяется 3×3, после чего:\n'
            '\n* **Период после 3×3** — период раскладки, заново измеренный на затайленном '
            'изображении, против расчётного. Совпадение означает, что тайлинг не сбил шаг.\n'
            '* **Макс. отклонение фасок** — для каждой позиции, где фаска *должна* быть, '
            'ищется фактическая тёмная линия; в таблице максимум расхождения по всем '
            'проверенным линиям, включая границу между тайлами. Для ёлочки эта проверка '
            'неприменима: края планок там короткие отрезки, а не сквозные линии.\n')

    r = open('README.md', encoding='utf-8').read()
    r = _between(r, MARK, '<!--/METRICS-->', body)
    r = _between(r, '<!--SHARPNESS-->', '<!--/SHARPNESS-->', tbl_q)
    open('README.md', 'w', encoding='utf-8').write(r)
    print(tbl_seam, '\n\n', tbl_geo, '\n\n', tbl_q, sep='')


if __name__ == '__main__':
    main()
