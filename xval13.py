# -*- coding: utf-8 -*-
"""⑬交叉验证(2026-09-14):本地vs云端三组中位逐维对比+四大结论方向一致性判定。"""
import json

import numpy as np

from audit13 import KEY16

LOC = 'probe_out/dur探针/gap_audit/metrics13.json'
CLD = 'probe_out/dur探针/gap_audit/metrics13_cloud.json'


def grp_med(path):
    met = json.load(open(path, encoding='utf-8'))['metrics']
    out = {}
    for g in 'abc':
        vals = {}
        for nm, get, _ in KEY16:
            try:
                xs = [get(met[f'{g}{s}']) for s in (1, 2, 3) if f'{g}{s}' in met]
                vals[nm] = float(np.median(xs)) if xs else None
            except (KeyError, TypeError):
                vals[nm] = None
        out[g] = vals
    return out


def main():
    loc, cld = grp_med(LOC), grp_med(CLD)
    getters = {nm: get for nm, get, _ in KEY16}
    met = json.load(open(LOC, encoding='utf-8'))['metrics']
    orig = {nm: getters[nm](met['orig']) for nm, _, _ in KEY16 if 'orig' in met}
    print(f'{"维度":<13}{"本地 a/b/c":>30}{"云端 a/b/c":>30}{"max|Δ|/orig":>11}')
    print('-' * 88)
    for nm, _, fmt in KEY16:
        lv = [loc[g][nm] for g in 'abc']
        cv = [cld[g][nm] for g in 'abc']
        row = f'{nm:<13}'
        row += ' '.join(fmt.format(v) if v is not None else '—' for v in lv).rjust(30)
        row += ' '.join(fmt.format(v) if v is not None else '—' for v in cv).rjust(30)
        ov = orig.get(nm)
        if ov:
            ds = [abs(b - a) / abs(ov) for a, b in zip(lv, cv) if a is not None and b is not None]
            row += f'{max(ds):.1%}'.rjust(11) if ds else f'{"—":>11}'
        else:
            row += f'{"—":>11}'
        print(row)
    print()
    # 四大结论方向一致性(本地判定 vs 云端判定)
    def side(d):
        gate_ioi = [d[g]['ioi_cv'] for g in 'abc']
        return {
            'ioi_cv a/b过线c塌方': all(v is not None and v >= 0.32 for v in gate_ioi[:2])
            and gate_ioi[2] is not None and gate_ioi[2] < 0.32,
            'sil_ratio 三组全超标': all(d[g]['sil_ratio'] is not None and d[g]['sil_ratio'] > 0.14 for g in 'abc'),
            'f0_med 天花板(全<200Hz)': all(d[g]['f0_med'] is not None and d[g]['f0_med'] < 200 for g in 'abc'),
            'declination 升调线复刻不出(全负)': all(d[g]['declination'] is not None and d[g]['declination'] < 0 for g in 'abc'),
        }
    ls, cs = side(loc), side(cld)
    for k in ls:
        mark = '✓ 一致' if ls[k] == cs[k] else '✗ 不一致'
        print(f'{k:<28} 本地={ls[k]} 云端={cs[k]}  {mark}')


if __name__ == '__main__':
    main()
