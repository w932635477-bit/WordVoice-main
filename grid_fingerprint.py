# -*- coding: utf-8 -*-
"""Task 1:从 star_cond.json 量模板的板眼指纹(不生成,纯统计)。

四件事:
  ① 行拍回归  span ≈ k·字数 + b
  ② 行末重拍  每行「末字时长 / 该行字均时长」分布
  ③ 行末 bnd 档分布
  ④ eng 重音落点 profile(pos) + eng_q 离散度(决定 Task 5 的 eng 注入是否值得做)

产物:stage3_out/grid_fingerprint.json
用法:cd models/WordVoice-main && .venv/bin/python grid_fingerprint.py
"""
import json
import os

import numpy as np

COND = 'stage3_out/star_cond.json'
OUT = 'stage3_out/grid_fingerprint.json'


def main() -> None:
    cond = json.load(open(COND, encoding='utf-8'))
    W, S, E = cond['words'], np.array(cond['starts']), np.array(cond['ends'])
    D = np.array(cond['dur_tok'])
    B, TONE, ENG = cond['bnd_idx'], cond['tone_idx'], cond['eng_q']
    L = cond['lines']

    n_chars = np.array([hi - lo for lo, hi in L], dtype=float)
    span = np.array([E[hi - 1] - S[lo] for lo, hi in L], dtype=float)
    voiced = np.array([D[lo:hi].sum() / 25 for lo, hi in L], dtype=float)

    print('=' * 74)
    print('① 行拍回归')
    print('=' * 74)
    k, b = np.polyfit(n_chars, span, 1)
    pred = k * n_chars + b
    r = float(np.corrcoef(n_chars, span)[0, 1])
    print(f'  span ≈ {k:.4f}·字数 + {b:.3f}s    r={r:.3f}')
    print(f'  字拍 = {k*1000:.0f} ms/字   (项目记录 157–160ms/字)')
    print(f'  残差 中位={np.median(np.abs(span-pred))*1000:.0f}ms  '
          f'p90={np.percentile(np.abs(span-pred),90)*1000:.0f}ms')
    print(f'  有声/行span 比: 中位={np.median(voiced/span):.2f} '
          f'(行0-9={np.median((voiced/span)[:10]):.2f} 行24-36={np.median((voiced/span)[24:]):.2f})')

    print()
    print('=' * 74)
    print('② 行末重拍(末字时长 / 该行字均时长)')
    print('=' * 74)
    boost = np.array([D[hi - 1] / (D[lo:hi].mean() + 1e-9) for lo, hi in L])
    print(f'  中位={np.median(boost):.2f}  p25={np.percentile(boost,25):.2f}  '
          f'p75={np.percentile(boost,75):.2f}  min={boost.min():.2f}  max={boost.max():.2f}')
    print(f'  (项目记录 1.49–1.67;arb2 取 1.6)')

    print()
    print('=' * 74)
    print('③ 行末 bnd 档分布')
    print('=' * 74)
    last_b = [B[hi - 1] for lo, hi in L]
    import collections
    print(f'  {dict(sorted(collections.Counter(last_b).items()))}   (0=b0 1=b1 2=b2 3=b3 4=b4)')
    inb = [B[i] for lo, hi in L for i in range(lo, hi - 1)]
    print(f'  行内 bnd 分布: {dict(sorted(collections.Counter(inb).items()))}')

    print()
    print('=' * 74)
    print('④ eng 重音落点 + 离散度')
    print('=' * 74)
    alleng = np.array(ENG)
    print(f'  模板 eng_q 全量: min={alleng.min()} p10={np.percentile(alleng,10):.0f} '
          f'中位={np.median(alleng):.0f} p90={np.percentile(alleng,90):.0f} max={alleng.max()}')
    spread = float(np.percentile(alleng, 90) - np.percentile(alleng, 10))
    print(f'  >>> p90−p10 = {spread:.0f} 档   (Task 5 门槛: >=4 才值得做 eng 注入)')

    # 相对位置 profile
    pos, val = [], []
    for lo, hi in L:
        n = hi - lo
        for i in range(n):
            pos.append(i / max(n - 1, 1))
            val.append(ENG[lo + i])
    pos, val = np.array(pos), np.array(val)
    bins = np.linspace(0, 1, 6)
    prof = []
    print(f'  {"位置区间":>12} {"n":>5} {"eng中位":>9} {"eng均值":>9}')
    for i in range(len(bins) - 1):
        m = (pos >= bins[i]) & (pos <= bins[i + 1] if i == len(bins) - 2 else pos < bins[i + 1])
        if m.sum():
            prof.append({'range': [float(bins[i]), float(bins[i + 1])],
                         'n': int(m.sum()), 'median': float(np.median(val[m])),
                         'mean': float(val[m].mean())})
            print(f'  [{bins[i]:.1f},{bins[i+1]:.1f}] {int(m.sum()):>6} '
                  f'{np.median(val[m]):>9.1f} {val[m].mean():>9.2f}')

    # 行末位置单独看(重拍是否体现在 eng 上)
    last_e = np.array([ENG[hi - 1] for lo, hi in L])
    non_last = np.array([ENG[i] for lo, hi in L for i in range(lo, hi - 1)])
    print(f'\n  行末字 eng 中位={np.median(last_e):.1f}  非行末字 eng 中位={np.median(non_last):.1f}  '
          f'差={np.median(last_e)-np.median(non_last):+.1f} 档')

    # 顺带:行末 f0 / tone(看重拍是否靠音高或调型表达)
    last_f0 = np.array([cond['f0_q'][hi - 1] for lo, hi in L])
    non_f0 = np.array([cond['f0_q'][i] for lo, hi in L for i in range(lo, hi - 1)])
    print(f'  行末字 f0 中位={np.median(last_f0):.0f}  非行末={np.median(non_f0):.0f}  '
          f'差={np.median(last_f0)-np.median(non_f0):+.1f} 档')

    fp = {
        'row_tempo': {'k_s_per_char': float(k), 'b_s': float(b), 'r': r,
                      'resid_med_ms': float(np.median(np.abs(span - pred)) * 1000)},
        'last_boost': {'median': float(np.median(boost)),
                       'p25': float(np.percentile(boost, 25)),
                       'p75': float(np.percentile(boost, 75))},
        'last_bnd': {int(kk): int(v) for kk, v in collections.Counter(last_b).items()},
        'inner_bnd': {int(kk): int(v) for kk, v in collections.Counter(inb).items()},
        'eng_spread_p90_p10': spread,
        'eng_profile': prof,
        'eng_last_vs_nonlast': float(np.median(last_e) - np.median(non_last)),
        'f0_last_vs_nonlast': float(np.median(last_f0) - np.median(non_f0)),
        'n_lines': len(L), 'n_chars': len(W),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(fp, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'\n落盘 {OUT}')


if __name__ == '__main__':
    main()
