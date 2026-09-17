# -*- coding: utf-8 -*-
"""[throwaway 调研件] 冒烟 B/C 的字级贴合量测:输出字时长 vs 所给谱 dur。"""
import json

import numpy as np

import stage3_star_dialect as s3

cond = json.load(open(s3.COND_JSON, encoding='utf-8'))
aligner = s3.load_aligner()
li, lo, hi = 5, *cond['lines'][5]
text = ''.join(cond['words'][lo:hi])

exp_b = np.array([max(1, int(d * 0.85)) for d in cond['dur_tok'][lo:hi]]) / 25
exp_c = np.array([10] * (hi - lo)) / 25

for tag, exp in [('cmp_B_dur085_line05', exp_b), ('cmp_C_synth_line05', exp_c)]:
    wav = f'{s3.OUT_DIR}/{tag}.wav'
    align = aligner.infer(wav, s3.normalize_chars(text), 'zh')
    align = aligner.optimize(wav, align)
    durs = np.array([x['end'] - x['start'] for x in align])
    n = min(len(durs), len(exp))
    r = np.corrcoef(exp[:n], durs[:n])[0, 1]
    mad = np.median(np.abs(durs[:n] - exp[:n]))
    print(f'{tag}: r={r:.3f} 字长中位偏差={mad*1000:.0f}ms')
    print(f'  谱期望(s)={[round(x, 2) for x in exp[:n]]}')
    print(f'  实测字长(s)={[round(x, 2) for x in durs[:n]]}')
