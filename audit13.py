# -*- coding: utf-8 -*-
"""⑬三组对账(2026-09-14):orig+9生成版全量16维提取+三组中位汇总。
--summarize 跳过提取直接读 metrics13.json 出对比表(MAPE/验收线)。"""
import json
import os
import sys

import numpy as np

sys.path.append('xxh_tools')
import star_gap_audit as sga  # noqa: E402  复用 analyze/metrics

OUT = 'probe_out/dur探针/gap_audit/metrics13.json'
FILES = {'orig': 'probe_out/dur探针/⑪b对照-星爷原版71s.wav'}
for g in 'abc':
    for s in (1, 2, 3):
        FILES[f'{g}{s}'] = f'probe_out/dur探针/⑬{g}_seed{s}.wav'
KEY16 = [('dur_s', lambda m: m['dur_s'], '{:.1f}s'),
         ('chars_per_s', lambda m: m['chars_per_s'], '{:.2f}'),
         ('char_dur_med', lambda m: m['char_dur_ms']['median'], '{:.0f}ms'),
         ('char_dur_cv', lambda m: m['char_dur_ms']['cv'], '{:.3f}'),
         ('drag600_pct', lambda m: m['char_dur_ms']['drag600_pct'], '{:.2f}%'),
         ('ioi_cv', lambda m: m['ioi_ms']['cv'], '{:.3f}'),
         ('grid_dev', lambda m: m['ioi_ms']['grid_dev_ms'], '{:.0f}ms'),
         ('pvi', lambda m: m['ioi_ms']['pvi'], '{:.3f}'),
         ('line_dur_cv', lambda m: m['line_dur_cv'], '{:.3f}'),
         ('f0_med', lambda m: m['f0']['median_hz'], '{:.0f}Hz'),
         ('f0_range_st', lambda m: m['f0']['range_st'], '{:.1f}st'),
         ('f0_adj_jump', lambda m: m['f0']['adj_jump_st_mean'], '{:.1f}st'),
         ('declination', lambda m: m['f0']['declination_st_per_line'], '{:+.2f}st'),
         ('dyn_db', lambda m: m['energy']['dyn_db'], '{:.1f}dB'),
         ('sil_ratio', lambda m: m['breath']['sil_ratio'], '{:.2%}'),
         ('line_end_gap', lambda m: m['breath']['line_end_gap_ms_mean'], '{:.0f}ms')]


def extract():
    from get_timestamp_mmsfa import MMSFA_Aligner
    lines = sga.load_lines()
    aligner = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    raw = {}
    for name, wav in FILES.items():
        if not os.path.exists(wav):
            print(f'SKIP {name} 缺文件 {wav}')
            continue
        raw[name] = sga.analyze(name, wav, lines, aligner)
    out = {'raw': raw, 'metrics': {k: sga.metrics(v) for k, v in raw.items()}}
    json.dump(out, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False)
    print('EXTRACT_DONE →', OUT)


def mape_group(d, g):
    """非拖字(原版d≤600ms)逐字MAPE:生成d vs 原版d,同文本同索引。"""
    oc = d['raw']['orig']['chars']
    res = {}
    for s in (1, 2, 3):
        k = f'{g}{s}'
        if k not in d['raw']:
            continue
        gc = d['raw'][k]['chars']
        pairs = [(a['d'], b['d']) for a, b in zip(oc, gc) if a['d'] <= 0.6]
        ape = [abs(b - a) / a for a, b in pairs]
        res[k] = float(np.median(ape) * 100)
    return res


def summarize():
    d = json.load(open(OUT, encoding='utf-8'))
    met = d['metrics']
    # 每组三seed中位
    grp_med = {}
    for g in 'abc':
        vals = {}
        for nm, get, _ in KEY16:
            try:
                xs = [get(met[f'{g}{s}']) for s in (1, 2, 3) if f'{g}{s}' in met]
                vals[nm] = float(np.median(xs))
            except (KeyError, TypeError):
                vals[nm] = None
        grp_med[g] = vals
    hdr = f'{"维度":<14}{"orig":>10}{"⑬a":>10}{"⑬b":>10}{"⑬c":>10}   验收线'
    print(hdr)
    print('-' * len(hdr))
    gates = {'ioi_cv': '≥0.32', 'sil_ratio': '≤14%', 'char_dur_med': '~140ms'}
    for name, get, fmt in KEY16:
        row = f'{name:<14}'
        try:
            row += f'{fmt.format(get(met["orig"])):>10}'
        except (KeyError, TypeError):
            row += f'{"—":>10}'
        for g in 'abc':
            v = grp_med[g].get(name)
            row += f'{fmt.format(v):>10}' if v is not None else f'{"—":>10}'
        if name in gates:
            row += f'   [{gates[name]}]'
        print(row)
    print()
    for g in 'abc':
        m = mape_group(d, g)
        if m:
            med = np.median(list(m.values()))
            print(f'非拖字MAPE ⑬{g}: ' + ' '.join(f's{k[-1]}={v:.1f}%' for k, v in m.items())
                  + f' 中位{med:.1f}%   [验收≤15%]')
    # b组专属:三指标向原版收敛检验
    getters = {nm: get for nm, get, _ in KEY16}
    conv = [('F0中位Hz', 'f0_med'), ('句调斜率st', 'declination'), ('动态范围dB', 'dyn_db')]
    for lbl, nm in conv:
        try:
            o = getters[nm](met['orig'])
            print(f'⑬b收敛检验 {lbl}: orig={o:.2f} ', end='')
        except (KeyError, TypeError):
            print(f'⑬b收敛检验 {lbl}: orig=— ', end='')
        print(' '.join(f'⑬{g}={grp_med[g][nm]:.2f}' for g in 'abc' if grp_med[g][nm] is not None))


if __name__ == '__main__':
    summarize() if '--summarize' in sys.argv else extract()
