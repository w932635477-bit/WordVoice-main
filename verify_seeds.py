# -*- coding: utf-8 -*-
"""双验证:①方言种子可用性 ②成品板眼保留度(对模板)。

用法: .venv/bin/python verify_seeds.py
① 18 条 dialect_ref/d_*.wav 硬指标:wav 头可读/24k/mono/16bit/时长4-12s/rms 非静音
② outputs 两条成品 vs test_template 模板:段数一致、逐板起止差、停顿时长差
"""
import glob
import json
import wave
import numpy as np

import dialect_pipeline as dp

TOL_SEG = 0.05  # 单板起止容差(s),time_stretch 逐段锁死的理论余量


def check_seed(path: str) -> tuple[bool, str]:
    try:
        with wave.open(path) as w:
            sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
            data = np.frombuffer(w.readframes(n), dtype=np.int16)
    except Exception as e:
        return False, f'头不可读 {e}'
    dur = n / sr
    rms = np.sqrt(np.mean(data.astype(np.float64) ** 2))
    problems = []
    if sr != 24000: problems.append(f'sr={sr}')
    if ch != 1: problems.append(f'ch={ch}')
    if sw != 2: problems.append(f'sw={sw*8}bit')
    if not 4 < dur < 12: problems.append(f'时长{dur:.1f}s')
    if rms <= 200: problems.append(f'静音rms={rms:.0f}')
    return (not problems), (f'{dur:.1f}s rms={rms:.0f}' if not problems else ' '.join(problems))


def check_banyan(template: str, out: str) -> dict:
    import librosa
    tpl_segs = dp.pause_structure(librosa.load(template, sr=dp.SR)[0])
    out_segs = dp.pause_structure(librosa.load(out, sr=dp.SR)[0])
    n = min(len(tpl_segs), len(out_segs))
    seg_diffs, pause_diffs = [], []
    for i in range(n):
        seg_diffs.append(max(abs(out_segs[i][0] - tpl_segs[i][0]), abs(out_segs[i][1] - tpl_segs[i][1])))
        if i:
            pt = tpl_segs[i][0] - tpl_segs[i - 1][1]
            po = out_segs[i][0] - out_segs[i - 1][1]
            pause_diffs.append(abs(po - pt))
    hit = sum(1 for d in seg_diffs if d <= TOL_SEG)
    return {
        'tpl_segs': len(tpl_segs), 'out_segs': len(out_segs),
        'seg_hit': f'{hit}/{n}',
        'max_seg_diff': f'{max(seg_diffs):.3f}s' if seg_diffs else '-',
        'mean_pause_diff': f'{np.mean(pause_diffs):.3f}s' if pause_diffs else '-',
        'max_pause_diff': f'{max(pause_diffs):.3f}s' if pause_diffs else '-',
    }


def main():
    print('=== ① 种子可用性(18 条) ===')
    with open('dialect_ref/registry.json') as f:
        reg = json.load(f)
    seeds = sorted(glob.glob('dialect_ref/d_*_*.wav'))
    bad = 0
    for p in seeds:
        ok, info = check_seed(p)
        if not ok:
            bad += 1
        print(f"{'PASS' if ok else 'FAIL'} {p:36s} {info}")
    print(f'小结: {len(seeds)-bad}/{len(seeds)} 通过(标准: 24k/mono/16bit/4-12s/非静音/头可读)')

    print()
    print('=== ② 板眼保留(成品 vs 模板, 容差±%.2fs) ===' % TOL_SEG)
    for out in ['outputs/dialect_out_d_shandong_f.wav', 'outputs/dialect_out_d_dongbei_m.wav']:
        r = check_banyan('test_template/template_kuaiban.wav', out)
        print(f"{out}")
        print(f"  模板{r['tpl_segs']}板 vs 成品{r['out_segs']}板 | 板命中(起止均≤容差): {r['seg_hit']}"
              f" | 最大板差 {r['max_seg_diff']} | 停顿差 mean {r['mean_pause_diff']} max {r['max_pause_diff']}")


if __name__ == '__main__':
    main()
