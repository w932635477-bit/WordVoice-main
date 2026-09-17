# -*- coding: utf-8 -*-
"""板眼全维度差距审计(2026-09-14):⑪b星爷原版71s vs ⑫板眼校准版78.8s。
口径:字级对齐=MMSFA;停顿≥120ms(analyze_rhythm口径);F0=pyin(65-500Hz);
输出 probe_out/dur探针/gap_audit/metrics.json,图表另脚本。"""
import json
import os
import sys

import numpy as np

sys.path.append('xxh_tools')
from get_timestamp_mmsfa import MMSFA_Aligner  # noqa: E402

BASE = '/Users/weilei/DialVox Studio/星爷_副本2/'
TEXT = BASE + '星爷.txt'
SR = 24000
PAUSE_MIN_S = 0.12        # ≥120ms 算停顿
GAP_B1 = 0.05             # banyan b1 档
FMIN, FMAX = 65.0, 500.0  # 男声 rap
FILES = {
    'orig': 'probe_out/dur探针/⑪b对照-星爷原版71s.wav',
    'gen': 'probe_out/dur探针/⑫板眼校准版300BPM字槽200-联间250-78.8s.wav',
}
OUT = 'probe_out/dur探针/gap_audit'


def load_lines() -> list:
    out = []
    for ln in open(TEXT, encoding='utf-8'):
        t = ''.join(c for c in ln.strip() if '一' <= c <= '鿿')
        if t:
            out.append(t)
    return out


def st_of(hz: float) -> float:
    return 12.0 * np.log2(hz / 55.0)  # A1=55Hz 基准


def analyze(name: str, wav: str, lines: list, aligner) -> dict:
    import librosa

    y, _ = librosa.load(wav, sr=SR, mono=True)
    dur = len(y) / SR

    # --- 对齐 ---
    words = ' '.join(''.join(lines))
    aw = aligner.infer(wav, words, 'zh')
    chars = [a for a in aw if a['end'] > a['start']]
    n_expect = sum(len(l) for l in lines)
    print(f'[{name}] 对齐 {len(chars)}/{n_expect} 字', flush=True)

    # --- DSP ---
    f0, vflag, vprob = librosa.pyin(y, fmin=FMIN, fmax=FMAX, sr=SR,
                                    frame_length=1024, hop_length=256)
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=256)[0]
    cent = librosa.feature.spectral_centroid(y=y, sr=SR, hop_length=256)[0]
    hop_s = 256.0 / SR
    db = 20 * np.log10(rms + 1e-9)
    db_rel = db - db.max()

    def frames_in(a, b):
        return slice(int(a / hop_s), max(int(a / hop_s) + 1, int(b / hop_s)))

    # --- 字级 ---
    per = []
    for a in chars:
        s, e = a['start'], a['end']
        sl = frames_in(s, e)
        seg_f0 = f0[sl][vflag[sl] & (vprob[sl] > 0.5)]
        seg_f0 = seg_f0[~np.isnan(seg_f0)] if len(seg_f0) else seg_f0
        per.append({
            's': s, 'e': e, 'd': e - s,
            'f0_med': float(np.median(seg_f0)) if len(seg_f0) else None,
            'f0_p10': float(np.percentile(seg_f0, 10)) if len(seg_f0) else None,
            'f0_p90': float(np.percentile(seg_f0, 90)) if len(seg_f0) else None,
            'db': float(np.mean(db_rel[sl])),
            'db_pk': float(np.max(db_rel[sl])),
            'cent': float(np.mean(cent[sl])),
        })
    # 气口 gap
    for i, p in enumerate(per):
        p['gap'] = (per[i + 1]['s'] - p['e']) if i + 1 < len(per) else None

    # --- 行结构 ---
    spans, off = [], 0
    for l in lines:
        n = len(l)
        seg = per[off:off + n]
        spans.append({
            'line': l, 'n': n,
            's': seg[0]['s'] if seg else None,
            'e': seg[-1]['e'] if seg else None,
            'durs': [p['d'] for p in seg],
            'gaps': [p['gap'] for p in seg[:-1]],
            'end_gap': seg[-1]['gap'] if seg else None,
        })
        off += n

    # --- 停顿(RMS 口径,独立于对齐) ---
    thr = rms.max() * 0.06
    silent = rms < thr
    pauses, start = [], None
    for i, s_ in enumerate(silent):
        if s_ and start is None:
            start = i
        elif not s_ and start is not None:
            d_ = (i - start) * hop_s
            if d_ >= PAUSE_MIN_S:
                pauses.append({'t': start * hop_s, 'd': d_})
            start = None
    if start is not None:
        pauses.append({'t': start * hop_s, 'd': (len(silent) - start) * hop_s})
    sil_total = float(sum(p['d'] for p in pauses))

    return {
        'wav': wav, 'dur': dur, 'chars': per, 'lines': spans,
        'pauses': pauses, 'sil_total': sil_total,
        'f0': [None if (v is None or np.isnan(v)) else float(v) for v in f0],
        'db_rel': db_rel.tolist(), 'cent': cent.tolist(), 'hop_s': hop_s,
        'align_n': len(chars), 'n_expect': n_expect,
    }


def metrics(d: dict) -> dict:
    chars, lines, pauses = d['chars'], d['lines'], d['pauses']
    durs = np.array([c['d'] for c in chars])
    gaps = np.array([c['gap'] for c in chars if c['gap'] is not None])
    f0m = np.array([c['f0_med'] for c in chars if c['f0_med']])
    st = st_of(f0m)
    sts = np.array([st_of(c['f0_med']) for c in chars if c['f0_med']])

    # IOI(行内相邻字 onset 差)
    iois = []
    idx = 0
    for ln in lines:
        seg = chars[idx:idx + ln['n']]
        idx += ln['n']
        iois += [seg[i + 1]['s'] - seg[i]['s'] for i in range(len(seg) - 1)]
    iois = np.array(iois)

    # 板对齐度:每行 onset 对等间隔网格的偏差 RMS
    devs = []
    idx = 0
    for ln in lines:
        seg = chars[idx:idx + ln['n']]
        idx += ln['n']
        if len(seg) < 3:
            continue
        ons = np.array([c['s'] for c in seg])
        period = np.median(np.diff(ons))
        if period <= 0:
            continue
        phase = ons[0] + np.arange(len(ons)) * period
        devs.append(float(np.sqrt(np.mean((ons - phase) ** 2)) * 1000))
    grid_dev_ms = float(np.mean(devs)) if devs else None

    # PVI(相邻字时长成对变异指数)
    pvi = float(np.mean([2 * abs(b - a) / (a + b) for a, b in
                         zip([c['d'] for c in chars[:-1]], [c['d'] for c in chars[1:]])]))

    # 行内相邻字 F0 跳变(半音)
    jumps, idx = [], 0
    for ln in lines:
        seg = chars[idx:idx + ln['n']]
        idx += ln['n']
        sv = [st_of(c['f0_med']) for c in seg if c['f0_med']]
        jumps += [abs(b - a) for a, b in zip(sv[:-1], sv[1:])]
    jumps = np.array(jumps)

    # 行内 F0 变异 + declination(归一位置 vs 相对半音 回归斜率)
    slopes, idx = [], 0
    for ln in lines:
        seg = chars[idx:idx + ln['n']]
        idx += ln['n']
        sv = [st_of(c['f0_med']) if c['f0_med'] else None for c in seg]
        pts = [(i / (len(seg) - 1), v) for i, v in enumerate(sv) if v]
        if len(pts) >= 3:
            x, yy = zip(*pts)
            slopes.append(float(np.polyfit(x, np.array(yy) - np.mean(st), 1)[0]))
    decl = float(np.mean(slopes)) if slopes else None

    # 气口分级 + 位置
    b = {'b0<50ms': 0, 'b1_50_180': 0, 'b2_180_400': 0, 'b3_400+': 0}
    for g in gaps:
        if g < 0.05:
            b['b0<50ms'] += 1
        elif g < 0.18:
            b['b1_50_180'] += 1
        elif g < 0.40:
            b['b2_180_400'] += 1
        else:
            b['b3_400+'] += 1
    line_end_gaps = [ln['end_gap'] for ln in lines[:-1] if ln['end_gap'] is not None]
    mid_line_pause = [g for i, g in enumerate(gaps)
                      if g >= PAUSE_MIN_S]

    db_rel = np.array(d['db_rel'])
    voiced_db = db_rel[db_rel > -45]
    return {
        'dur_s': d['dur'],
        'n_chars': len(chars),
        'chars_per_s': len(chars) / (d['dur'] - d['sil_total']),
        'speech_ratio': 1 - d['sil_total'] / d['dur'],
        'char_dur_ms': {'mean': float(durs.mean() * 1000), 'median': float(np.median(durs) * 1000),
                        'cv': float(durs.std() / durs.mean()), 'p90': float(np.percentile(durs, 90) * 1000),
                        'drag600_pct': float((durs > 0.6).mean() * 100)},
        'ioi_ms': {'mean': float(iois.mean() * 1000), 'cv': float(iois.std() / iois.mean()),
                   'grid_dev_ms': grid_dev_ms, 'pvi': pvi},
        'f0': {'median_hz': float(np.median(f0m)), 'p5_hz': float(np.percentile(f0m, 5)),
               'p95_hz': float(np.percentile(f0m, 95)),
               'range_st': float(st_of(np.percentile(f0m, 95)) - st_of(np.percentile(f0m, 5))),
               'char_cv': float(np.std(sts) / np.mean(sts)),
               'adj_jump_st_mean': float(jumps.mean()), 'adj_jump_st_p90': float(np.percentile(jumps, 90)),
               'declination_st_per_line': decl},
        'energy': {'dyn_db': float(np.percentile(voiced_db, 95) - np.percentile(voiced_db, 10)),
                   'char_db_cv': float(np.std([c['db'] for c in chars]) / np.mean([c['db'] for c in chars]))},
        'breath': {'pause_n': len(pauses), 'sil_ratio': d['sil_total'] / d['dur'],
                   'buckets': b,
                   'line_end_gap_ms_mean': float(np.mean(line_end_gaps) * 1000) if line_end_gaps else None,
                   'line_end_gap_ms_max': float(np.max(line_end_gaps) * 1000) if line_end_gaps else None,
                   'midline_pause_n': len(mid_line_pause)},
        'timbre': {'centroid_hz': float(np.mean([c['cent'] for c in chars]))},
        'line_dur_cv': float(np.std([ln['e'] - ln['s'] for ln in lines if ln['s']]) /
                             np.mean([ln['e'] - ln['s'] for ln in lines if ln['s']])),
    }


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    lines = load_lines()
    aligner = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    raw = {}
    for name, wav in FILES.items():
        raw[name] = analyze(name, wav, lines, aligner)
    out = {'raw': raw, 'metrics': {k: metrics(v) for k, v in raw.items()}}
    with open(f'{OUT}/metrics.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False)
    for k, m in out['metrics'].items():
        print(f'\n===== {k} =====')
        print(json.dumps(m, ensure_ascii=False, indent=1))
    print('AUDIT_DONE', flush=True)


if __name__ == '__main__':
    main()
