# -*- coding: utf-8 -*-
"""语料拖腔验收门:量化字间间隙中「拖腔」占比(声学口径,与 E4/follow3 同判据)。

用法:
    python audit_drag_corpus.py <dsp.jsonl> <audio_dir> [--gate 30]

判据:字间 gap >= 40ms 且 能量落差 < 10dB(与有声参照 p70 比)= 拖腔。
来源:2026-09-14 训练标注链审计(报告 §10)。新语料准入标准:拖腔间隙占比 >= 30%
(星爷模板实测 46% 为上界参照;slb_full 旧语料 0.5% = 拖腔缺失实锤)。"""
import argparse
import json
import os

import librosa
import numpy as np

SR = 24000
DRAG_DB = 10.0
MIN_GAP_S = 0.04


def frame_db(x, sr, win=0.025, hop=0.010):
    W, H = int(win * sr), int(hop * sr)
    n = max(1, 1 + (len(x) - W) // H)
    idx = np.arange(W)[None, :] + H * np.arange(n)[:, None]
    return 20 * np.log10(np.sqrt((x[idx] ** 2).mean(axis=1) + 1e-20) + 1e-12), H / sr


def seg_db(db, t0, t1, hop):
    a, b = max(0, int(t0 / hop)), min(len(db), int(t1 / hop))
    if b - a < 2:
        return None
    m = b - a
    lo, hi = a + int(m * 0.2), b - int(m * 0.2)
    if hi - lo < 1:
        lo, hi = a, b
    return float(db[lo:hi].mean())


def audit(jsonl_path, wav_dir):
    utts = [json.loads(l) for l in open(jsonl_path, encoding='utf-8')]
    n_gap = n_drag = 0
    t_drag = t_total = 0.0
    durs_tok = []
    bnd_drag = {}
    for u in utts:
        wav = os.path.join(wav_dir, u['audio_path'])
        if not os.path.exists(wav):
            continue
        y, _ = librosa.load(wav, sr=SR, mono=True)
        db, hop = frame_db(y, SR)
        words = u['mfa_words']
        t_total += len(y) / SR
        segdbs = [v for v in (seg_db(db, w['start'], w['end'], hop) for w in words)
                  if v is not None]
        if not segdbs:
            continue
        vref = float(np.percentile(segdbs, 70))
        for k, w in enumerate(words):
            s = int(w['start'] * 25 + 0.6)
            e = max(s + 1, int(w['end'] * 25 + 0.6))
            durs_tok.append(e - s)
            if k + 1 >= len(words):
                continue
            gap = words[k + 1]['start'] - w['end']
            if gap < MIN_GAP_S:
                continue
            g_db = seg_db(db, w['end'], words[k + 1]['start'], hop)
            if g_db is None:
                continue
            n_gap += 1
            b = u['bnd'][k]
            if vref - g_db < DRAG_DB:
                n_drag += 1
                t_drag += gap
                bnd_drag[b] = bnd_drag.get(b, 0) + 1
    durs = np.array(durs_tok)
    return {
        'utts': len(utts), 'words': len(durs), 'n_gap': n_gap, 'n_drag': n_drag,
        'drag_pct': 100.0 * n_drag / max(1, n_gap), 't_drag': t_drag, 't_total': t_total,
        'dur_p95': float(np.percentile(durs, 95)), 'dur_max': int(durs.max()),
        'n_ge15': int((durs >= 15).sum()), 'n_ge20': int((durs >= 20).sum()),
        'drag_by_bnd': bnd_drag,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jsonl')
    ap.add_argument('wav_dir')
    ap.add_argument('--gate', type=float, default=30.0,
                    help='拖腔间隙占比准入阈值(%%),默认 30')
    ap.add_argument('--ge15-min', type=int, default=1200,
                    help='>=15帧(0.6s)字数下限(整批,折算后口径),默认 1200')
    ap.add_argument('--ge20-min', type=int, default=300,
                    help='>=20帧(0.8s)字数下限(整批,折算后口径),默认 300')
    args = ap.parse_args()
    r = audit(args.jsonl, args.wav_dir)
    print(f"utts={r['utts']} words={r['words']} 间隙={r['n_gap']} "
          f"拖腔={r['n_drag']}({r['drag_pct']:.0f}%) {r['t_drag']:.1f}s/{r['t_total']:.0f}s")
    print(f"dur: p95={r['dur_p95']:.0f}帧 max={r['dur_max']}帧 "
          f">=15帧={r['n_ge15']} >=20帧={r['n_ge20']}  拖腔按bnd分布={r['drag_by_bnd']}")
    # 双门:声学拖腔占比(教"延续") + 长档字绝对数(教"深拖";官方语料该档仅 0.17%,近乎真空)
    ok_drag = r['drag_pct'] >= args.gate
    ok_len = r['n_ge15'] >= args.ge15_min and r['n_ge20'] >= args.ge20_min
    print(f"验收门①拖腔占比>={args.gate:.0f}%: {'PASS' if ok_drag else 'FAIL'}; "
          f"门②长档字>=15帧×{args.ge15_min}/>=20帧×{args.ge20_min}: "
          f"{'PASS' if ok_len else 'FAIL'}({r['n_ge15']}/{r['n_ge20']})")
    print('总判定:', 'PASS' if ok_drag and ok_len else 'FAIL')


if __name__ == '__main__':
    main()
