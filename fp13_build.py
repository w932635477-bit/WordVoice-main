# -*- coding: utf-8 -*-
"""⑬标签克隆实验·指纹→control_dict 转换(2026-09-14)。
数据源:gap_audit/metrics.json raw.orig(星爷原版290字 s/e/d/gap)+⑪b wav 重算帧级。
公式逐行复刻 xxh_tools/get_dsp.py(F0/eng 归一链+ton 调形分类),推理端量化钳 bin19。
产出 probe_out/dur探针/fp13_commands.json:a组(dur/bnd)/b组(+pit/ton/eng)/c组(空)。
口径注:pyin(65-500)代 crepe、24kHz/hop256 代 16kHz,均值池化受帧域差异<1bin。"""
import json
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

sys.path.append('xxh_tools')
from get_dsp import get_tone_category  # noqa: E402  纯函数,阈值 thresh_a=0.05/thresh_b=0.03 同源

AUDIT = 'probe_out/dur探针/gap_audit/metrics.json'
WAV = 'probe_out/dur探针/⑪b对照-星爷原版71s.wav'
OUT = 'probe_out/dur探针/fp13_commands_r2.json'
SR, HOP = 24000, 256
FIXED_F0_MIN, FIXED_F0_MAX = 4.0, 6.3   # get_dsp.py:15-16
FIXED_EN_MIN, FIXED_EN_MAX = -8.0, -0.5  # get_dsp.py:17-18 (自然log域,非dB)
LOW_THR = 2.0                            # get_dsp.py:20
TRANSFER = 1.15                          # ⑭二轮:⑬实测逐字执行比0.87的倒数(1.43过矫)


def norm(x, lo, hi, t_lo, t_hi):
    x = np.clip(x, lo, hi)
    return (x - lo) / (hi - lo) * (t_hi - t_lo) + t_lo


def sg(y, w):
    from scipy.signal import savgol_filter, medfilt
    return savgol_filter(medfilt(y, 3), w, 2) if len(y) > w else y


def frame_curves():
    """复刻 get_dsp 帧级链:log→插值→S-G→归一(F0[-1,1]/eng[0,5])。"""
    import librosa
    y, _ = librosa.load(WAV, sr=SR, mono=True)
    f0, vflag, vprob = librosa.pyin(y, fmin=65.0, fmax=500.0, sr=SR,
                                    frame_length=1024, hop_length=HOP)
    rms = librosa.feature.rms(y=y, frame_length=HOP, hop_length=HOP, center=True)[0]
    n = min(len(f0), len(rms))
    f0, rms, vflag, vprob = f0[:n], rms[:n], vflag[:n], vprob[:n]
    lf0 = np.log(f0 + 1e-8)
    voiced = vflag & (vprob > 0.5)
    vi = np.where(voiced)[0]
    if np.sum(voiced) > 1:  # Pchip 插值填 unvoiced(get_dsp:277-281)
        itp = PchipInterpolator(vi, lf0[vi], extrapolate=False)
        lf0 = itp(np.arange(n))
        lf0[:vi[0]], lf0[vi[-1] + 1:] = lf0[vi[0]], lf0[vi[-1]]
    lf0 = sg(lf0, 9)                                   # get_dsp:284
    eng = sg(np.log(rms + 1e-8), 7)                    # get_dsp:285,260
    f0n = norm(lf0, FIXED_F0_MIN, FIXED_F0_MAX, -1, 1)  # get_dsp:289
    engn = np.maximum(norm(eng, FIXED_EN_MIN, FIXED_EN_MAX, 0, 5), LOW_THR)  # get_dsp:288,296
    ft = np.arange(n) * HOP / SR
    return f0n, engn, ft


def pool_word(s, e, f0n, engn, ft):
    """字级池化,core span 10%-90%(F0/ton)、全 span top50%(eng),get_dsp:310-350。"""
    dur = e - s
    cs, ce = s + dur * 0.10, s + dur * 0.90
    idx = np.where((ft >= cs) & (ft < ce))[0]
    if idx.size < 4:
        pit = float(np.mean(f0n[idx])) if idx.size else 0.0
        ton = 'flat'
    else:
        y16 = np.interp(np.linspace(0, 1, 16), np.linspace(0, 1, idx.size), f0n[idx])
        a, b = np.polyfit(np.linspace(-1, 1, 16), y16, 2)[:2]
        ton = get_tone_category(a, b)
        pit = float(np.mean(f0n[idx]))
    eidx = np.where((ft >= s) & (ft < e))[0]           # eng 全 span
    if eidx.size >= 4:
        k = max(1, int(eidx.size * 0.5))
        ev = float(np.mean(np.partition(engn[eidx], -k)[-k:]))
    elif eidx.size:
        ev = float(np.mean(engn[eidx]))
    else:
        ev = LOW_THR
    eng = (ev - LOW_THR) / (5 - LOW_THR)               # get_dsp:349
    # 终值:clip→重展(get_dsp:365-368)
    pit = -1 + (np.clip(pit, -0.8, 0.75) + 0.8) * (2.0 / 1.55)
    eng = (np.clip(np.clip(eng, 0, 1), 0.13, 0.95) - 0.13) / 0.82
    return float(pit), ton, float(eng)


def bnd_of(gap):
    if gap is None:
        return 'b3'  # 末字默认行尾档
    if gap <= 0:
        return 'b0'
    if gap <= 0.05:
        return 'b1'
    if gap <= 0.18:
        return 'b2'
    return 'b3' if gap <= 0.40 else 'b4'


def bnd_cmd(gap):
    """⑭二轮降档:执行比补偿 b2→b1/b3→b2/b4→b3。
    b1 是地板档保留(降 b0 会抹掉 82 个小气口);b4 命令字实测不执行(~100ms)须降档。
    预估 Σgap≈32s vs 原版30.4s(⑬为43.7s)。"""
    lv = int(bnd_of(gap)[-1])
    return f'b{lv if lv <= 1 else lv - 1}'


def main():
    d = json.load(open(AUDIT, encoding='utf-8'))
    chars, lines = d['raw']['orig']['chars'], d['raw']['orig']['lines']
    assert len(chars) == 290, f'字数 {len(chars)}≠290'
    f0n, engn, ft = frame_curves()
    # 单元=两行一联(star_full_gen 口径)
    units, off = [], 0
    for i in range(0, len(lines), 2):
        seg = lines[i:i + 2]
        n = sum(l['n'] for l in seg)
        units.append((off, off + n))
        off += n
    cmd = {'a': [], 'b': [], 'meta': {'transfer': TRANSFER, 'n_units': len(units)}}
    for u0, u1 in units:
        dur_a, bnd_a, pit_b, ton_b, eng_b = {}, {}, {}, {}, {}
        for gi in range(u0, u1):
            c = chars[gi]
            tok = max(min(int(c['d'] * 1000 * TRANSFER / 40), 34), 1)  # 钳[1,34],34=安全顶(35=mask)
            j = gi - u0
            dur_a[j] = tok * 40
            bnd_a[j] = bnd_cmd(c['gap'])
            pit, ton, eng = pool_word(c['s'], c['e'], f0n, engn, ft)
            pit_b[j] = round(pit, 4)
            ton_b[j] = ton
            eng_b[j] = round(eng, 4)
        cmd['a'].append({'dur': dur_a, 'bnd': bnd_a})
        cmd['b'].append({'dur': dur_a, 'bnd': bnd_a, 'pit': pit_b, 'ton': ton_b, 'eng': eng_b})
    # 自检:量化域无 mask 档
    for grp, keys in (('a', ('dur', 'bnd')), ('b', ('dur', 'bnd', 'pit', 'ton', 'eng'))):
        for u in cmd[grp]:
            assert all(1 <= v / 40 <= 34 for v in u['dur'].values())
            assert all(v in ('b0', 'b1', 'b2', 'b3', 'b4') for v in u['bnd'].values())
            if 'pit' in u:
                assert all(-1 <= v <= 1 for v in u['pit'].values()), 'pit 越域'
                assert all(0 <= v <= 1 for v in u['eng'].values()), 'eng 越域'
                assert all(t in ('flat', 'rise', 'rrise', 'fall', 'ffall', 'peak', 'valley')
                           for t in u['ton'].values())
    n_cmd = sum(len(u['dur']) for u in cmd['a'])
    all_pit = [v for u in cmd['b'] for v in u['pit'].values()]
    all_eng = [v for u in cmd['b'] for v in u['eng'].values()]
    tons = [t for u in cmd['b'] for t in u['ton'].values()]
    bnds = [v for u in cmd['a'] for v in u['bnd'].values()]
    from collections import Counter
    print(f'{len(units)}单元/{n_cmd}字命令 | pit[{min(all_pit):+.2f},{max(all_pit):+.2f}] '
          f'eng[{min(all_eng):.2f},{max(all_eng):.2f}]')
    print('ton:', dict(Counter(tons)))
    print('bnd:', dict(Counter(bnds)))
    # 量化后 bin 复核(推理端口径)
    bins_p = [int((v + 0.999) * 10) for v in all_pit]
    bins_e = [int((v - 0.001) * 20) for v in all_eng]
    assert max(bins_p) <= 19 and max(bins_e) <= 19, '撞 mask 档'
    print(f'pit bins[{min(bins_p)},{max(bins_p)}] eng bins[{min(bins_e)},{max(bins_e)}] 无mask档')
    json.dump(cmd, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False)
    print('FP13_BUILD_DONE →', OUT)


if __name__ == '__main__':
    main()
