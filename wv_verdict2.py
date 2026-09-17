# 补三测机器裁决(预注册判据 docs/research/moss-interface-tooling-feasibility.md §五,跑前写死):
#   J4 eng:MMS-FA 定位目标词两字区间,RMS dB 差(high-low);非目标区漂移≥0.5dB 剔除
#   J5a pit:pyworld harvest(harvest+stonemask 5ms 60-700Hz,tpl_label.py 同尺)目标区间浊音中位数 cents 差;
#     非目标区漂移 ≥ 目标区差的50% 剔除(「显著」的跑前量化)
#   J5b ton:目标区间 F0 半音线性斜率(半音/s),配对差 ffall-rise <0 计对
#   J6 bnd:MMS-FA 气口位置字间间隙(后字start-前字end)ctrl-def;对齐崩则标记退能量法
# 运行:cd models/WordVoice-main && .venv/bin/python wv_verdict2.py
import sys
from pathlib import Path

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')

import numpy as np
import pyworld as pw
import torch
import torchaudio

from get_timestamp_mmsfa import MMSFA_Aligner

TMP = Path('wv_tri_out')
SENTS = [
    ("明天早上的火车会直接开往北京站", "北京"),
    ("这道数学题的答案其实非常简单", "非常"),
    ("图书馆里的学生都在安静地看书", "安静"),
    ("妈妈说晚饭吃饺子还要配点醋", "饺子"),
    ("公司通知大家下周一统一穿正装", "统一"),
    ("小区门口新开了一家早餐店", "早餐"),
    ("他每天坚持跑步已经整整三年了", "坚持"),
    ("这部电影的结尾让人非常感动", "结尾"),
]
J6_ROWS = [(0, 2), (4, 2), (6, 2), (16, 4), (20, 2), (23, 5)]
J6_DEF_SRC = {0: 'j2_L00.wav', 4: 'j2_L04.wav', 6: 'j2_L06.wav', 23: 'j3_L23_free.wav'}

ALIGNER = MMSFA_Aligner(model_path='checkpoints/mms_fa')


def load_mono(path):
    wav, sr = torchaudio.load(str(path))
    return wav.mean(dim=0).numpy().astype(np.float64), sr


def align(path, text):
    words = ALIGNER.infer(str(path), ' '.join(text), 'zh')
    assert ''.join(w['word'] for w in words) == text, \
        f"{Path(path).name} 对齐字数不符: {[w['word'] for w in words]}"
    return words


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-8)


def f0_track(x, sr):
    f0, t = pw.harvest(np.ascontiguousarray(x), sr, frame_period=5.0,
                       f0_floor=60.0, f0_ceil=700.0)
    return pw.stonemask(x, f0, t, sr), t


def voiced_f0(f0, t, b, e):
    seg = f0[(t >= b) & (t < e)]
    v = seg[seg > 0]
    return v if len(v) >= 3 else None


def seg_pair(path, text, idx):
    """返回 (目标词两字区间秒, 非目标区两段秒列表)"""
    words = align(path, text)
    b, e = words[idx]['start'], words[idx + 1]['end']
    rest = [(0.0, b), (e, words[-1]['end'])]
    return (b, e), rest


def j4():
    print('===== J4 重音 eng(high=0.95 vs low=0.05;目标词 RMS dB 差)=====')
    diffs, kept = [], []
    for i, (text, target) in enumerate(SENTS):
        idx = text.find(target)
        (b, e), rest = seg_pair(TMP / f'j4_{i+1:02d}_high.wav', text, idx)
        # 非目标区取 high 版对齐(两版同句同文本,对齐差异忽略;只查全局漂移)
        d_rest = []
        for p in (TMP / f'j4_{i+1:02d}_high.wav', TMP / f'j4_{i+1:02d}_low.wav'):
            x, sr = load_mono(p)
            tgt_db = rms_db(x[int(b * sr):int(e * sr)])
            rest_db = rms_db(np.concatenate([x[int(a * sr):int(c * sr)] for a, c in rest]))
            d_rest.append((tgt_db, rest_db))
        d_tgt = d_rest[0][0] - d_rest[1][0]
        d_oth = d_rest[0][1] - d_rest[1][1]
        drift = abs(d_oth) >= 0.5
        kept.append(not drift)
        diffs.append(d_tgt if not drift else None)
        print(f'句{i+1} 『{target}』: 目标dB差={d_tgt:+.2f}  非目标dB差={d_oth:+.2f}'
              f'{"  [剔除:全局漂移]" if drift else ""}')
    valid = [d for d in diffs if d is not None]
    if len(valid) < 5:
        print(f'有效句 {len(valid)}/8 <5 -> 定向性无法归因')
        return
    wins = sum(d > 0 for d in valid)
    avg = float(np.mean(valid))
    print(f'方向正确 {wins}/8, 平均dB差 {avg:+.2f} -> ' +
          ('活(>=6 且 >=1.0dB)' if wins >= 6 and avg >= 1.0 else
           '死(<4 或 <0.5dB)' if wins < 4 or avg < 0.5 else '弱活'))


def _f0_med_slope(path, text, idx):
    """(目标区间F0中位数Hz, 目标区间半音斜率/s, 非目标区F0中位数Hz)"""
    (b, e), rest = seg_pair(path, text, idx)
    x, sr = load_mono(path)
    f0, t = f0_track(x, sr)
    v = voiced_f0(f0, t, b, e)
    if v is None:
        return None
    tv = t[(t >= b) & (t < e)][f0[(t >= b) & (t < e)] > 0]
    st = 12 * np.log2(v / 100.0)  # 半音(基准100Hz,差值用斜率不受基准影响)
    slope = float(np.polyfit(tv - tv[0], st, 1)[0])
    roth = [voiced_f0(f0, t, a, c) for a, c in rest]
    roth = [q for q in roth if q is not None]
    med_rest = float(np.median(np.concatenate(roth))) if roth else None
    return float(np.median(v)), slope, med_rest


def j5a():
    print('===== J5a 音高 pit(+0.8 vs -0.8;目标词 F0 中位数 cents 差)=====')
    diffs, note = [], []
    for i, (text, target) in enumerate(SENTS):
        idx = text.find(target)
        try:
            hi = _f0_med_slope(TMP / f'j5a_{i+1:02d}_hi.wav', text, idx)
            lo = _f0_med_slope(TMP / f'j5a_{i+1:02d}_lo.wav', text, idx)
            assert hi and lo and hi[2] and lo[2]
        except (AssertionError, TypeError):
            note.append(f'句{i+1}:浊音帧不足,跳过')
            diffs.append(None)
            continue
        cents = 1200 * np.log2(hi[0] / lo[0])
        drift = abs(1200 * np.log2(hi[2] / lo[2])) >= abs(cents) * 0.5
        diffs.append(None if drift else cents)
        print(f'句{i+1} 『{target}』: hi中位={hi[0]:.0f}Hz lo中位={lo[0]:.0f}Hz -> {cents:+.0f} cents'
              f'  非目标漂移={1200*np.log2(hi[2]/lo[2]):+.0f}'
              f'{"  [剔除:漂移≥目标50%]" if drift else ""}')
    for m in note:
        print(m)
    valid = [d for d in diffs if d is not None]
    if len(valid) < 5:
        print(f'有效句 {len(valid)}/8 <5 -> 定向性无法归因')
        return
    wins = sum(d > 0 for d in valid)
    avg = float(np.mean(valid))
    print(f'方向正确 {wins}/8, 平均 {avg:+.0f} cents -> ' +
          ('活(>=6 且 >=20cents)' if wins >= 6 and avg >= 20 else
           '死(<4 或 <10cents)' if wins < 4 or avg < 10 else '弱活'))


def j5b():
    print('===== J5b 调形 ton(ffall vs rise;目标词 F0 半音斜率配对差)=====')
    diffs = []
    for i, (text, target) in enumerate(SENTS):
        idx = text.find(target)
        try:
            ff = _f0_med_slope(TMP / f'j5b_{i+1:02d}_ffall.wav', text, idx)
            ri = _f0_med_slope(TMP / f'j5b_{i+1:02d}_rise.wav', text, idx)
            assert ff and ri
        except (AssertionError, TypeError):
            print(f'句{i+1} 『{target}』: 浊音帧不足,跳过')
            diffs.append(None)
            continue
        d = ff[1] - ri[1]
        diffs.append(d)
        print(f'句{i+1} 『{target}』: ffall斜率={ff[1]:+.2f} rise斜率={ri[1]:+.2f} st/s -> 差 {d:+.2f}'
              f'{"  ✓" if d < 0 else "  ✗"}')
    valid = [d for d in diffs if d is not None]
    if len(valid) < 5:
        print(f'有效句 {len(valid)}/8 <5 -> 定向性无法归因')
        return
    wins = sum(d < 0 for d in valid)
    print(f'配对正确(ffall更降) {wins}/8 -> ' +
          ('活(>=6)' if wins >= 6 else '死(<=4)' if wins <= 4 else '弱活'))


def j6():
    print('===== J6 气口 bnd(单点 b4 vs default;气口位置字间间隙差)=====')
    import json
    tpl = json.load(open('/Users/weilei/DialVox Studio/templates/_intake/山东数来宝/tpl_std.json'))['std']
    bnd = [0]
    for ln in tpl['line_lens']:
        bnd.append(bnd[-1] + ln)
    texts = tpl['texts']
    wins = 0
    for r, gidx in J6_ROWS:
        text = ''.join(texts[bnd[r]:bnd[r + 1]])
        try:
            wc = align(TMP / f'j6_L{r:02d}_ctrl.wav', text)
            src = J6_DEF_SRC.get(r, f'j6_L{r:02d}_def.wav')
            wd = align(TMP / src, text)
            gc = wc[gidx + 1]['start'] - wc[gidx]['end']
            gd = wd[gidx + 1]['start'] - wd[gidx]['end']
        except AssertionError as ex:
            print(f'行{r}: 对齐失败({ex}) -> 退能量法(手动)')
            continue
        d = (gc - gd) * 1000
        win = d >= 150
        wins += win
        print(f'行{r} 气口@字{gidx}后: ctrl间隙={gc:.2f}s def间隙={gd:.2f}s -> 差 {d:+.0f}ms'
              f'{"  ✓" if win else "  ✗"}')
    print(f'达标(>=+150ms) {wins}/6 -> ' +
          ('活(>=4)' if wins >= 4 else '死(<=2)' if wins <= 2 else '弱活'))


if __name__ == '__main__':
    j4()
    print()
    j5a()
    print()
    j5b()
    print()
    j6()
