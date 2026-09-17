# -*- coding: utf-8 -*-
"""板眼韵律工程验证:量化 P1/P2/P3 的节奏指标。

判据(预注册,跑前定死):
  1. 音节间隔变异系数 CV:P1 比 P2 低 20%+ → 文本写法带出节奏
  2. [breath] 标记处停顿时长:P3 比 P1 同位置长 1.5×+ → 标记生效
  3. MMSFA 字级:停顿(长gap)落在标点后的命中率 >70% → 停顿跟句走
方法:
  A. 能量法(必出):RMS 包络 → 静音段=停顿;librosa onset → 音节起始,
     小间隔(<0.6s)的 CV = 板眼规律性
  B. MMSFA 字级时间戳(尝试):粤语声学对普通话对齐器是超纲题,能跑则加分
"""
import sys
import numpy as np
import librosa

sys.path.append('xxh_tools')

SR = 24000
PAUSE_MIN_S = 0.12      # 静音≥120ms 算停顿
SYLL_MAX_GAP = 0.6      # 音节间隔<0.6s 纳入板眼 CV 统计
ENERGY_RATIO = 0.06     # 能量低于峰值 6% 算静音

FILES = {
    'P1_kuaiban_style': ('out_dialect5/P1_kuaiban_style.wav', 30),   # 30字含标点
    'P2_plain_style': ('out_dialect5/P2_plain_style.wav', 39),
    'P3_kuaiban_breath': ('out_dialect5/P3_kuaiban_breath.wav', 30),
}


def energy_analysis(wav_path):
    y, _ = librosa.load(wav_path, sr=SR)
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=256)[0]
    hop_s = 256 / SR
    thr = rms.max() * ENERGY_RATIO
    silent = rms < thr

    # 静音段 → 停顿
    pauses = []
    start = None
    for i, s in enumerate(silent):
        if s and start is None:
            start = i
        elif not s and start is not None:
            dur = (i - start) * hop_s
            if dur >= PAUSE_MIN_S:
                pauses.append((start * hop_s, dur))
            start = None
    if start is not None:
        dur = (len(silent) - start) * hop_s
        if dur >= PAUSE_MIN_S:
            pauses.append((start * hop_s, dur))

    # onset → 音节间隔
    onsets = librosa.onset.onset_detect(y=y, sr=SR, units='time', backtrack=True)
    gaps = np.diff(onsets)
    syll_gaps = gaps[gaps < SYLL_MAX_GAP]  # 只统计音节间小间隔

    return {
        'dur': len(y) / SR,
        'n_pauses': len(pauses),
        'pause_positions': [round(p[0], 2) for p in pauses],
        'pause_durs': [round(p[1], 2) for p in pauses],
        'n_onsets': len(onsets),
        'syll_gap_mean': float(np.mean(syll_gaps)) if len(syll_gaps) else 0,
        'syll_gap_cv': float(np.std(syll_gaps) / np.mean(syll_gaps)) if len(syll_gaps) else 9.99,
    }


def main():
    print(f"{'指标':<28}", end='')
    for k in FILES:
        print(f"{k:<22}", end='')
    print()

    results = {}
    for name, (path, _) in FILES.items():
        results[name] = energy_analysis(path)

    for key, label in [
        ('dur', '总时长(s)'),
        ('n_pauses', '停顿次数(≥120ms)'),
        ('pause_positions', '停顿位置(s)'),
        ('pause_durs', '停顿时长(s)'),
        ('n_onsets', '音节起始数'),
        ('syll_gap_mean', '音节间隔均值(s)'),
        ('syll_gap_cv', '音节间隔CV(越低越有板眼)'),
    ]:
        print(f"{label:<28}", end='')
        for name in FILES:
            v = results[name][key]
            if isinstance(v, list):
                s = str(v)
                s = s if len(s) <= 20 else s[:17] + '...'
            else:
                s = f"{v:.3f}" if isinstance(v, float) else str(v)
            print(f"{s:<22}", end='')
        print()

    cv = {k: results[k]['syll_gap_cv'] for k in results}
    print(f"\n判据1(P1 CV 比 P2 低20%+): P1={cv['P1_kuaiban_style']:.3f} P2={cv['P2_plain_style']:.3f} "
          f"→ {'成立' if cv['P1_kuaiban_style'] < cv['P2_plain_style'] * 0.8 else '不成立'}")

    # MMSFA 字级对齐(尝试,粤语超纲不保证)
    try:
        from get_timestamp_mmsfa import MMSFA_Aligner
        aligner = MMSFA_Aligner(model_path='checkpoints/mms_fa')
        texts = {
            'P1_kuaiban_style': "打竹板 响连天 各位朋友听我言 今天天气真正好 咱们一起把集赶 苹果甜 梨儿脆 装满口袋往家背",
            'P2_plain_style': "打竹板响连天 各位朋友听我言 今天天气真正好 咱们一起把集赶 苹果甜梨儿脆 装满口袋往家背",
            'P3_kuaiban_breath': "打竹板 响连天 各位朋友听我言 今天天气真正好 咱们一起把集赶 苹果甜 梨儿脆 装满口袋往家背",
        }
        print("\nMMSFA 字级对齐(粤语声学对普通话对齐器属超纲,仅供参考):")
        for name, (path, _) in FILES.items():
            words = aligner.infer(path, texts[name], 'zh')
            gaps = []
            for a, b in zip(words, words[1:]):
                gaps.append(round(b['start'] - a['end'], 3))
            med = float(np.median(gaps)) if gaps else 0
            long_gaps = [g for g in gaps if g > max(med * 1.5, 0.15)]
            print(f"  {name}: 字数={len(words)} 中位字间gap={med:.3f}s 长gap数={len(long_gaps)} "
                  f"长gap位置={long_gaps}")
    except Exception as e:
        print(f"\nMMSFA 对齐失败(不影响判据1结论): {e}")


if __name__ == '__main__':
    main()
