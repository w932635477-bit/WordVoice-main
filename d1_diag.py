# D1' 诊断轮:验证首轮机器门翻车的三个归因假设(不改判据,只修尺子)
#   假设A 时长:MMS-FA 对增益/重合成音频的边界重判=测量方差(eng 臂数学上不可能改时长)
#   假设B F0:pit 臂非目标偏移=harvest 对重合成音频的估计系统偏差(测 identity 的非目标 F0 应同模式)
#   假设C 口径:pit 臂测量基线应为 identity(同为 pyworld 管道),与耳裁口径一致
# 运行:cd models/WordVoice-main && .venv/bin/python d1_diag.py 2>&1 | tee -a d1_run.log
import sys
from pathlib import Path

import numpy as np
import librosa
import pyworld
import soundfile as sf

ROOT = Path('/Users/weilei/DialVox Studio')
TMP = Path('d1_out')
TEXT = '新生儿没有牙'
TARGETS = [2, 4]
FRAME_MS = 5
BASE = [(0.080, 0.300), (0.500, 0.730), (0.850, 0.890), (1.190, 1.530), (1.590, 1.790), (1.920, 2.040)]
OTHERS = [i for i in range(6) if i not in TARGETS]


def med_f0(x, sr, lo, hi):
    f0, _ = pyworld.harvest(x.astype(np.float64), sr, frame_period=FRAME_MS)
    seg = f0[int(lo * 1000 / FRAME_MS):int(hi * 1000 / FRAME_MS)]
    v = seg[seg > 0]
    return np.median(v) if len(v) else 0.0


def main():
    x, sr = librosa.load(str(ROOT / 'outputs/e41_seg_08.wav'), sr=None)
    arms = {n: librosa.load(str(TMP / f'd1_{n}.wav'), sr=sr)[0] for n in
            ['identity', 'eng3', 'eng6', 'pit1', 'pit3']}
    for n in arms:
        assert len(arms[n]) == len(x), f'{n} 长度不等!'

    print('===== 假设A 时长硬验证(样本级)=====')
    for n, a in arms.items():
        corr = np.corrcoef(x[:len(a)], a[:len(x)])[0, 1]
        print(f'{n}: 长度相等✓ 全轨样本相关 {corr:.4f}')

    print('\n===== 假设B identity 的 F0 偏移(应为 pit 非目标同模式)=====')
    for i in OTHERS:
        f0o = med_f0(x, sr, *BASE[i])
        f0i = med_f0(arms['identity'], sr, *BASE[i])
        d = 1200 * np.log2(f0i / f0o) if f0o > 0 and f0i > 0 else 0
        print(f'非目标字{i}「{TEXT[i]}」: 原始{f0o:.0f}Hz identity{f0i:.0f}Hz -> {d:+.0f}c')

    print('\n===== 假设C pit 臂 vs identity 口径重测(管道内对照,与耳裁口径一致)=====')
    for name, need in [('pit1', 80), ('pit3', 250)]:
        a = arms[name]
        idn = arms['identity']
        tgt = [1200 * np.log2(med_f0(a, sr, lo, hi) / med_f0(idn, sr, lo, hi))
               if med_f0(idn, sr, lo, hi) > 0 else 0 for lo, hi in [BASE[i] for i in TARGETS]]
        oth = [1200 * np.log2(med_f0(a, sr, *BASE[i]) / med_f0(idn, sr, *BASE[i]))
               if med_f0(idn, sr, *BASE[i]) > 0 and med_f0(a, sr, *BASE[i]) > 0 else 0
               for i in OTHERS]
        ok = min(tgt) >= need and max(np.abs(oth)) <= 30
        print(f'{name}: 目标字 {["%+.0fc" % v for v in tgt]} 非目标 {["%+.0fc" % v for v in oth]}'
              f'  需要>= {need}c 且非目标<=30c  {"✓" if ok else "✗"}')

    print('\n===== 附:eng6 vs 原始(eng 管道空转=原始,基线不换)=====')
    a = arms['eng6']
    tgt = [20 * np.log10(np.sqrt(np.mean(a[int(lo*sr):int(hi*sr)] ** 2)) /
                         np.sqrt(np.mean(x[int(lo*sr):int(hi*sr)] ** 2)))
           for lo, hi in [BASE[i] for i in TARGETS]]
    print(f'eng6 目标字: {["%+.1fdB" % v for v in tgt]}(判据 >=5dB;字2 区间仅 40ms,淡化窗占半)')


if __name__ == '__main__':
    main()
