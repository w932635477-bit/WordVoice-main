# D2 阶段0:0c SQUIM区分力抽验 + 0d ffmpeg/librosa增益对比 + 0e 高频占比定复合臂flat
# 判据口径=预注册(d1-dsp同款 vs 原始同字区间差分);0e目标=双门瓶颈裕量最大化
# 运行:cd models/WordVoice-main && .venv/bin/python d2_stage0.py 2>&1 | tee d2_stage0.log
import json
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf

ROOT = Path('/Users/weilei/DialVox Studio')
OUT = ROOT / 'outputs'
SRC = ROOT / 'outputs/e41_seg_08.wav'
TEXT = '新生儿没有牙'
TARGETS = [2, 4]
BASE = [(0.080, 0.300), (0.500, 0.730), (0.850, 0.890), (1.190, 1.530), (1.590, 1.790), (1.920, 2.040)]
N_FFT, HOP, CROSS_MS = 2048, 512, 20
KNEE_HZ, BAND = 2000.0, (2000.0, 8000.0)
TILT_DB = 8.0          # 高频档(预注册不变)
GATE_FULL, GATE_BAND = 5.0, 2.0   # 全频RMS门 / 带差门(预注册不变)


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)


def gain_flat(x, sr, span, db):
    """d1_dsp 同款管道:单区间平坦增益,20ms淡化(0d对比用)"""
    S = librosa.stft(x, n_fft=N_FFT, hop_length=HOP)
    t = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=HOP)
    lo, hi = span
    fade = CROSS_MS / 1000
    env = np.zeros_like(t)
    for i, tt in enumerate(t):
        if lo + fade <= tt <= hi - fade:
            env[i] = 1.0
        elif lo - fade < tt < lo + fade:
            env[i] = (tt - (lo - fade)) / (2 * fade)
        elif hi - fade < tt < hi + fade:
            env[i] = ((hi + fade) - tt) / (2 * fade)
    g = 10 ** (db / 20)
    return librosa.istft(S * (1 + (g - 1) * env), hop_length=HOP, length=len(x))


def main():
    x, sr = librosa.load(str(SRC), sr=None)
    result = {}

    print('===== 0c SQUIM 区分力抽验(e41 既有 3 版)=====')
    try:
        import torch
        from torchaudio.pipelines import SQUIM_OBJECTIVE
        m = SQUIM_OBJECTIVE.get_model()
        for name in ['e41_L07', 'e41_L08', 'e41_L09']:
            wav, wsr = librosa.load(str(OUT / f'{name}.wav'), sr=16000, mono=True)
            t16 = torch.from_numpy(wav).unsqueeze(0)
            stoi, pesq, sisdr = m(t16)
            print(f'{name}: STOI={stoi.item():.4f} PESQ={pesq.item():.3f} SI-SDR={sisdr.item():.2f}dB')
            result[f'squim_{name}'] = [round(stoi.item(), 4), round(pesq.item(), 3), round(sisdr.item(), 2)]
    except Exception as e:
        print(f'SQUIM 抽验异常(降级:退人耳粗筛): {e}')
        result['squim'] = 'FAIL'

    print('\n===== 0d ffmpeg vs librosa 增益一致性(字4 +6dB)=====')
    ff, _ = librosa.load(str(OUT / 'd2_handcraft_eng6.wav'), sr=sr)
    lo, hi = BASE[4]
    lib = gain_flat(x, sr, (lo, hi), 6.0)
    sf.write(str(OUT / 'd2_0d_eng6_librosa.wav'), lib, sr)
    g_ff = rms_db(ff[int(lo*sr):int(hi*sr)]) - rms_db(x[int(lo*sr):int(hi*sr)])
    g_lib = rms_db(lib[int(lo*sr):int(hi*sr)]) - rms_db(x[int(lo*sr):int(hi*sr)])
    d_dev = abs(g_ff - g_lib)
    print(f'ffmpeg 兑现 {g_ff:+.2f}dB / librosa 兑现 {g_lib:+.2f}dB / 偏差 {d_dev:.2f}dB'
          f'  {"≤1dB ✓(ffmpeg可用于快路)" if d_dev <= 1.0 else ">1dB ✗(弃ffmpeg快路)"}')
    result['dev_ff_lib_db'] = round(d_dev, 2)

    print('\n===== 0e 高频占比实测与复合臂 flat 定案 =====')
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    t = librosa.frames_to_time(np.arange(-1), sr=sr, hop_length=HOP)  # placeholder
    S = np.abs(librosa.stft(x, n_fft=N_FFT, hop_length=HOP)) ** 2
    t = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=HOP)
    hi_m = freqs >= KNEE_HZ
    band_m = (freqs >= BAND[0]) & (freqs <= BAND[1])
    chars = {}
    for i in TARGETS:
        lo, hi = BASE[i]
        fr = (t >= lo) & (t <= hi)
        p_all, p_hi = S[:, fr].sum(), S[hi_m, :][:, fr].sum()
        r = float(p_hi / p_all)
        full_at4 = 10 * np.log10((1 - r) * 10 ** (4.0 / 10) + r * 10 ** (TILT_DB / 10))
        chars[i] = r
        print(f'字{i}「{TEXT[i]}」区间 {lo:.3f}-{hi:.3f}s: 高频占比 r={r:.4f}'
              f'  [自洽校验: flat=4 预测 {full_at4:+.2f}dB, agent3 实测模拟 +4.27dB]')

    def full_of(i, flat):
        r = chars[i]
        return 10 * np.log10((1 - r) * 10 ** (flat / 10) + r * 10 ** (TILT_DB / 10))

    # 双门 min 口径:min_full>=5 且 min(带差)=8-max_full>=2 → flat 使瓶颈裕量最大化
    grid = np.arange(4.0, 7.01, 0.01)
    best, best_flat = -9e9, None
    for f in grid:
        fulls = [full_of(i, f) for i in TARGETS]
        slack = min(min(fulls) - GATE_FULL, (TILT_DB - max(fulls)) - GATE_BAND)
        if slack > best:
            best, best_flat = slack, float(f)
    fulls = [round(full_of(i, best_flat), 2) for i in TARGETS]
    print(f'flat* = {best_flat:.2f}dB → 两字全频增益预测 {fulls}dB'
          f'  门1瓶颈裕量 {min(fulls)-GATE_FULL:+.2f}dB / 门2瓶颈裕量 {TILT_DB-max(fulls)-GATE_BAND:+.2f}dB')
    print(f'瓶颈裁决: {"双门均有≥0.3dB理论裕量 ✓" if best >= 0.3 else ("裕量<0.3dB,注记后照跑" if best >= 0 else "无解,按降级表用r=4.2%模拟值")}')
    result['r_hi'] = {str(i): round(chars[i], 4) for i in TARGETS}
    result['flat_db'] = round(best_flat, 2)
    result['slack_db'] = round(best, 2)

    json.dump(result, open(OUT / 'd2_0e.json', 'w'), ensure_ascii=False, indent=1)
    print('\n落盘: outputs/d2_0e.json')


if __name__ == '__main__':
    main()
