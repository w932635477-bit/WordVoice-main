# D2 臂C:D1″ 复合增益三修饰臂(预注册 round3 §臂C + d2-execution-plan 阶段3)
#   频率依赖增益:2kHz shelf 阶跃 fc_db=where(freqs<2000, flat, tilt)——预注册「阶跃读法」定案
#   (计划字面 interp[flat,tilt,tilt]=线性爬升读法,与 0e 反解二值模型矛盾,按预注册原文裁决,注记)
#   淡化窗自适应:区间>80ms 用 20ms 窗,<=80ms 全区间增益不淡化(修 D1' 字2 死因)
#   三修饰臂:comp(5.06,8.0)=判活对象 / tilt(0,4)消融 / energy(8,8)消融+eng8复验
#   identity=STFT 空转门(<=0.5dB);时长门=样本级长度 assert+MMS-FA 位移仅记录
# 运行:cd models/WordVoice-main && .venv/bin/python d2_dsp.py 2>&1 | tee d2_dsp.log
import json
import random
import shutil
import sys
from pathlib import Path

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')

import numpy as np
import librosa
import soundfile as sf

from get_timestamp_mmsfa import MMSFA_Aligner

ROOT = Path('/Users/weilei/DialVox Studio')
OUT = ROOT / 'outputs'
TMP = Path('d1_out')
TMP.mkdir(exist_ok=True)

SRC = ROOT / 'outputs/e41_seg_08.wav'
TEXT = '新生儿没有牙'
TARGETS = [2, 4]
N_FFT, HOP, CROSS_MS = 2048, 512, 20
KNEE_HZ, BAND = 2000.0, (2000.0, 8000.0)
GAIN_DB = {'comp': (5.06, 8.0), 'tilt': (0.0, 4.0), 'energy': (8.0, 8.0)}  # (flat, tilt);flat=0e 定案
GATE_FULL, GATE_BAND_EXCESS, GATE_DRIFT, GATE_ID = 5.0, 2.0, 1.0, 0.5
KEY_SEED = 20260902


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)


def gain_arm(x, sr, spans, flat, tilt):
    """STFT 域频率依赖增益:2kHz shelf 阶跃 + 时间轴淡化窗自适应"""
    S = librosa.stft(x, n_fft=N_FFT, hop_length=HOP)
    t = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=HOP)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    fc_db = np.where(freqs < KNEE_HZ, flat, tilt)      # 阶跃(预注册读法)
    fc = 10 ** (fc_db / 20)
    env = np.zeros_like(t)
    for lo, hi in spans:
        fade = (CROSS_MS / 1000) if (hi - lo) > 0.080 else 0.0
        for i, tt in enumerate(t):
            if fade == 0.0:
                if lo <= tt <= hi:
                    env[i] = max(env[i], 1.0)
            elif lo + fade <= tt <= hi - fade:
                env[i] = max(env[i], 1.0)
            elif lo - fade < tt < lo + fade:
                env[i] = max(env[i], (tt - (lo - fade)) / (2 * fade))
            elif hi - fade < tt < hi + fade:
                env[i] = max(env[i], ((hi + fade) - tt) / (2 * fade))
    S2 = S * (1 + (fc[:, None] - 1) * env[None, :])
    return librosa.istft(S2, hop_length=HOP, length=len(x))


def band_db(x, sr, lo, hi):
    """2-8kHz 带能量(dB),同 n_fft/hop 切片;arm 与 x 同管道差分,边界效应相消"""
    S = np.abs(librosa.stft(x, n_fft=N_FFT, hop_length=HOP)) ** 2
    t = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=HOP)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    return 10 * np.log10(S[(freqs >= BAND[0]) & (freqs <= BAND[1])][:, (t >= lo) & (t <= hi)].sum() + 1e-12)


def main():
    aligner = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    x, sr = librosa.load(str(SRC), sr=None)
    print(f'底料 {SRC.name}: sr={sr} len={len(x)/sr:.2f}s')

    wsrc = aligner.infer(str(SRC), ' '.join(TEXT), 'zh')
    assert ''.join(w['word'] for w in wsrc) == TEXT, '底料对齐失败'
    base = [(w['start'], w['end']) for w in wsrc]
    spans = [base[i] for i in TARGETS]
    print('字边界基线:', [(f'{s:.3f}', f'{e:.3f}') for s, e in base])

    # ===== 四臂生成(identity=STFT 空转)=====
    arms = {'identity': librosa.istft(librosa.stft(x, n_fft=N_FFT, hop_length=HOP),
                                      hop_length=HOP, length=len(x))}
    for name, (flat, tilt) in GAIN_DB.items():
        arms[name] = gain_arm(x, sr, spans, flat, tilt)
    for name, wav in arms.items():
        assert len(wav) == len(x), f'{name} 样本级长度不等'
        sf.write(str(TMP / f'd2_{name}.wav'), wav, sr)
    print('门1 时长: 四臂样本级长度全等 assert ✓(MMS-FA 位移见下,仅记录)')

    for name in ['identity', 'comp', 'tilt', 'energy']:
        try:
            w = aligner.infer(str(TMP / f'd2_{name}.wav'), ' '.join(TEXT), 'zh')
            assert ''.join(q['word'] for q in w) == TEXT
            shifts = [max(abs(w[i]['start'] - base[i][0]), abs(w[i]['end'] - base[i][1])) * 1000
                      for i in range(len(TEXT))]
            print(f'  {name}: 位移 max {max(shifts):.0f}ms(记录不判死)')
        except AssertionError:
            print(f'  {name}: 对齐失败(记录)')

    print('\n===== 门2 identity 无损(全轨全频/高频漂移<=0.5dB)=====')
    d_full = rms_db(arms['identity']) - rms_db(x)
    d_band = band_db(arms['identity'], sr, 0, len(x) / sr) - band_db(x, sr, 0, len(x) / sr)
    g2 = abs(d_full) <= GATE_ID and abs(d_band) <= GATE_ID
    print(f'identity: 全频 {d_full:+.2f}dB / 高频 {d_band:+.2f}dB {"✓" if g2 else "✗"}'
          f'(挂=管道缺陷记「无法裁决」重修,不触发永闭)')

    print('\n===== 门3 三修饰臂(全频/高频带同区间差分)=====')
    others = [i for i in range(len(TEXT)) if i not in TARGETS]
    result_arms = {}
    for name in ['comp', 'tilt', 'energy']:
        tgt_full, tgt_band, oth_full, oth_band = [], [], [], []
        for lo, hi in spans:
            tgt_full.append(rms_db(arms[name][int(lo*sr):int(hi*sr)]) - rms_db(x[int(lo*sr):int(hi*sr)]))
            tgt_band.append(band_db(arms[name], sr, lo, hi) - band_db(x, sr, lo, hi))
        for i in others:
            lo, hi = base[i]
            oth_full.append(rms_db(arms[name][int(lo*sr):int(hi*sr)]) - rms_db(x[int(lo*sr):int(hi*sr)]))
            oth_band.append(band_db(arms[name], sr, lo, hi) - band_db(x, sr, lo, hi))
        excess = [b - f for b, f in zip(tgt_band, tgt_full)]
        alive = (min(tgt_full) >= GATE_FULL and min(excess) >= GATE_BAND_EXCESS
                 and max(np.abs(oth_full)) <= GATE_DRIFT and max(np.abs(oth_band)) <= GATE_DRIFT)
        result_arms[name] = {
            'tgt_full': [round(v, 2) for v in tgt_full], 'tgt_band': [round(v, 2) for v in tgt_band],
            'band_excess': [round(v, 2) for v in excess],
            'oth_full': [round(v, 2) for v in oth_full], 'oth_full_max': round(float(max(np.abs(oth_full))), 2),
            'oth_band': [round(v, 2) for v in oth_band], 'oth_band_max': round(float(max(np.abs(oth_band))), 2),
            'alive_machine': bool(alive)}
        role = '判活对象' if name == 'comp' else '消融(只归因不判死)'
        print(f'{name}({role}): 目标全频 {["%+.2f" % v for v in tgt_full]}(门>=+5)'
              f' 带差 {["%+.2f" % v for v in excess]}(门>=+2)')
        print(f'  高频带 {["%+.2f" % v for v in tgt_band]} 非目标全频 max|{max(np.abs(oth_full)):.2f}|'
              f'/高频 max|{max(np.abs(oth_band)):.2f}|(门<=1)')

    comp = result_arms['comp']
    print(f"\n机器门小结: identity{'过' if g2 else '败(无法裁决,修管道重跑)'};"
          f"comp 判活={'✓ 进盲听' if comp['alive_machine'] else '✗(差<1dB且方向对=判负照旧可注记)'}")

    json.dump({'identity': {'d_full': round(d_full, 2), 'd_band': round(d_band, 2), 'pass': bool(g2)},
               'arms': result_arms},
              open(OUT / 'd2c_measure.json', 'w'), ensure_ascii=False, indent=1)
    print('落盘: outputs/d2c_measure.json')

    # ===== 盲听拼装(三修饰臂 vs 原始;双随机:对顺序+X/Y 角色;d2_key.json 三臂覆盖)=====
    random.seed(KEY_SEED)
    arms_pool = ['comp', 'tilt', 'energy']
    random.shuffle(arms_pool)
    key = {'armA': '判死(0/20 达标),无盲听对', 'armB': '判死(标签无效应),无盲听对',
           'armC': {'key_seed': KEY_SEED, 'pairs': []}}
    for k, name in enumerate(arms_pool):
        order = random.choice(['XY', 'YX'])
        fx, fy = OUT / f'd2_blind_{k+1:02d}_X.wav', OUT / f'd2_blind_{k+1:02d}_Y.wav'
        shutil.copy(TMP / f'd2_{name}.wav' if order == 'XY' else SRC, fx)
        shutil.copy(SRC if order == 'XY' else TMP / f'd2_{name}.wav', fy)
        key['armC']['pairs'].append({'pair': k + 1, 'arm': name,
                                     'X': name if order == 'XY' else '原始', 'order': order})
    json.dump(key, open(OUT / 'd2_key.json', 'w'), ensure_ascii=False, indent=1)
    print('\n盲听交付: outputs/d2_blind_01-03_X/Y.wav(修饰臂 vs 原始),key=d2_key.json 后交付')
    print('耳裁三问: ①重音听得出 ②自然度不劣 ③快板味不损 + 第四问「演员强调了这个字/只是这个字更响了/差不多」')


if __name__ == '__main__':
    main()
