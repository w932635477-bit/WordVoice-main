# D1' 字级重音/音高后处理(预注册 docs/research/d1-dsp-feasibility.md §六,跑前写死)
#   底料 = outputs/e41_seg_08.wav(MOSS e41 方言行8 既有,不重生成),目标字=字2「儿」/字4「有」
#   五臂:identity(pyworld 零修改重合成)/eng3/eng6(STFT 字区间增益)/pit1/pit3(log-F0 加 cents)
#   机器硬门:1)五臂全字 MMS-FA 边界位移<=20ms 2)identity 全轨 RMS 漂移<=0.5dB
#            3)eng6 目标字 RMS>=+5dB 且非目标<=1dB 4)pit1/pit3 目标字 medianF0>=+80/+250cents 且非目标<=|30|cents
#   盲听:eng3/eng6/pit1/pit3 vs identity 四对,X/Y 随机,key 后交付
# 运行:cd models/WordVoice-main && .venv/bin/python d1_dsp.py 2>&1 | tee d1_run.log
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
import pyworld
import soundfile as sf

from get_timestamp_mmsfa import MMSFA_Aligner

ROOT = Path('/Users/weilei/DialVox Studio')
OUT = ROOT / 'outputs'
TMP = Path('d1_out')
TMP.mkdir(exist_ok=True)

SRC = ROOT / 'outputs/e41_seg_08.wav'
TEXT = '新生儿没有牙'
TARGETS = [2, 4]                       # 与 G1 同口径
CROSS_MS = 20                          # 增益 envelope 边界交叉淡化
FRAME_MS = 5                           # pyworld 帧移
ARMS = ['identity', 'eng3', 'eng6', 'pit1', 'pit3']
ENG_DB = {'eng3': 3.0, 'eng6': 6.0}
PIT_CENTS = {'pit1': 100.0, 'pit3': 300.0}


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)


def med_f0(path_or_x, sr, lo, hi):
    x = path_or_x if isinstance(path_or_x, np.ndarray) else librosa.load(str(path_or_x), sr=sr)[0]
    f0, _ = pyworld.harvest(x.astype(np.float64), sr, frame_period=FRAME_MS)
    seg = f0[int(lo * 1000 / FRAME_MS):int(hi * 1000 / FRAME_MS)]
    v = seg[seg > 0]
    return np.median(v) if len(v) else 0.0


def gain_arm(x, sr, spans, db):
    """STFT 域字区间增益,边界 CROSS_MS 线性淡化"""
    n_fft = 2048
    hop = 512
    S = librosa.stft(x, n_fft=n_fft, hop_length=hop)
    t = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop)
    env = np.zeros_like(t)
    fade = CROSS_MS / 1000
    for lo, hi in spans:
        for i, tt in enumerate(t):
            if lo + fade <= tt <= hi - fade:
                env[i] = 1.0
            elif lo - fade < tt < lo + fade:
                env[i] = max(env[i], (tt - (lo - fade)) / (2 * fade))
            elif hi - fade < tt < hi + fade:
                env[i] = max(env[i], ((hi + fade) - tt) / (2 * fade))
    g = 10 ** (db / 20)
    S2 = S * (1 + (g - 1) * env)       # env=1 -> g, env=0 -> 1
    return librosa.istft(S2, hop_length=hop, length=len(x))


def pit_arm(x, sr, spans, cents):
    """pyworld: 目标字帧区间 log-F0 加 cents,重合成(帧数不变=时长不变)"""
    x = x.astype(np.float64)
    f0, t = pyworld.harvest(x, sr, frame_period=FRAME_MS)
    sp = pyworld.cheaptrick(x, f0, t, sr)
    ap = pyworld.d4c(x, f0, t, sr)
    ratio = 2 ** (cents / 1200)
    f0m = f0.copy()
    for lo, hi in spans:
        m = (t >= lo) & (t <= hi) & (f0 > 0)
        f0m[m] = f0[m] * ratio
    y = pyworld.synthesize(f0m, sp, ap, sr, frame_period=FRAME_MS)
    return y[:len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))


def main():
    aligner = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    x, sr = librosa.load(str(SRC), sr=None)
    print(f'底料 {SRC.name}: sr={sr} len={len(x)/sr:.2f}s')

    # 底料字边界(基线)
    wsrc = aligner.infer(str(SRC), ' '.join(TEXT), 'zh')
    assert ''.join(w['word'] for w in wsrc) == TEXT, '底料对齐失败'
    base = [(w['start'], w['end']) for w in wsrc]
    spans = [base[i] for i in TARGETS]
    print('字边界基线:', [(f'{s:.3f}', f'{e:.3f}') for s, e in base])
    print(f'目标字 {[TEXT[i] for i in TARGETS]} 区间:', [(f'{s:.3f}', f'{e:.3f}') for s, e in spans])

    # ===== 五臂生成 =====
    arms = {}
    x64 = x.astype(np.float64)
    f0, t = pyworld.harvest(x64, sr, frame_period=FRAME_MS)
    sp = pyworld.cheaptrick(x64, f0, t, sr)
    ap = pyworld.d4c(x64, f0, t, sr)
    y = pyworld.synthesize(f0, sp, ap, sr, frame_period=FRAME_MS)
    arms['identity'] = y[:len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))
    for name, db in ENG_DB.items():
        arms[name] = gain_arm(x, sr, spans, db)
    for name, cents in PIT_CENTS.items():
        arms[name] = pit_arm(x, sr, spans, cents)
    for name, wav in arms.items():
        sf.write(str(TMP / f'd1_{name}.wav'), wav, sr)

    # ===== 机器门 =====
    print('\n===== 门1 时长不变性(全字边界位移<=20ms)=====')
    g1 = True
    for name in ARMS:
        try:
            w = aligner.infer(str(TMP / f'd1_{name}.wav'), ' '.join(TEXT), 'zh')
            assert ''.join(q['word'] for q in w) == TEXT
        except AssertionError:
            print(f'{name}: 对齐失败 ✗'); g1 = False; continue
        shifts = [max(abs(w[i]['start'] - base[i][0]), abs(w[i]['end'] - base[i][1])) * 1000
                  for i in range(len(TEXT))]
        ok = max(shifts) <= 20
        g1 &= ok
        print(f'{name}: 位移 {[f"{s:.0f}ms" for s in shifts]} {"✓" if ok else "✗"}')

    print('\n===== 门2 identity 无损(全轨 RMS 漂移<=0.5dB)=====')
    d_id = rms_db(arms['identity']) - rms_db(x)
    g2 = abs(d_id) <= 0.5
    print(f'identity RMS 漂移 {d_id:+.2f}dB {"✓" if g2 else "✗"}')

    print('\n===== 门3 eng 臂(目标字 RMS 增益,非目标<=1dB)=====')
    g3 = {'eng3': None, 'eng6': None}
    for name in ['eng3', 'eng6']:
        tgt = [rms_db(arms[name][int(lo*sr):int(hi*sr)]) - rms_db(x[int(lo*sr):int(hi*sr)])
               for lo, hi in spans]
        others = [i for i in range(len(TEXT)) if i not in TARGETS]
        oth = [rms_db(arms[name][int(base[i][0]*sr):int(base[i][1]*sr)])
               - rms_db(x[int(base[i][0]*sr):int(base[i][1]*sr)]) for i in others]
        ok = (min(tgt) >= 5 - 1.0) if name == 'eng6' else None  # eng3 不判死,只记录
        if name == 'eng6':
            ok = min(tgt) >= 5 and max(np.abs(oth)) <= 1.0
            g3[name] = ok
        print(f'{name}: 目标字 {["%+.1fdB" % v for v in tgt]} 非目标 {["%+.1fdB" % v for v in oth]}'
              f'{"  ✓" if ok else ("  ✗" if ok is False else "")}')

    print('\n===== 门4 pit 臂(目标字 medianF0 cents,非目标<=|30|)=====')
    g4 = {'pit1': None, 'pit3': None}
    for name, need in [('pit1', 80), ('pit3', 250)]:
        tgt = [1200 * np.log2(med_f0(arms[name], sr, lo, hi) / med_f0(x, sr, lo, hi))
               if med_f0(x, sr, lo, hi) > 0 else 0 for lo, hi in spans]
        others = [i for i in range(len(TEXT)) if i not in TARGETS]
        oth = [1200 * np.log2(med_f0(arms[name], sr, *base[i]) / med_f0(x, sr, *base[i]))
               if med_f0(x, sr, *base[i]) > 0 and med_f0(arms[name], sr, *base[i]) > 0 else 0
               for i in others]
        ok = min(tgt) >= need and max(np.abs(oth)) <= 30
        g4[name] = ok
        print(f'{name}: 目标字 {["%+.0fc" % v for v in tgt]} 非目标 {["%+.0fc" % v for v in oth]}'
              f'  {"✓" if ok else "✗"}')

    print(f'\n机器门小结: 时长{"过" if g1 else "败"} identity{"过" if g2 else "败"} '
          f'eng6{"过" if g3["eng6"] else "败"} pit1{"过" if g4["pit1"] else "败"} pit3{"过" if g4["pit3"] else "败"}')
    print('机器门全过 -> 交耳裁;任一主判定臂机器门败 -> 该臂直接判负,如实记录不补救')

    # ===== 盲听拼装(四修饰臂 vs identity)=====
    random.seed(20260905)
    key = {}
    for k, name in enumerate(['eng3', 'eng6', 'pit1', 'pit3']):
        order = random.choice(['XY', 'YX'])
        fx, fy = OUT / f'd1_blind_{k+1:02d}_X.wav', OUT / f'd1_blind_{k+1:02d}_Y.wav'
        shutil.copy(TMP / f'd1_{name}.wav' if order == 'XY' else TMP / 'd1_identity.wav', fx)
        shutil.copy(TMP / 'd1_identity.wav' if order == 'XY' else TMP / f'd1_{name}.wav', fy)
        key[f'pair_{k+1:02d}'] = {'arm': name, 'X': name if order == 'XY' else 'identity', 'order': order}
    json.dump(key, open(OUT / 'd1_key.json', 'w'), ensure_ascii=False, indent=1)
    print('\n盲听交付: outputs/d1_blind_01-04_X/Y.wav(修饰 vs identity),key=d1_key.json 先不交付')


if __name__ == '__main__':
    main()
