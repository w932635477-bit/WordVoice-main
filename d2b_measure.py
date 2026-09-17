# D2 臂B 测量:标签版 vs 无标签版 机器门(预注册:目标字相对增益>=+3dB或>=+50c,非目标漂移<=1dB/<=30c)
#   口径:各版各自 MMS-FA 对齐各自区间(V5);rel=相对各自六字中位(与臂A同函数)
#   gain = rel_label(i) - rel_nolabel(i);min 口径(两目标字同维度都达标,臂A 同族结构)
#   双口径记录:相对口径差(判据) + 同字跨版绝对差(交叉注记)
# 运行:cd models/WordVoice-main && .venv/bin/python d2b_measure.py 2>&1 | tee d2b_measure.log
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import librosa
import pyworld

import sys
sys.path.append('xxh_tools')
from get_timestamp_mmsfa import MMSFA_Aligner

ROOT = Path('/Users/weilei/DialVox Studio')
OUT = ROOT / 'outputs'
TEXT = '新生儿没有牙'
TARGETS = [2, 4]
OTHERS = [0, 1, 3, 5]
FRAME_MS = 5


def med_f0(x, sr, lo, hi):
    f0, _ = pyworld.harvest(x.astype(np.float64), sr, frame_period=FRAME_MS)
    seg = f0[int(lo * 1000 / FRAME_MS):int(hi * 1000 / FRAME_MS)]
    v = seg[seg > 0]
    return float(np.median(v)) if len(v) else 0.0


def audible_dur(p, floor_db=-35.0):
    total = float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                                  '-of', 'csv=p=0', str(p)], capture_output=True,
                                 text=True).stdout.strip())
    r = subprocess.run(['ffmpeg', '-i', str(p), '-af',
                        f'silencedetect=noise={floor_db}dB:d=0.05', '-f', 'null', '-'],
                       capture_output=True, text=True).stderr
    ends = [float(v) for v in re.findall(r'silence_end: ([\d.]+)', r)]
    starts = [float(v) for v in re.findall(r'silence_start: ([\d.]+)', r)]
    onset = ends[0] if ends and ends[0] < 0.5 else 0.0
    tail = starts[-1] if starts and starts[-1] > total - 0.5 else total
    return max(tail - onset, 0.1)


def squim_stoi(path):
    import torch
    from torchaudio.pipelines import SQUIM_OBJECTIVE
    m = SQUIM_OBJECTIVE.get_model()
    wav, _ = librosa.load(str(path), sr=16000, mono=True)
    stoi, _, _ = m(torch.from_numpy(wav).unsqueeze(0))
    return float(stoi.item())


def measure(p, aligner):
    """单版测量:六字对齐 assert + 相对口径 + 原始 rms/f0(跨版绝对差用)"""
    w = aligner.infer(str(p), ' '.join(TEXT), 'zh')
    assert ''.join(q['word'] for q in w) == TEXT, '对齐字数不符'
    base = [(q['start'], q['end']) for q in w]
    dur = round(audible_dur(p), 2)
    x, sr = librosa.load(str(p), sr=None)
    rms_db = [20 * np.log10(np.sqrt(np.mean(x[int(lo*sr):int(hi*sr)] ** 2)) + 1e-12)
              for lo, hi in base]
    med_rms = float(np.median(rms_db))
    f0s = [med_f0(x, sr, lo, hi) for lo, hi in base]
    f0_med = float(np.median([v for v in f0s if v > 0])) if any(v > 0 for v in f0s) else 0.0
    return {
        'file': p.name, 'dur': dur, 'base': base, 'rms_db': [round(v, 2) for v in rms_db],
        'med_rms': round(med_rms, 2), 'f0s': [round(v, 1) for v in f0s], 'f0_med': round(f0_med, 1),
        'rel_rms': {str(i): round(rms_db[i] - med_rms, 2) for i in range(6)},
        'rel_f0': {str(i): round(1200 * np.log2(f0s[i] / f0_med), 1)
                   if f0s[i] > 0 and f0_med > 0 else None for i in range(6)},
    }


def main():
    aligner = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    lab = measure(OUT / 'd2b_label.wav', aligner)
    nol = measure(OUT / 'd2b_nolabel.wav', aligner)
    for tag, r in [('label', lab), ('nolabel', nol)]:
        print(f"{tag}: dur={r['dur']}s relRMS={ {i: r['rel_rms'][i] for i in map(str, TARGETS)} } "
              f"relF0={ {i: r['rel_f0'][i] for i in map(str, TARGETS)} }")

    # 判据口径:目标字相对增益(min 口径)
    gain_rms = {str(i): round(lab['rel_rms'][str(i)] - nol['rel_rms'][str(i)], 2) for i in TARGETS}
    gain_f0 = {}
    for i in TARGETS:
        a, b = lab['rel_f0'][str(i)], nol['rel_f0'][str(i)]
        gain_f0[str(i)] = round(a - b, 1) if (a is not None and b is not None) else None
    f0v = [v for v in gain_f0.values() if v is not None]
    min_gr = min(gain_rms.values())
    min_gf = min(f0v) if len(f0v) == len(TARGETS) else None

    # 非目标漂移:跨版同字同区间绝对差(V5)——各版各自区间,此处用各自 rms_db/f0s 原值
    drift_rms = {str(i): round(lab['rms_db'][i] - nol['rms_db'][i], 2) for i in OTHERS}
    drift_f0 = {str(i): round(1200 * np.log2(lab['f0s'][i] / nol['f0s'][i]), 1)
                if lab['f0s'][i] > 0 and nol['f0s'][i] > 0 else None for i in OTHERS}
    max_dr = max(abs(v) for v in drift_rms.values())
    df0v = [abs(v) for v in drift_f0.values() if v is not None]
    max_df = max(df0v) if len(df0v) == len(OTHERS) else None

    tgt_drift = {str(i): round(lab['rms_db'][i] - nol['rms_db'][i], 2) for i in TARGETS}  # 交叉注记
    ok_gain = min_gr >= 3.0 or (min_gf is not None and min_gf >= 50)
    ok_drift = max_dr <= 1.0 and (max_df is not None and max_df <= 30)
    alive = bool(ok_gain and ok_drift)

    print(f"\n目标字相对增益(判据,min口径): gainRMS={gain_rms} (min={min_gr:+.2f}dB) "
          f"gainF0={gain_f0} (min={min_gf if min_gf is None else format(min_gf, '+.1f')}c)")
    print(f"非目标漂移: RMS={drift_rms} (max|{max_dr:.2f}|dB 门<=1) "
          f"F0={drift_f0} (max 门<=30c)")
    print(f"交叉注记(目标字跨版绝对差): {tgt_drift}")
    print(f"\n机器门: 增益门={'✓' if ok_gain else '✗'} 漂移门={'✓' if ok_drift else '✗'} "
          f"=> 臂B 判活={'✓ 进盲听' if alive else '✗'}")

    for tag, r in [('label', lab), ('nolabel', nol)]:
        r['squim_stoi'] = round(squim_stoi(OUT / r['file']), 4)
    print(f"SQUIM STOI(参考): label={lab['squim_stoi']} nolabel={nol['squim_stoi']}")

    result = {'label': lab, 'nolabel': nol, 'gain_rms': gain_rms, 'gain_f0': gain_f0,
              'min_gain_rms': min_gr, 'min_gain_f0': min_gf,
              'drift_rms': drift_rms, 'drift_f0': drift_f0, 'tgt_abs_drift': tgt_drift,
              'alive_machine': alive}
    json.dump(result, open(OUT / 'd2b_measure.json', 'w'), ensure_ascii=False, indent=1)
    print('\n落盘: outputs/d2b_measure.json')


if __name__ == '__main__':
    main()
