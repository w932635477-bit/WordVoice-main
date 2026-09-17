# D2 臂A 测量:筛选门→SQUIM排序→目标字目标函数→判活(预注册:判据跑前写死)
#   口径(d2计划统一口径):rel=20log10(rms(tgt)/median(rms六字));F0=cents 相对六字中位
#   判活:min(rel_rms)>=+3dB 或 min(rel_f0)>=+50c(两目标字同维度都达标)
# 运行:cd models/WordVoice-main && .venv/bin/python d2a_measure.py 2>&1 | tee d2a_measure.log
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


def main():
    aligner = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    table = json.load(open(OUT / 'd2a_gen_table.json'))
    rows = []
    for t in table:
        p = OUT / t['file']
        row = dict(tag=t['tag'], seed=t['seed'], temp=t['temp'], file=t['file'])
        try:
            w = aligner.infer(str(p), ' '.join(TEXT), 'zh')
            assert ''.join(q['word'] for q in w) == TEXT, '对齐字数不符'
            base = [(q['start'], q['end']) for q in w]
            row['align'] = True
        except Exception as e:
            row.update(align=False, err=str(e)[:40], pass_gate=False, alive=False)
            rows.append(row)
            print(f"{t['tag']}: 对齐失败({e}) ✗")
            continue
        row['dur'] = round(audible_dur(p), 2)
        row['pass_gate'] = 1.0 <= row['dur'] <= 4.0
        x, sr = librosa.load(str(p), sr=None)
        rmss = [20 * np.log10(np.sqrt(np.mean(x[int(lo*sr):int(hi*sr)] ** 2)) + 1e-12)
                for lo, hi in base]
        med_rms = float(np.median(rmss))
        f0s = [med_f0(x, sr, lo, hi) for lo, hi in base]
        f0_med = float(np.median([v for v in f0s if v > 0])) if any(v > 0 for v in f0s) else 0.0
        row['rel_rms'] = {str(i): round(rmss[i] - med_rms, 2) for i in TARGETS}
        row['rel_f0'] = {str(i): round(1200 * np.log2(f0s[i] / f0_med), 1)
                         if f0s[i] > 0 and f0_med > 0 else None for i in TARGETS}
        min_rms = min(row['rel_rms'].values())
        f0v = [v for v in row['rel_f0'].values() if v is not None]
        min_f0 = min(f0v) if len(f0v) == len(TARGETS) else None
        row['alive_machine'] = bool(row['pass_gate'] and (
            min_rms >= 3.0 or (min_f0 is not None and min_f0 >= 50)))
        rows.append(row)
        print(f"{t['tag']}: dur={row['dur']}s gate={'✓' if row['pass_gate'] else '✗'} "
              f"relRMS={row['rel_rms']} relF0={row['rel_f0']} "
              f"alive={'✓' if row['alive_machine'] else '✗'}")

    gated = [r for r in rows if r.get('pass_gate')]
    print(f"\n筛选门: {len(gated)}/{len(rows)} 过(对齐+时长1.0-4.0s)")
    if gated:
        for r in gated:
            r['squim_stoi'] = round(squim_stoi(OUT / r['file']), 4)
        sq = sorted(gated, key=lambda r: -r['squim_stoi'])
        print('SQUIM STOI 排序(自然度降序,top10):')
        for r in sq[:10]:
            print(f"  {r['tag']} STOI={r['squim_stoi']:.4f}")
    alive = [r for r in rows if r.get('alive_machine')]
    print(f"\n判活筛查: {len(alive)} 版机器达标(min维度门:两目标字同维度 min≥+3dB 或 min≥+50c)")

    # 开奖最小数据集(agent4 V4):20 版分布(中位+IQR)+ 单字极值注记
    def stats(vals):
        v = np.array([x for x in vals if x is not None])
        return {'median': round(float(np.median(v)), 2),
                'iqr': [round(float(np.percentile(v, 25)), 2), round(float(np.percentile(v, 75)), 2)],
                'max': round(float(v.max()), 2)}
    dist = {f'char{i}': {'rel_rms': stats([r['rel_rms'][str(i)] for r in rows if r.get('rel_rms')]),
                         'rel_f0': stats([r['rel_f0'][str(i)] for r in rows if r.get('rel_f0')])}
            for i in TARGETS}
    print(f"\n20 版分布: {json.dumps(dist, ensure_ascii=False)}")
    rank = sorted(rows, key=lambda r: -(min(r['rel_rms'].values()) if r.get('rel_rms') else -99))
    print('达标排名(min relRMS 降序 top5,均 < +3dB 门):')
    for r in rank[:5]:
        print(f"  {r['tag']} minRMS={min(r['rel_rms'].values()):+.2f} "
              f"(字2 {r['rel_rms']['2']:+.2f} / 字4 {r['rel_rms']['4']:+.2f})")

    result = {'rows': rows, 'dist': dist, 'alive_count': len(alive)}
    json.dump(result, open(OUT / 'd2a_measure.json', 'w'), ensure_ascii=False, indent=1)
    print('\n落盘: outputs/d2a_measure.json')


if __name__ == '__main__':
    main()
