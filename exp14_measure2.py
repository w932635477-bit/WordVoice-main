# 实验 #14 测量v2(2026-08-29):朴素尾段检测失效(字间谷<80s 全连/尾部气息blip),改按#12规程:
#   MMS-FA 切段只做初定位(找 城/边 边界),末字有声时长=包络判(FA边界后首个有声帧→最后一个有声帧)
import subprocess
import sys
sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')

import torch
import torchaudio

from get_timestamp_mmsfa import MMSFA_Aligner

TEXT = "禀夫人小人本住在苏州的城边"
THRESH_DB = -35.0

aligner = MMSFA_Aligner(model_path='checkpoints/mms_fa')


def env_db(path):
    wav, sr = torchaudio.load(path)
    wav = wav[0]
    frame = int(sr * 0.01)
    n = wav.shape[0] // frame
    rms = torch.stack([wav[i * frame:(i + 1) * frame].pow(2).mean().sqrt() for i in range(n)])
    return 20 * torch.log10(rms.clamp(min=1e-6)), len(wav) / sr


LEVELS = [None, 200, 400, 600, 900, 1400]
rows = []
for lv in LEVELS:
    f = f'exp14_边_{lv}.wav' if lv else 'exp14_边_基线.wav'
    res = aligner.infer(f, ' '.join(list(TEXT)), 'zh')
    res = aligner.optimize(f, res)
    bian = res[-1]           # 边(末字)
    cheng = res[-2]          # 城(邻字,初定位参照)
    db, total = env_db(f)
    v = (db > THRESH_DB).tolist()
    start_f = max(0, int(cheng['end'] * 100))        # 从 FA 的城末往后找
    onset = next((i for i in range(start_f, len(v)) if v[i]), None)
    last = max(i for i in range(len(v)) if v[i])
    # 尾部气息过滤:末段若中断 >0.3s,只算中断前(拖长字内不该有长断)
    seg = [i for i in range(onset, last + 1) if v[i]]
    prev, cut = seg[0], seg[-1]
    for i in seg[1:]:
        if i - prev > 30:  # 0.3s 静默 ⇒ 字已结束
            cut = prev
            break
        prev = i
    rendered = (cut + 1 - onset) * 0.01
    rows.append((lv, bian['end'] - bian['start'], onset * 0.01, rendered, total))
    print(f"注入{'基线' if lv is None else lv}: FA定位边起点≈{onset * 0.01:.2f}s(城末FA={cheng['end']:.2f}/边FA起={bian['start']:.2f}) "
          f"→ 包络有声 {onset * 0.01:.2f}-{(cut + 1) * 0.01:.2f} = {rendered:.2f}s | FA边dur={bian['end'] - bian['start']:.2f} 总长{total:.2f}")

base = rows[0][3]
print(f"\n基线渲染 {base * 1000:.0f}ms,兑现率=(渲染-基线)/(注入-基线):")
for lv, fa_dur, onset, rendered, total in rows:
    if lv is None:
        continue
    inj_s = lv / 1000
    r = (rendered - base) / (inj_s - base) if inj_s != base else float('inf')
    print(f"  {lv}ms → 渲染 {rendered * 1000:.0f}ms  兑现率 {r * 100:+.0f}%  (自报 token {fa_dur * 1000:.0f}ms 仅供参考)")
