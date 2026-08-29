# 实验 #14 测量(2026-08-29):六档末字渲染时长(包络零假设直测)+ 兑现率表 + 尾段对齐图
# 末字在句尾 ⇒ 末段连续有声(≥-35dB,谷内允许 <80ms 短陷)= 末字渲染时长,不经对齐器
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torchaudio

THRESH_DB = -35.0
MIN_GAP_S = 0.08  # 谷短于 80ms 视为字内波动,不算字间断

LEVELS = [None, 200, 400, 600, 900, 1400]


def measure(path):
    """返回 (末字有声段起点, 末帧有声终点, 总长) 秒"""
    wav, sr = torchaudio.load(path)
    wav = wav[0]
    frame = int(sr * 0.01)
    n = wav.shape[0] // frame
    rms = torch.stack([wav[i * frame:(i + 1) * frame].pow(2).mean().sqrt() for i in range(n)])
    db = 20 * torch.log10(rms.clamp(min=1e-6))
    voiced = (db > THRESH_DB).tolist()
    # 找最后一个「长谷」的结束 = 末字起点
    last_voiced = max(i for i, v in enumerate(voiced) if v)
    seg_end = (last_voiced + 1) * 0.01
    i = last_voiced
    seg_start = 0.0
    while i >= 0:
        if voiced[i]:
            i -= 1
            continue
        run = 1
        j = i - 1
        while j >= 0 and not voiced[j]:
            run += 1
            j -= 1
        if run * 0.01 >= MIN_GAP_S:  # 长谷 ⇒ 末字从这里开始
            seg_start = (i + 1) * 0.01
            break
        i = j
    db_list = db.tolist()
    return seg_start, seg_end, len(wav) / sr, db_list


rows, tails = [], {}
for lv in LEVELS:
    f = f'exp14_边_{lv}.wav' if lv else 'exp14_边_基线.wav'
    s, e, total, db = measure(f)
    tails[str(lv)] = (s, e, db)
    rows.append((lv, s, e - s, total))

base = rows[0][2]  # 基线渲染时长
print('注入ms   末字渲染ms   总长s   兑现率(vs基线)')
for lv, s, dur, total in rows:
    if lv is None:
        print(f'基线      {dur * 1000:6.0f}      {total:.2f}    —')
    else:
        r = (dur - base) / (lv / 1000 - base) if lv / 1000 != base else float('inf')
        print(f'{lv:5d}    {dur * 1000:6.0f}      {total:.2f}   {r * 100:+.0f}%')

# 尾段对齐图:六档末字包络按各自起点对齐叠画
fig, ax = plt.subplots(figsize=(12, 5), dpi=110)
colors = plt.cm.viridis([i / 5 for i in range(6)])
for k, lv in enumerate(LEVELS):
    s, e, db = tails[str(lv)]
    seg = db[int(s * 100):int(e * 100) + 1]
    ax.plot([i * 0.01 for i in range(len(seg))], seg, lw=0.9, color=colors[k],
            label=f'注入{"基线" if lv is None else lv}')
ax.set_xlabel('末字起点对齐后 (s)', fontsize=9)
ax.set_ylabel('RMS (dB)', fontsize=9)
ax.legend(fontsize=8)
ax.set_title('exp14: final-char envelopes aligned at onset (rendered length vs injected dur)', fontsize=9)
fig.tight_layout()
fig.savefig('/Users/weilei/DialVox Studio/outputs/exp14_兑现率曲线图.png')
print('\n图存 outputs/exp14_兑现率曲线图.png')
