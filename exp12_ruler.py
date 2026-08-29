# 实验 #12 尺子校准(2026-08-29):给原版段(答案已知)出两把尺的读数 + 能量包络图供人工切真值
# 输出:
#   outputs/exp12_切段对齐.json  — MMS-FA 切段对齐原版段的逐字 onset/end/dur/gap
#   outputs/exp12_包络图.png     — 10ms 帧 RMS(dB)包络,叠加 全量对齐(蓝虚线)/切段对齐(红点线)边界
# 原版段 = 星爷.wav 12.44-20.96s(8.52s,25 字),全量对齐真值见 templates/星爷_tpl_std.json chars 45-69

import json
import sys
sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torchaudio

from get_timestamp_mmsfa import MMSFA_Aligner

WAV = '/Users/weilei/DialVox Studio/outputs/星爷_原版_第5-7行.wav'
TEXT = "禀夫人小人本住在苏州的城边家中有屋又有田生活乐无边"
WORDS = ' '.join(list(TEXT))
OFFSET = 12.44  # 段在全量音频中的起点,tpl json 全量坐标 → 段内坐标

# ---- 尺子1:MMS-FA 切段对齐 ----
aligner = MMSFA_Aligner(model_path='checkpoints/mms_fa')
res = aligner.infer(WAV, WORDS, 'zh')
res = aligner.optimize(WAV, res)
seg = [{'char': r['word'], 'start': round(r['start'], 3), 'end': round(r['end'], 3),
        'dur': round(r['end'] - r['start'], 3)} for r in res]
json.dump(seg, open('/Users/weilei/DialVox Studio/outputs/exp12_切段对齐.json', 'w'),
          ensure_ascii=False, indent=1)

# ---- 尺子2:MMS-FA 全量对齐(tpl json,平移到段内坐标) ----
tpl = json.load(open('/Users/weilei/DialVox Studio/templates/星爷_tpl_std.json'))['std']
full_starts = [round(tpl['onsets'][45 + i] - OFFSET, 3) for i in range(25)]
full_ends = [round(tpl['ends'][45 + i] - OFFSET, 3) for i in range(25)]

# ---- 能量包络(10ms 帧) ----
wav, sr = torchaudio.load(WAV)
wav = wav[0]
frame = int(sr * 0.01)
n = wav.shape[0] // frame
rms = torch.stack([wav[i * frame:(i + 1) * frame].pow(2).mean().sqrt() for i in range(n)])
db = 20 * torch.log10(rms.clamp(min=1e-6))
t = [i * 0.01 for i in range(n)]

# ---- 画图 ----
fig, ax = plt.subplots(figsize=(22, 6), dpi=110)
ax.plot(t, db.numpy(), lw=0.7, color='#222')
for i in range(25):
    ax.axvline(full_starts[i], color='tab:blue', ls='--', lw=0.8, alpha=0.8)
    ax.axvline(full_ends[i], color='tab:blue', ls='--', lw=0.8, alpha=0.8)
    ax.axvline(seg[i]['start'], color='tab:red', ls=':', lw=0.9, alpha=0.9)
    ax.axvline(seg[i]['end'], color='tab:red', ls=':', lw=0.9, alpha=0.9)
    ax.text((full_starts[i] + full_ends[i]) / 2, -33, TEXT[i],
            ha='center', fontsize=9, color='tab:blue')
ax.set_xlim(0, 8.52)
ax.set_ylim(-62, 2)
ax.set_xticks([i * 0.1 for i in range(86)])
ax.set_xticklabels([f'{i / 10:.1f}' if i % 5 == 0 else '' for i in range(86)], fontsize=7)
ax.set_yticks(range(-60, 1, 10))
ax.set_xlabel('time (s)', fontsize=9)
ax.set_ylabel('RMS (dB)', fontsize=9)
ax.grid(axis='x', which='major', alpha=0.5, lw=0.4)
ax.grid(axis='x', which='minor', alpha=0.15, lw=0.3)
ax.set_title('exp12 ruler calibration: blue-dash=full-audio MMS-FA, red-dot=segment MMS-FA, black=RMS envelope', fontsize=9)
fig.tight_layout()
fig.savefig('/Users/weilei/DialVox Studio/outputs/exp12_包络图.png')
print('切段对齐 + 包络图 输出完毕')
print(json.dumps(seg, ensure_ascii=False))
