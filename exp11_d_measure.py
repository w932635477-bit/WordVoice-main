# 实验 #11 重跑 D 测量(2026-08-29):用 #12 校准后的测量规程量 D
# 规程:硬静音=silencedetect;干净音节=切段 MMS-FA(初定位);行末拖长锚点=包络图人工读(#12 已证 MMS-FA 在此域失准)
# 预写验收数字关:①字2人后硬静音 ≥0.3s ②三处行末拖长(12边/19田/24边)有能量尾非瞬断
import json
import subprocess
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

WAV = 'exp11_D.wav'
TEXT = "禀夫人小人本住在苏州的城边家中有屋又有田生活乐无边"

# ---- 尺1:硬静音 ----
out = subprocess.run(['ffmpeg', '-i', WAV, '-af', 'silencedetect=noise=-35dB:d=0.12', '-f', 'null', '-'],
                     capture_output=True, text=True).stderr
sil = [l for l in out.splitlines() if 'silence_start' in l or 'silence_end' in l]
print('=== silencedetect(-35dB/120ms) ===')
print('\n'.join(sil) if sil else '(无 ≥120ms 硬静音)')

# ---- 尺2:切段 MMS-FA(干净音节初定位) ----
aligner = MMSFA_Aligner(model_path='checkpoints/mms_fa')
res = aligner.infer(WAV, ' '.join(list(TEXT)), 'zh')
res = aligner.optimize(WAV, res)
print('\n=== 切段 MMS-FA 逐字(仅干净音节可信;行末拖长字读数按 #12 作废) ===')
for i, r in enumerate(res):
    print(f"{i:2d} {r['word']}  {r['start']:.2f}-{r['end']:.2f}  dur={r['end'] - r['start']:.2f}")

# ---- 尺3:包络图(锚点域人工读) ----
wav, sr = torchaudio.load(WAV)
wav = wav[0]
frame = int(sr * 0.01)
n = wav.shape[0] // frame
rms = torch.stack([wav[i * frame:(i + 1) * frame].pow(2).mean().sqrt() for i in range(n)])
db = 20 * torch.log10(rms.clamp(min=1e-6))
fig, ax = plt.subplots(figsize=(22, 6), dpi=110)
ax.plot([i * 0.01 for i in range(n)], db.numpy(), lw=0.7, color='#222')
for r in res:
    ax.axvline(r['start'], color='tab:red', ls=':', lw=0.8)
    ax.axvline(r['end'], color='tab:red', ls=':', lw=0.8)
    ax.text((r['start'] + r['end']) / 2, -33, r['word'], ha='center', fontsize=9, color='tab:red')
dur = len(wav) / sr
ax.set_xlim(0, dur)
ax.set_ylim(-62, 2)
ax.set_xticks([i * 0.1 for i in range(int(dur * 10) + 1)])
ax.set_xticklabels([f'{i / 10:.1f}' if i % 5 == 0 else '' for i in range(int(dur * 10) + 1)], fontsize=7)
ax.grid(axis='x', alpha=0.3, lw=0.4)
ax.set_title('exp11_D envelope + segment MMS-FA (anchor chars: judge by envelope, not FA)', fontsize=9)
fig.tight_layout()
fig.savefig('/Users/weilei/DialVox Studio/outputs/exp11_D_包络图.png')
print(f'\n包络图存 outputs/exp11_D_包络图.png,D 总长 {dur:.2f}s')
