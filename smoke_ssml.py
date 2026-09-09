# -*- coding: utf-8 -*-
"""SSML 冒烟验证(2026-09-09):DashScope cosyvoice-v3-flash instruct 模式是否吃 SSML 标签。

三组对照:
  A baseline 纯文本
  B <speak rate="0.6">  → 时长应显著变长(倍率口径;若无效再试 ISI 整数口径)
  C <break time="500ms"/> → 中段应出现 >=400ms 静音
判据:rate 生效=时长差>25%;break 生效=中段最长静音>=0.4s;都不动=不吃 SSML。
"""
import json
import os

import numpy as np

from dotenv import load_dotenv

load_dotenv()

import librosa  # noqa: E402

from dialect_pipeline import synth_api  # noqa: E402

TEXT = '各位朋友你们好,今天咱们说一段山东快板,说说山东的好风光。'
api = json.load(open('dialect_ref/registry.json'))['d_shandong_f']['api']

CASES = [
    ('A_baseline', TEXT),
    ('B_rate0.6', f'<speak rate="0.6">{TEXT}</speak>'),
    ('C_break500ms', '<speak>各位朋友你们好,今天咱们说一段山东快板,<break time="500ms"/>说说山东的好风光。</speak>'),
]


def longest_silence(y: np.ndarray, sr: int) -> float:
    rms = librosa.feature.rms(y=y, frame_length=int(0.05 * sr), hop_length=int(0.025 * sr))[0]
    silent = 20 * np.log10(rms + 1e-9) < -42
    best = cur = 0
    for s in silent:
        cur = cur + 1 if s else 0
        best = max(best, cur)
    return best * 0.025


base_dur = None
for name, txt in CASES:
    y = synth_api(txt, api)
    dur = len(y) / 24000
    sil = longest_silence(y, 24000)
    ratio = f'{dur / base_dur:.2f}x' if base_dur else '     —'
    print(f'{name:14s} {dur:6.2f}s {ratio}  最长静音 {sil:5.2f}s', flush=True)
    if name == 'A_baseline':
        base_dur = dur
    librosa.output.write_wav if False else None  # noqa: B018  (不落盘,只测)

print('判据:B 时长>1.25x = rate 生效;C 静音>=0.40s = break 生效')
