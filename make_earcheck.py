# -*- coding: utf-8 -*-
"""阶段2 人耳抽验工具:把 5A 标注的字级边界做成 click track(每个字起点叠一记 1kHz 短哔)。
判法:听哔点是否贴着感知的字头——贴=标注边界准,超前/拖后=标注漂。一条一裁决。
输入: ../WordVoice-5A-Pipeline/<语料名>/annotation/<语料名>.mfa.qwen.jsonl
输出: ../WordVoice-5A-Pipeline/<语料名>/earcheck/*_beep.wav(与原音频同长,语音+哔声叠加)
用法: .venv/bin/python make_earcheck.py [语料名]   # 缺省 shulaibao;shulaibao_full=100 条扩量批
"""
import json
import os
import sys

import numpy as np
import librosa

NAME = sys.argv[1] if len(sys.argv) > 1 else 'shulaibao'
BASE = f'../WordVoice-5A-Pipeline/{NAME}'
DSP = f'{BASE}/annotation/{NAME}.mfa.qwen.jsonl'   # qwen 层边界即最终边界(dsp 层不改 start/end)
WAV_DIR = f'{BASE}/audio_files'
OUT_DIR = f'{BASE}/earcheck'
BEEP_HZ, BEEP_S, BEEP_AMP = 1000, 0.030, 0.40   # 30ms 短哔,响度足够压过语音又不糊字头

if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    n = 0
    with open(DSP) as f:
        for line in f:
            d = json.loads(line)
            y, sr = librosa.load(f"{WAV_DIR}/{d['audio_path']}", sr=None, mono=True)
            t = np.arange(int(BEEP_S * sr)) / sr
            beep = BEEP_AMP * np.sin(2 * np.pi * BEEP_HZ * t)
            beep *= np.minimum(1, np.arange(len(beep)) / (0.005 * sr))          # 5ms 淡入防爆点
            for w in d['mfa_words']:
                i = int(w['start'] * sr)
                j = min(i + len(beep), len(y))
                if i < len(y):
                    y[i:j] += beep[: j - i]
            out = f"{OUT_DIR}/{d['utt']}_beep.wav"
            import soundfile as sf
            sf.write(out, np.clip(y, -1, 1), sr)
            n += 1
    print(f'[ok] {n} 条 click track -> {OUT_DIR}', flush=True)
