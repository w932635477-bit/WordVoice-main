# -*- coding: utf-8 -*-
"""方言转换管线:用户上传模板 → 指定方言版,保留模板的停顿板眼结构。

用法:
  python dialect_pipeline.py <template.wav> <text.txt> <dialect_id> [输出.wav]

流程:
  1. dialect_ref/registry.json 取方言种子(wav + 转写)
  2. 能量法提取模板停顿结构(语音段序列)
  3. CV3 zero-shot 克隆生成(模板文本原样,标点=句读透传)
  4. 板眼对齐:生成段逐段变速到模板段长,段间停顿直接用模板的
  5. 校验:时长锁±0.2s(超差则全局伸缩兜底)、削波检查
"""
import sys
import os
import json
import numpy as np
import librosa
import torch
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
from cosyvoice.cli.cosyvoice import WordVoice

SR = 24000
C3 = 'You are a helpful assistant.<|endofprompt|>'
PAUSE_MIN_S = 0.15     # 语音段最短长度(过滤杂段)
ENERGY_RATIO = 0.06     # 能量低于峰值6%算静音
DUR_TOL = 0.2           # 时长锁容差(学 V1 自动校验)


def pause_structure(y):
    """能量法 → 句读级语音段列表 [(start_s, end_s), ...]
    间隙<PAUSE_MIN_S 的相邻段合并(字间微间隙不算停顿,只认句读级板眼)"""
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=256)[0]
    hop = 256 / SR
    thr = rms.max() * ENERGY_RATIO
    voiced = rms >= thr
    raw = []
    start = None
    for i, v in enumerate(voiced):
        if v and start is None:
            start = i
        elif not v and start is not None:
            raw.append((start * hop, i * hop))
            start = None
    if start is not None:
        raw.append((start * hop, len(voiced) * hop))
    merged = []
    for s, e in raw:
        if e - s < 0.05:  # 毛刺段直接丢
            continue
        if merged and s - merged[-1][1] < PAUSE_MIN_S:
            merged[-1] = (merged[-1][0], e)  # 微间隙:并段
        else:
            merged.append((s, e))
    return merged


def stretch_to(y, target_s):
    """变速不变调:整段伸缩到 target_s 秒(相位声码器,小幅度伸缩质量可接受)"""
    cur = len(y) / SR
    if cur <= 0.02 or abs(cur - target_s) < 0.02:
        return y[:int(target_s * SR)] if len(y) >= int(target_s * SR) else np.pad(y, (0, int(target_s * SR) - len(y)))
    out = librosa.effects.time_stretch(y, rate=cur / target_s)
    n = int(target_s * SR)
    if len(out) > n:
        return out[:n]
    return np.pad(out, (0, n - len(out)))


def main():
    template_wav, text_file, dialect_id = sys.argv[1], sys.argv[2], sys.argv[3]
    out_path = sys.argv[4] if len(sys.argv) > 4 else f'outputs/dialect_out_{dialect_id}.wav'
    os.makedirs('outputs', exist_ok=True)

    with open('dialect_ref/registry.json') as f:
        reg = json.load(f)[dialect_id]
    with open(text_file) as f:
        tpl_text = f.read().strip()

    tpl_y, _ = librosa.load(template_wav, sr=SR)
    tpl_segs = pause_structure(tpl_y)
    print(f"[模板] {len(tpl_y)/SR:.2f}s 语音段{len(tpl_segs)}个 板眼结构={[f'{e-s:.2f}' for s, e in tpl_segs]}")

    print("[生成] 加载 CV3 底座...")
    model = WordVoice(model_dir='checkpoints/Fun-CosyVoice3-0.5B')
    prompt_text = f"{C3}{reg['transcript']}"
    # 逗号后强制换气标记:把停顿边界从种子的停顿风格解耦(国语系种子连读会带崩生成侧句读)
    gen_text = tpl_text.replace('，', '，[breath]')
    for j in model.inference_zero_shot(gen_text, prompt_text, reg['wav'], text_frontend=False):
        gen = j['tts_speech'].squeeze().cpu().numpy()
    gen_segs = pause_structure(gen)
    print(f"[生成] {len(gen)/SR:.2f}s 语音段{len(gen_segs)}个")

    # ponytail: 段数不匹配时取 min 对齐,尾部差由全局时长锁兜底;逐段双向配对(如内容对不上)等真出现再做
    n = min(len(tpl_segs), len(gen_segs))
    if n == 0:
        print("!! 无有效语音段,输出未对齐的原始生成")
        final = gen
    else:
        pieces = []
        prev_end = None
        for i in range(n):
            ts, te = tpl_segs[i]
            gs, ge = gen_segs[i]
            seg = stretch_to(gen[int(gs * SR):int(ge * SR)], te - ts)
            silence = ts if prev_end is None else ts - prev_end
            pieces.append(np.zeros(max(0, int(silence * SR))))
            pieces.append(seg)
            prev_end = te
        final = np.concatenate(pieces)

    out_dur, tpl_dur = len(final) / SR, len(tpl_y) / SR
    clip = int(np.sum(np.abs(final) > 0.999))
    print(f"[校验] 输出{out_dur:.2f}s vs 模板{tpl_dur:.2f}s 差{abs(out_dur - tpl_dur):.2f}s 削波={clip}")
    if abs(out_dur - tpl_dur) > DUR_TOL:
        final = stretch_to(final, tpl_dur)
        print(f"[校验] 超差,全局伸缩锁到 {tpl_dur:.2f}s")
    clip = int(np.sum(np.abs(final) > 0.999))
    if clip > 0:
        peak = np.abs(final).max()
        final = final / peak * 0.98
        print(f"[校验] 削波{clip}样本,归一化到0.98")

    torchaudio.save(out_path, torch.tensor(final).unsqueeze(0).float(), SR)
    print(f"[输出] {out_path}")


if __name__ == '__main__':
    main()
