# -*- coding: utf-8 -*-
"""判别实验3:拼接参考(星爷韵律段+方言口音段),量行5斜率+出人耳件(2026-09-13)。

代码事实(wordvoice_llm.py:586-606):节奏骨架走 ref 段 speech_token 帧数分布,
ref 段 dur token 会被实测帧数覆写(593)→ 唯一接口内混合路=拼接 wav。

裁决线(跑前立定):
  slope>=0.85 且人耳方言味浓 -> 拼接策略成立,SaaS=用户模板段+方言段拼接
  slope<0.80 -> speech_token 韵律被稀释,转真人方言快板参考路
"""
import json
import sys

import numpy as np
import torch
import torchaudio

sys.path.append('.')
from probe_ref_star import ref_cond_from, slope_of  # noqa: E402
from stage3_star_dialect import (  # noqa: E402
    C3, OUT_DIR, REF_KEY, SEED_BASE, build_line_condition, load_aligner,
    load_model, normalize_chars)

TGT_LI = 5
STAR_LO, STAR_HI = 3, 5   # 星爷行3-4(6.5s,含两个拖腔字,比行1-4短减稀释)


def concat_wavs(a_path, b_path, gap_s, out_path):
    """两段 wav 拼接(静音 gap),重采样到 a 的采样率。"""
    wa, sr_a = torchaudio.load(a_path)
    wb, sr_b = torchaudio.load(b_path)
    wa = wa.mean(dim=0, keepdim=True)   # 统一单声道
    wb = wb.mean(dim=0, keepdim=True)
    if sr_b != sr_a:
        wb = torchaudio.functional.resample(wb, sr_b, sr_a)
    gap = torch.zeros(1, int(gap_s * sr_a))
    cat = torch.cat([wa, gap, wb], dim=1)
    torchaudio.save(out_path, cat, sr_a)
    return out_path, cat.shape[1] / sr_a


def main():
    cond = json.load(open(f'{OUT_DIR}/star_cond.json', encoding='utf-8'))
    reg = json.load(open('dialect_ref/registry.json'))
    aligner = load_aligner()
    star_txt = ''.join(open('/Users/weilei/DialVox Studio/星爷_副本2/星爷.txt', encoding='utf-8').read().split('\n')[STAR_LO:STAR_HI]).strip()
    dial_txt = reg[REF_KEY]['transcript'].replace('，', '').replace('。', '')

    # 裁星爷行3-4短段
    lo, hi = cond['lines'][STAR_LO][0], cond['lines'][STAR_HI - 1][1]
    w, sr = torchaudio.load(cond['wav'])
    s, e = int(cond['starts'][lo] * sr), int(cond['ends'][hi - 1] * sr)
    star_seg = f'{OUT_DIR}/star_ref_seg34.wav'
    torchaudio.save(star_seg, w[:, s:e], sr)
    print(f'星爷段 行{STAR_LO}-{STAR_HI-1} "{star_txt}" {(e-s)/sr:.1f}s')

    model = load_model()
    results = {}
    for tag, (first, second) in {
        'dial_first': (reg[REF_KEY]['wav'], star_seg),
        'star_first': (star_seg, reg[REF_KEY]['wav']),
    }.items():
        # 方言段文本去标点(normalize 后 ref 对齐需要干净字列)
        if tag == 'dial_first':
            text_a = dial_txt
            text_b = star_txt
        else:
            text_a = star_txt
            text_b = dial_txt
        wav_path, total = concat_wavs(first, second, 0.3, f'{OUT_DIR}/ref_mix_{tag}.wav')
        transcript = text_a + text_b  # prompt_text 拼接
        print(f'\n[{tag}] 拼接参考 {total:.1f}s prompt_text={transcript[:40]}...', flush=True)
        ref_cond = ref_cond_from(aligner, wav_path, transcript)
        if len(ref_cond['words']) != len(normalize_chars(transcript).split()):
            print(f'  [WARN] 参考段对齐 {len(ref_cond["words"])} 字 vs 文本 '
                  f'{len(normalize_chars(transcript).split())} 字,条件粗化但继续')
        cond7 = build_line_condition(cond, ref_cond, *cond['lines'][TGT_LI])
        torch.manual_seed(SEED_BASE + TGT_LI)
        for j in model.wordvoice_inference(
                ''.join(cond['words'][cond['lines'][TGT_LI][0]:cond['lines'][TGT_LI][1]]),
                C3 + transcript, wav_path, *cond7, stream=False):
            speech = j['tts_speech']
        exp = f'{OUT_DIR}/probe_mix_{tag}_line{TGT_LI:02d}.wav'
        torchaudio.save(exp, speech, model.sample_rate)
        print(f'  生成 {speech.shape[1]/model.sample_rate:.1f}s -> {exp}')
        print(f'  [{tag}] 斜率:')
        results[tag] = slope_of(aligner, exp, cond, TGT_LI)

    print('\n汇总: 星爷纯参考=1.00 / 方言纯参考=2.20(乱)')
    for tag, s in results.items():
        verdict = '韵律保持' if s >= 0.85 else ('韵律丢' if s < 0.80 else '部分')
        print(f'  {tag}: slope={s:.2f} {verdict}')
    print(f'人耳(方言味): afplay "{OUT_DIR}/probe_mix_dial_first_line05.wav" 与 '
          f'afplay "{OUT_DIR}/probe_mix_star_first_line05.wav"')


if __name__ == '__main__':
    main()
