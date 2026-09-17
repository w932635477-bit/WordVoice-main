# -*- coding: utf-8 -*-
"""判别实验:星爷原声当参考声,量行5时长斜率(2026-09-13)。

裁决线(跑前立定):
  slope(star_ref) - slope(d_shandong_m_ref) >= +0.10 且绝对值 >= 0.80
    -> prompt 通道可带韵律先验,SaaS 管线级修复可行
  差 < 0.10 -> 训练分布缺失坐实,二期训练

控制变量:target=行5星爷实测五维,种子=SEED_BASE+5(与 full_line05 一致),
唯一差异=prompt 段(星爷行1-4段 vs d_shandong_m 常速参考)。
"""
import json
import sys

import numpy as np
import torch
import torchaudio

sys.path.append('.')
from stage3_star_dialect import (  # noqa: E402
    C3, CKPT, FM_PATH, MODEL_DIR, OUT_DIR, REF_KEY, SEED_BASE, YAML_PATH,
    build_line_condition, load_aligner, load_model, normalize_chars)

REF_LO, REF_HI = 1, 5   # 参考段=行1-4(含行3拖腔字,避行5)
TGT_LI = 5              # target=行5(含拖腔字「田」0.38s)


def cut_ref_seg(cond):
    """裁星爷行1-4段存盘,返回 (wav路径, transcript)。"""
    align = json.load(open('dialect_ref/registry.json'))
    del align
    lo, hi = cond['lines'][REF_LO][0], cond['lines'][REF_HI - 1][1]
    raw_lines = [ln.strip() for ln in open('/Users/weilei/DialVox Studio/星爷_副本2/星爷.txt', encoding='utf-8') if ln.strip()]
    text = ''.join(raw_lines[REF_LO:REF_HI])
    w, sr = torchaudio.load(cond['wav'])
    s, e = int(cond['starts'][lo] * sr), int(cond['ends'][hi - 1] * sr)
    out = f'{OUT_DIR}/star_ref_seg.wav'
    torchaudio.save(out, w[:, s:e], sr)
    print(f'参考段 行{REF_LO}-{REF_HI - 1} "{text}" '
          f'{cond["ends"][hi-1]-cond["starts"][lo]:.1f}s -> {out}')
    return out, text


def ref_cond_from(aligner, wav, text):
    """任意参考段提五维(build_ref_condition 泛化版)。"""
    align = aligner.infer(wav, normalize_chars(text), 'zh')
    align = aligner.optimize(wav, align)
    from get_dsp import extract_words_dsp
    from stage3_star_dialect import BOUNDARY_CLASS, TONE_CLASS, q_eng, q_f0
    f0_raw, eng_raw, tone_raw, bnd_raw = extract_words_dsp(wav, align)
    start_tok, dur_tok = [], []
    for x in align:
        s = int(x['start'] * 25 + 0.6)
        e = max(s + 1, int(x['end'] * 25 + 0.6))
        start_tok.append(s)
        dur_tok.append(e - s)
    return {
        'words': [x['word'] for x in align], 'start_tok': start_tok, 'dur_tok': dur_tok,
        'bnd_idx': [BOUNDARY_CLASS.index(b) if b in BOUNDARY_CLASS else 5 for b in bnd_raw],
        'tone_idx': [TONE_CLASS.index(t) if t in TONE_CLASS else 7 for t in tone_raw],
        'eng_q': [q_eng(x) for x in eng_raw], 'f0_q': [q_f0(x) for x in f0_raw],
    }


def slope_of(aligner, wav, cond, li):
    """对齐生成wav,量单行字时长斜率 vs 模板。"""
    lo, hi = cond['lines'][li]
    text = ''.join(cond['words'][lo:hi])
    align = aligner.infer(wav, normalize_chars(text), 'zh')
    align = aligner.optimize(wav, align)
    n = min(len(align), hi - lo)
    gen = np.array([x['end'] - x['start'] for x in align[:n]])
    tpl = np.array([cond['ends'][i] - cond['starts'][i] for i in range(lo, lo + n)])
    slope = float(np.polyfit(tpl, gen, 1)[0])
    print(f'  对齐{n}/{hi-lo}字 slope={slope:.2f}  逐字(模板->生成):')
    for k in range(n):
        mark = ' <--拖腔' if tpl[k] >= 0.30 else ''
        print(f'    {cond["words"][lo+k]} {tpl[k]:.2f}->{gen[k]:.2f}{mark}')
    return slope


def main():
    cond = json.load(open(f'{OUT_DIR}/star_cond.json', encoding='utf-8'))
    reg = json.load(open('dialect_ref/registry.json'))
    aligner = load_aligner()

    seg_wav, seg_text = cut_ref_seg(cond)
    print('提星爷参考段五维 ...', flush=True)
    ref_star = ref_cond_from(aligner, seg_wav, seg_text)

    model = load_model()
    cond7 = build_line_condition(cond, ref_star, *cond['lines'][TGT_LI])
    torch.manual_seed(SEED_BASE + TGT_LI)  # 与 full_line05 同种子
    for j in model.wordvoice_inference(
            ''.join(cond['words'][cond['lines'][TGT_LI][0]:cond['lines'][TGT_LI][1]]),
            C3 + seg_text, seg_wav, *cond7, stream=False):
        speech = j['tts_speech']
    exp_wav = f'{OUT_DIR}/probe_starref_line{TGT_LI:02d}.wav'
    torchaudio.save(exp_wav, speech, model.sample_rate)
    print(f'实验组生成 {speech.shape[1]/model.sample_rate:.1f}s -> {exp_wav}')

    print('\n[实验组] 星爷参考:')
    s_star = slope_of(aligner, exp_wav, cond, TGT_LI)
    print('[对照组] d_shandong_m 参考(已有 full_line05):')
    s_dial = slope_of(aligner, f'{OUT_DIR}/full_line{TGT_LI:02d}.wav', cond, TGT_LI)

    d = s_star - s_dial
    print(f'\n斜率: 星爷参考={s_star:.2f}  方言参考={s_dial:.2f}  差={d:+.2f}')
    if d >= 0.10 and s_star >= 0.80:
        print('裁决: prompt通道可带韵律先验 -> 管线级修复可行(SaaS自参考策略)')
    elif d < 0.10:
        print('裁决: 训练分布缺失坐实 -> 二期训练补拖腔语料')
    else:
        print('裁决: 部分改善,两通道都有贡献 -> 需组合方案')
    print(f'人耳: afplay "{exp_wav}"')


if __name__ == '__main__':
    main()
