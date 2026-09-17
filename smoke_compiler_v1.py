# -*- coding: utf-8 -*-
"""[throwaway 调研冒烟] 谱编译器可行性验证(2026-09-13,deep-research 本地验证件,勿入库)。

问题:程序合成/变换的五维谱(非音频提取)能否驱动 epoch_2 且节奏可编辑?
三条对比(行5「家中有屋又有田」):
  A 基线=星爷实测谱(stage3_out/full_line05.wav,已有,不重跑)
  B 变换谱=实测谱 dur×0.85(其余四维原样) → 验证「改谱=改节奏」因果
  C 合成谱=纯规则(dur 均分 10 帧/字,行内 b0 连续+行末 b2,ton/eng/f0 全 mask)
      → 验证零模板合成谱底线 + epoch_2 混合控制(mask 让引擎自规划音色轴)是否活

用法:cd models/WordVoice-main && .venv/bin/python smoke_compiler_v1.py
"""
import json
import os

import torch
import torchaudio

import stage3_star_dialect as s3


def gen_variant(model, reg, ref_cond, cond, li, tag, dur, bnd, tone, eng, f0):
    """按给定 target 段五维生成一行,返回活体指标+引擎回读谱。"""
    lo, hi = cond['lines'][li]
    text = ''.join(cond['words'][lo:hi])
    torch.manual_seed(s3.SEED_BASE + li)
    cond7 = (
        ref_cond['words'] + cond['words'][lo:hi],
        ref_cond['start_tok'],
        ref_cond['dur_tok'] + dur,
        ref_cond['bnd_idx'] + bnd,
        ref_cond['tone_idx'] + tone,
        ref_cond['eng_q'] + eng,
        ref_cond['f0_q'] + f0,
    )
    used = {}
    for j in model.wordvoice_inference(
            text, s3.C3 + reg[s3.REF_KEY]['transcript'], reg[s3.REF_KEY]['wav'],
            *cond7, stream=False):
        speech = j['tts_speech']
        used = {k: j.get(k) for k in ('dur_list', 'bnd_list', 'tone_list', 'eng_list', 'f0_list')}
    out = f'{s3.OUT_DIR}/cmp_{tag}_line{li:02d}.wav'
    torchaudio.save(out, speech, model.sample_rate)
    dur_s = speech.shape[1] / model.sample_rate
    rms = speech.pow(2).mean().sqrt().item()
    ok = (0.3 < dur_s < 60) and (rms > 1e-4) and (not torch.isnan(speech).any().item())
    return out, ok, dur_s, rms, used


def main():
    cond = json.load(open(s3.COND_JSON, encoding='utf-8'))
    reg = json.load(open('dialect_ref/registry.json'))
    ref_cond = s3.build_ref_condition(s3.load_aligner(), reg)
    model = s3.load_model()

    li = 5
    lo, hi = cond['lines'][li]
    n = hi - lo
    tpl_span = cond['ends'][hi - 1] - cond['starts'][lo]
    print(f'行{li} "{"".join(cond["words"][lo:hi])}" 字数={n} 模板span={tpl_span:.2f}s')

    # B: 变换谱 dur×0.85(其余原样)
    dur_b = [max(1, int(d * 0.85)) for d in cond['dur_tok'][lo:hi]]
    out_b, ok_b, d_b, r_b, _ = gen_variant(
        model, reg, ref_cond, cond, li, 'B_dur085',
        dur_b, cond['bnd_idx'][lo:hi], cond['tone_idx'][lo:hi],
        cond['eng_q'][lo:hi], cond['f0_q'][lo:hi])
    print(f'[B 变换谱 dur×0.85] {"ALIVE" if ok_b else "WARN"} dur={d_b:.2f}s rms={r_b:.4f} '
          f'(谱dur合计={sum(dur_b)/25:.2f}s vs 原谱 {sum(cond["dur_tok"][lo:hi])/25:.2f}s) -> {out_b}')

    # C: 合成谱(纯规则节奏轴 + 音色轴全 mask=引擎自规划)
    dur_c = [10] * n            # 0.4s/字
    bnd_c = [0] * (n - 1) + [2]  # 连读,行末中停
    tone_c = [7] * n             # mask
    eng_c = [20] * n             # mask(量化后档)
    f0_c = [20] * n              # mask
    out_c, ok_c, d_c, r_c, used_c = gen_variant(
        model, reg, ref_cond, cond, li, 'C_synth', dur_c, bnd_c, tone_c, eng_c, f0_c)
    print(f'[C 合成谱 规则+mask] {"ALIVE" if ok_c else "WARN"} dur={d_c:.2f}s rms={r_c:.4f} '
          f'(谱dur合计={sum(dur_c)/25:.2f}s) -> {out_c}')
    if used_c.get('tone_list') is not None:
        off = len(ref_cond['words'])
        print(f'  C 引擎自规划(target段) tone={used_c["tone_list"][off:]}')
        print(f'  C 引擎自规划(target段) eng ={used_c["eng_list"][off:]}')

    a = f'{s3.OUT_DIR}/full_line{li:02d}.wav'
    if os.path.exists(a):
        w, sr = torchaudio.load(a)
        print(f'[A 基线 实测谱] dur={w.shape[1]/sr:.2f}s -> {a}')
        print(f'听单连播: afplay {a} && afplay {out_b} && afplay {out_c}')


if __name__ == '__main__':
    main()
