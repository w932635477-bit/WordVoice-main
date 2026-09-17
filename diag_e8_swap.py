# -*- coding: utf-8 -*-
"""E8 换件消融(9-12 调研收口):毒走嵌入还是走 speech token?
4 格:全F(毒基线)/F条件+M嵌入/M条件+F嵌入/全M(健基线),同文本同 seed,读数=时长比。
E7 已排除:f0(毒源 0.35<E6健康 0.46)、token 单字统计(无异常)、性别(E6 真人女健康)。
用法: .venv/bin/python diag_e8_swap.py
"""
import sys

import torch
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')
import gen_probe2 as G  # noqa: E402
from get_timestamp_mmsfa import MMSFA_Aligner  # noqa: E402
from cosyvoice.cli.cosyvoice import WordVoice  # noqa: E402

TEXT = '你看这天儿,眼瞅着要下雨,赶紧把衣裳收家去。'   # bb_04 女声句(毒文本证据点)
SEED = 20260912


def build_input(model, ref_key):
    """复刻 wordvoice_inference 内部:frontend_zero_shot_wordvoice 的 model_input dict。"""
    wav, tr = G.REG[ref_key]['wav'], G.REG[ref_key]['transcript']
    cond = G.build_conditioning(wav, tr, TEXT)
    tts = list(model.frontend.text_normalize(TEXT, split=False))[0]
    ptext = model.frontend.text_normalize(G.C3 + tr, split=False)
    return model.frontend.frontend_zero_shot_wordvoice(tts, ptext, wav, *cond,
                                                       model.sample_rate, '')


if __name__ == '__main__':
    G.ALIGNER = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    model = WordVoice(model_dir=G.MODEL_DIR,
                      llm_path='checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt',
                      flow_path=G.FM_PATH, hyper_yaml_path=G.YAML_PATH)

    miF = build_input(model, 'd_shandong_f')
    miM = build_input(model, 'd_shandong_m')
    cells = [
        ('A 全F(毒基线)', miF),
        ('B F条件+M嵌入', {**miF, 'llm_embedding': miM['llm_embedding'],
                           'flow_embedding': miM['flow_embedding']}),
        ('C M条件+F嵌入', {**miM, 'llm_embedding': miF['llm_embedding'],
                           'flow_embedding': miF['flow_embedding']}),
        ('D 全M(健基线)', miM),
    ]
    for name, mi in cells:
        torch.manual_seed(SEED)
        for out in model.model.wordvoice_tts(**mi, stream=False):
            speech = out['tts_speech']
        ok, dur, rms, peak = G.alive_check(speech, model.sample_rate)
        path = f'probe_out/diag_e8_{name[0]}.wav'
        torchaudio.save(path, speech, model.sample_rate)
        print(f'{name}: dur={dur:.1f}s rms={rms:.4f} peak={peak:.3f} alive={ok} -> {path}', flush=True)
