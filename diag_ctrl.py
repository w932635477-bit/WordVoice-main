# -*- coding: utf-8 -*-
"""字级控制兑现度验证(门①前置实验):健康载体(男声参考)上逐维 A/B。
dur 三档(mask自预测 vs 3帧=120ms vs 10帧=400ms)看输出时长是否随指令变;
eng 两档(高0.9/低0.1)看能量;f0 两档(高0.9/低-0.9)看音高。
dur 有梯度 = 字级通道活着(门①机制成立)。
用法: python diag_ctrl.py [ckpt]
"""
import sys

import torch
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')
from cosyvoice.cli.cosyvoice import WordVoice  # noqa: E402
from get_timestamp_mmsfa import MMSFA_Aligner  # noqa: E402

sys.path.insert(0, '.')
import gen_probe2 as G  # noqa: E402


def gen_ctrl(text, key, tag, model, dur=None, eng=None, f0=None):
    """生成并按维度覆盖 target 段(None=保持原 mask 由模型自预测)。"""
    torch.manual_seed(20260910 + 4)
    cond = list(G.build_conditioning(REG[key]['wav'], REG[key]['transcript'], text))
    word_list, start_list, dur_list, bnd_list, tone_list, eng_list, f0_list = cond
    n_prompt = len(start_list)
    n_tgt = len(word_list) - n_prompt
    if dur is not None:
        dur_list = dur_list[:n_prompt] + [dur] * n_tgt
    if eng is not None:  # 覆盖后再走官方量化口径
        eng_list = eng_list[:n_prompt] + [eng] * n_tgt
    if f0 is not None:
        f0_list = f0_list[:n_prompt] + [f0] * n_tgt
    for j in model.wordvoice_inference(
            text, G.C3 + REG[key]['transcript'], REG[key]['wav'],
            word_list, start_list, dur_list, bnd_list, tone_list, eng_list, f0_list, stream=False):
        speech = j['tts_speech']
    out = f'probe_out/diag_ctrl_{tag}.wav'
    torchaudio.save(out, speech, model.sample_rate)
    ok, dur_s, rms, peak = G.alive_check(speech, model.sample_rate)
    print(f'  [{tag}] dur={dur_s:.1f}s rms={rms:.4f} peak={peak:.3f} -> {out}', flush=True)
    return speech


if __name__ == '__main__':
    ckpt = sys.argv[1] if len(sys.argv) > 1 else 'train_results/exp/wordvoice_llm/epoch_12_whole.pt'
    REG = G.REG
    G.ALIGNER = MMSFA_Aligner(model_path='checkpoints/mms_fa')

    print(f'== 加载 {ckpt} ==', flush=True)
    model = WordVoice(model_dir=G.MODEL_DIR, llm_path=ckpt,
                      flow_path=G.FM_PATH, hyper_yaml_path=G.YAML_PATH)

    text = G.ITEMS[1][2]  # bb_03 文本(男声参考下已验证健康)
    key = 'd_shandong_m'
    print('== dur 三档(bb_03文本+男声参考) ==', flush=True)
    gen_ctrl(text, key, 'dur_mask', model)                     # 模型自预测(对照)
    gen_ctrl(text, key, 'dur_3frame_120ms', model, dur=3)      # 逼短
    gen_ctrl(text, key, 'dur_10frame_400ms', model, dur=10)    # 逼长
    print('== eng 两档(量化后 token:高17/低1) ==', flush=True)
    gen_ctrl(text, key, 'eng_hi_tok17', model, eng=int((0.9 - 0.001) * 20))
    gen_ctrl(text, key, 'eng_lo_tok1', model, eng=int((0.1 - 0.001) * 20))
    print('== f0 两档(量化后 token:高18/低0) ==', flush=True)
    gen_ctrl(text, key, 'f0_hi_tok18', model, f0=int((0.9 + 0.999) * 10))
    gen_ctrl(text, key, 'f0_lo_tok0', model, f0=int((-0.9 + 0.999) * 10))
    print('DONE')
