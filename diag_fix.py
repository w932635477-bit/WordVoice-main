# -*- coding: utf-8 -*-
"""bb_04 修复验证 E3:女声参考 + target 段 dur 显式指定。
官方代码 dur 维度无上限防御(调研报告:duration_predictor 自由 argmax + max_token_text_ratio=20),
target mask dur=35(1.4s/字)在女声参考条件下触发拖长。显式 dur=5 帧(0.2s/字)验证是否恢复。
用法: python diag_fix.py [ckpt]
"""
import sys
import time

import torch
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')
from cosyvoice.cli.cosyvoice import WordVoice  # noqa: E402
from get_timestamp_mmsfa import MMSFA_Aligner  # noqa: E402

sys.path.insert(0, '.')
import gen_probe2 as G  # noqa: E402

TARGET_DUR = 5  # 帧(25fps)=0.2s/字,正常语速


def gen_fix(text, key, tag, ckpt_model):
    """女声参考生成,target 段 dur 显式覆盖(掐死 duration_predictor 拖长通道)。"""
    torch.manual_seed(20260910 + 4)
    cond = G.build_conditioning(REG[key]['wav'], REG[key]['transcript'], text)
    word_list, start_list, dur_list, bnd_list, tone_list, eng_list, f0_list = cond
    n_prompt = len(start_list)
    dur_list = dur_list[:n_prompt] + [TARGET_DUR] * (len(dur_list) - n_prompt)
    for j in ckpt_model.wordvoice_inference(
            text, G.C3 + REG[key]['transcript'], REG[key]['wav'],
            word_list, start_list, dur_list, bnd_list, tone_list, eng_list, f0_list, stream=False):
        speech = j['tts_speech']
    out = f'probe_out/diag_{tag}.wav'
    torchaudio.save(out, speech, ckpt_model.sample_rate)
    ok, dur, rms, peak = G.alive_check(speech, ckpt_model.sample_rate)
    print(f'  [{tag}] {"ALIVE" if ok else "WARN"} dur={dur:.1f}s rms={rms:.4f} peak={peak:.3f} -> {out}', flush=True)


if __name__ == '__main__':
    ckpt = sys.argv[1] if len(sys.argv) > 1 else 'train_results/exp/wordvoice_llm/epoch_12_whole.pt'
    REG = G.REG
    G.ALIGNER = MMSFA_Aligner(model_path='checkpoints/mms_fa')

    print(f'== 加载 {ckpt} ==', flush=True)
    model = WordVoice(model_dir=G.MODEL_DIR, llm_path=ckpt,
                      flow_path=G.FM_PATH, hyper_yaml_path=G.YAML_PATH)

    print(f'== E3: bb_04文本 + 女声参考 + target dur={TARGET_DUR} ==', flush=True)
    gen_fix(G.ITEMS[2][2], 'd_shandong_f', 'E3_bb04_fref_dur5', model)

    print('== E5: bb_04原配(女声参考+dur原mask) × 5 seed ==', flush=True)
    for sd in [20260910 + 4, 20260911, 20260912, 20260913, 20260914]:
        torch.manual_seed(sd)
        cond = G.build_conditioning(REG['d_shandong_f']['wav'], REG['d_shandong_f']['transcript'], G.ITEMS[2][2])
        for j in model.wordvoice_inference(
                G.ITEMS[2][2], G.C3 + REG['d_shandong_f']['transcript'], REG['d_shandong_f']['wav'],
                *cond, stream=False):
            speech = j['tts_speech']
        out = f'probe_out/diag_E5_bb04_seed{sd}.wav'
        torchaudio.save(out, speech, model.sample_rate)
        ok, dur, rms, peak = G.alive_check(speech, model.sample_rate)
        print(f'  [seed {sd}] {"ALIVE" if ok else "WARN"} dur={dur:.1f}s rms={rms:.4f} peak={peak:.3f}', flush=True)
    print('DONE')
