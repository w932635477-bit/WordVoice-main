# -*- coding: utf-8 -*-
"""bb_04 根因诊断:女声参考处理链 vs 文本本身的交叉矩阵。
E1: bb_04 文本 + 男声参考  → 文本是否有罪
E2: bb_03 文本 + 女声参考  → 女声参考是否有罪
D : 男女参考的提条件过程对比(对齐词数/dur token/量化 eng/f0)
用法: python diag_bb04.py [ckpt]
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


def cond_stats(prompt_speech, prompt_text):
    """打印提条件过程的关键中间量。"""
    words = G.normalize_text(prompt_text)
    align = ALIGNER.infer(prompt_speech, words, 'zh')
    align = ALIGNER.optimize(prompt_speech, align)
    word_list = [x['word'] for x in align]
    durs = [round(x['end'] - x['start'], 2) for x in align]
    print(f'  对齐: {len(word_list)} 词 (文本 {len(words.split())} 字): {"".join(word_list)}')
    print(f'  逐词dur(s): {durs}')
    f0, eng, tone, bnd = __import__('get_dsp').extract_words_dsp(prompt_speech, align)
    print(f'  原始f0: {[round(x,2) for x in f0]}')
    print(f'  原始eng: {[round(x,2) for x in eng]}')
    print(f'  tone: {tone}')
    print(f'  bnd: {bnd}')
    return align


def gen(text, key, tag, ckpt_model):
    """用指定参考 key 生成 text,存盘并报活体。"""
    torch.manual_seed(20260910 + 4)
    cond = G.build_conditioning(REG[key]['wav'], REG[key]['transcript'], text)
    for j in ckpt_model.wordvoice_inference(
            text, G.C3 + REG[key]['transcript'], REG[key]['wav'],
            *cond, stream=False):
        speech = j['tts_speech']
    out = f'probe_out/diag_{tag}.wav'
    torchaudio.save(out, speech, ckpt_model.sample_rate)
    ok, dur, rms, peak = G.alive_check(speech, ckpt_model.sample_rate)
    print(f'  [{tag}] {"ALIVE" if ok else "WARN"} dur={dur:.1f}s rms={rms:.4f} peak={peak:.3f} -> {out}')


if __name__ == '__main__':
    ckpt = sys.argv[1] if len(sys.argv) > 1 else 'train_results/exp/wordvoice_llm/epoch_12_whole.pt'
    REG = G.REG
    ALIGNER = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    G.ALIGNER = ALIGNER  # gen_probe2.build_conditioning 引用其模块级 ALIGNER(由其 main() global 赋值,import 不触发)

    print('== D1: 男声参考提条件 ==', flush=True)
    cond_stats(REG['d_shandong_m']['wav'], REG['d_shandong_m']['transcript'])
    print('== D2: 女声参考提条件 ==', flush=True)
    cond_stats(REG['d_shandong_f']['wav'], REG['d_shandong_f']['transcript'])

    print(f'== 加载 {ckpt} ==', flush=True)
    t0 = time.time()
    model = WordVoice(model_dir=G.MODEL_DIR, llm_path=ckpt,
                      flow_path=G.FM_PATH, hyper_yaml_path=G.YAML_PATH)
    print(f'模型就绪 {time.time()-t0:.0f}s', flush=True)

    print('== E1: bb_04文本 + 男声参考 ==', flush=True)
    gen(G.ITEMS[2][2], 'd_shandong_m', 'E1_bb04text_mref', model)
    print('== E2: bb_03文本 + 女声参考 ==', flush=True)
    gen(G.ITEMS[1][2], 'd_shandong_f', 'E2_bb03text_fref', model)
    print('DONE')
