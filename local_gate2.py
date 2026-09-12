# -*- coding: utf-8 -*-
"""门②(本地版):方言不退化(硬门)——0.0 基线同清单同 seed 训后重生成。
口径转换(6.4 定案):基线走 zero_shot(底座可用路径),ep12 走 wordvoice_inference
字级条件路径(训后模型唯一健康路径)。文本/参考/seed 与 gen_baseline.py 完全一致。
默认跳过 6 条女声句(d_shandong_f=bb_04 ep12 时代定案分布外毒源,挂账);--female=只补跑女声 6 条,
不动已验证的男声 14 条。毒源判断建立于 ep12 系模型,官方成品(4700h 分布)未测——本开关即为此复测。
B 臂 4 条:无 instruct 路径的 ckpt 用同文本+对应方言参考克隆,对比基线 instruct 版方言味。
输出 outputs/dialect_baseline_<tag>/(与 0.0 基线并排,人耳 A/B)。
用法: python local_gate2.py [ckpt] [--female]
"""
import sys
import time

import torch
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')
import gen_probe2 as G  # noqa: E402
import gen_baseline as B  # noqa: E402  ITEMS/BASE_SEED 唯一真源
from get_timestamp_mmsfa import MMSFA_Aligner  # noqa: E402
from cosyvoice.cli.cosyvoice import WordVoice  # noqa: E402

OUT_DIR = None  # main 里按 ckpt 名填充(dialect_baseline_epN)
# B 臂 instruct→克隆参考映射(基线 B 臂用 zh_cn 提音色+instruct 文案,ep12 用方言参考)
B_REF_MAP = {17: 'd_shandong_m', 18: 'd_shandong_m', 19: 'd_sichuan_m', 20: 'zh_hk'}


def baseline_dur(idx):
    import soundfile as sf
    info = sf.info(f'../../outputs/dialect_baseline/bb_{idx:02d}_{"clone" if idx <= 16 else "instruct"}_'
                   f'{dict((i[0], i[2]) for i in B.ITEMS)[idx]}.wav')
    return info.duration


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    female_only = '--female' in sys.argv  # 只补跑女声挂账 6 条
    ckpt = args[0] if args else 'checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt'
    import os
    # splitext 先去 .pt(裸 ckpt 名如 wordvoice_llm_zh.pt 曾产出带 .pt 后缀的目录,已修)
    tag = os.path.splitext(os.path.basename(ckpt))[0].replace('_whole', '').replace('epoch_', 'ep')
    OUT_DIR = f'../../outputs/dialect_baseline_{tag}'
    os.makedirs(OUT_DIR, exist_ok=True)
    G.ALIGNER = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    model = WordVoice(model_dir=G.MODEL_DIR, llm_path=ckpt,
                      flow_path=G.FM_PATH, hyper_yaml_path=G.YAML_PATH)

    n_ok = 0
    for idx, arm, dialect, seed_key, tts_text, _ in B.ITEMS:
        key = B_REF_MAP.get(idx) if arm == 'instruct' else seed_key
        if female_only and key != 'd_shandong_f':
            continue
        if key == 'd_shandong_f' and not female_only:
            print(f'[{idx:02d}|{arm}|{dialect}] SKIP——女声参考分布外(默认跳过,--female 补测)', flush=True)
            continue
        torch.manual_seed(B.BASE_SEED + idx)
        t0 = time.time()
        try:
            cond = G.build_conditioning(G.REG[key]['wav'], G.REG[key]['transcript'], tts_text)
            for j in model.wordvoice_inference(
                    tts_text, G.C3 + G.REG[key]['transcript'], G.REG[key]['wav'],
                    *cond, stream=False):
                speech = j['tts_speech']
            out = f'{OUT_DIR}/bb_{idx:02d}_{arm}_{dialect}.wav'
            torchaudio.save(out, speech, model.sample_rate)
            ok, dur_s, rms, peak = G.alive_check(speech, model.sample_rate)
            ratio = dur_s / baseline_dur(idx)
            n_ok += ok
            print(f'[{idx:02d}|{arm}|{dialect}|{key}] {"ALIVE" if ok else "WARN"} '
                  f'dur={dur_s:.1f}s(基线{ratio:.1f}×) rms={rms:.4f} peak={peak:.3f} '
                  f'({time.time()-t0:.0f}s)', flush=True)
        except Exception as e:
            print(f'[{idx:02d}] FAIL {type(e).__name__}: {e}', flush=True)
    print(f'\n完成 {n_ok} ALIVE——人耳:与 outputs/dialect_baseline/ 同名 A/B,判山东味/方言味洗没洗')
