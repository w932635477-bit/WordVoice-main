# -*- coding: utf-8 -*-
"""生成保真度探针(2026-09-14):dur 探针暴露①③档用词错误,量化判「系统性退化 vs 采样运气」。
矩阵:A默认/C每字600ms × 参考声{demo朗读, d_shandong_m方言} × 种子{1,2,3} = 12 段。
评权:funasr Paraformer-zh 转写 vs 目标文本「武松打虎真好汉」字准率(另一脚本跑)。"""
import os
import sys
import time

import torch

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')
import wordvoice_infer as wi  # noqa: E402
from cosyvoice.cli.cosyvoice import WordVoice  # noqa: E402
from get_timestamp_mmsfa import MMSFA_Aligner  # noqa: E402

CKPT = 'step2_ckpts/epoch_2_whole.pt'
TEXT = '武松打虎真好汉'
OUT_DIR = 'probe_out/fidelity'

REFS = {
    'demo': ('伊阳一约，但听了既惭愧，又害怕，回到书斋灭了灯。水下的。', 'demo/prompt_speech_zh.mp3'),
    'shandong': ('今儿个天气真好，咱去菜市场，买苹果跟梨，再顺便逛逛书店。', 'dialect_ref/d_shandong_m.wav'),
}

if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    wi.Aligner_Model = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    wi.wordvoice = WordVoice(model_dir='checkpoints/Fun-CosyVoice3-0.5B', llm_path=CKPT,
                             flow_path='checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt',
                             hyper_yaml_path='config/wordvoice.yaml')
    print('MODEL_READY', flush=True)
    for cond, ms in [('A', None), ('C', 600)]:
        cd = {} if ms is None else {'dur': {i: ms for i in range(len(TEXT))}}
        for ref_key, (ptext, pwav) in REFS.items():
            for seed in (1, 2, 3):
                torch.manual_seed(seed)
                name = f'{cond}_{ref_key}_s{seed}'
                print(f'\n##### {name} #####', flush=True)
                try:
                    wi.eval(ptext, pwav, TEXT, cd, f'{OUT_DIR}/{name}.wav', 'zh')
                except Exception as e:
                    print(f'!! {name} FAILED: {e}', flush=True)
    print('FIDELITY_ALL_DONE', flush=True)
