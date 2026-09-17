# -*- coding: utf-8 -*-
"""板眼写法探针 v3(2026-09-14):按真实快书分布拖关键字符(非均匀全拖),方言参考声。
v2 结论:均匀全拖600ms→末字token流崩(64%);本实验验「选择性拖腔」是否双全(字准+拖腔)。
模式:R1 只拖末字汉600ms;R2 真400+汉600(双拖,韵脚位)。种子×3。"""
import os
import sys

import torch

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')
import wordvoice_infer as wi  # noqa: E402
from cosyvoice.cli.cosyvoice import WordVoice  # noqa: E402
from get_timestamp_mmsfa import MMSFA_Aligner  # noqa: E402

TEXT = '武松打虎真好汉'
PTEXT = '今儿个天气真好，咱去菜市场，买苹果跟梨，再顺便逛逛书店。'
PWAV = 'dialect_ref/d_shandong_m.wav'
OUT_DIR = 'probe_out/realistic'

PATTERNS = {
    'R1_只拖末字': {6: 600},
    'R2_双拖': {4: 400, 6: 600},
}

if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    wi.Aligner_Model = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    wi.wordvoice = WordVoice(model_dir='checkpoints/Fun-CosyVoice3-0.5B',
                             llm_path='step2_ckpts/epoch_2_whole.pt',
                             flow_path='checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt',
                             hyper_yaml_path='config/wordvoice.yaml')
    print('MODEL_READY', flush=True)
    for tag, dur_map in PATTERNS.items():
        for seed in (1, 2, 3):
            torch.manual_seed(seed)
            name = f'{tag}_s{seed}'
            print(f'\n##### {name} #####', flush=True)
            try:
                wi.eval(PTEXT, PWAV, TEXT, {'dur': dur_map}, f'{OUT_DIR}/{name}.wav', 'zh')
            except Exception as e:
                print(f'!! {name} FAILED: {e}', flush=True)
    print('REALISTIC_ALL_DONE', flush=True)
