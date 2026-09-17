# -*- coding: utf-8 -*-
"""dur 标签执行通道探针(2026-09-14):现役 epoch_2 引擎,显式 [dur:] 阶梯能否拉动字长。
裁定问题:拖腔语料微调前,先确认五维显式控制这条通道本身通不通。
条件:A 默认 / B 每字200ms / C 每字600ms(拖腔档) / D 每字1200ms(近35帧上限)。
双口径判定:模型自报 dur_list(token) + 实测音频总时长。"""
import os
import sys
import time

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')
import wordvoice_infer as wi  # noqa: E402
from cosyvoice.cli.cosyvoice import WordVoice  # noqa: E402
from get_timestamp_mmsfa import MMSFA_Aligner  # noqa: E402

CKPT = 'step2_ckpts/epoch_2_whole.pt'
MODEL_DIR = 'checkpoints/Fun-CosyVoice3-0.5B'
FM_PATH = 'checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt'
YAML_PATH = 'config/wordvoice.yaml'

PROMPT_TEXT = '伊阳一约，但听了既惭愧，又害怕，回到书斋灭了灯。水下的。'
PROMPT_WAV = 'demo/prompt_speech_zh.mp3'
TEXT = '武松打虎真好汉'
OUT_DIR = 'probe_out'

if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    wi.Aligner_Model = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    wi.wordvoice = WordVoice(model_dir=MODEL_DIR, llm_path=CKPT,
                             flow_path=FM_PATH, hyper_yaml_path=YAML_PATH)
    print(f'MODEL_READY {time.time() - t0:.0f}s', flush=True)

    for tag, ms in [('A_default', None), ('B_200ms', 200), ('C_600ms', 600), ('D_1200ms', 1200)]:
        cd = {} if ms is None else {'dur': {i: ms for i in range(len(TEXT))}}
        print(f'\n########## COND {tag} ##########', flush=True)
        try:
            wi.eval(PROMPT_TEXT, PROMPT_WAV, TEXT, cd, f'{OUT_DIR}/probe_{tag}.wav', 'zh')
        except Exception as e:
            print(f'!! COND {tag} FAILED: {e}', flush=True)
    print('PROBE_ALL_DONE', flush=True)
