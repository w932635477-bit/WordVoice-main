# G0 方言门(迁移路线第一关,docs/design/wordvoice-migration-plan.md 预注册):
#   行 0/8/23 青岛话 G2P 拼音(wv_g0_py.json,moss-mlx-venv 产,与 MOSS #41 同款)喂 WordVoice
#   星爷 24k ref 自由生成(无 ctrl),vs MOSS e41_seg 同行 —— 身份公开耳裁关(可懂度/方言味/谁更正)
#   判据:可懂 ≥2/3 行 且 方言味认可 = 活;死 -> 汉字+引导词备选,再死 -> 方言回 MOSS
# 运行:cd models/WordVoice-main && .venv/bin/python wv_g0.py
import json
import shutil
import sys
from pathlib import Path

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')

import numpy as np
import torch

import wordvoice_infer as wi
from get_timestamp_mmsfa import MMSFA_Aligner
from cosyvoice.cli.cosyvoice import WordVoice

ROOT = Path('/Users/weilei/DialVox Studio')
OUT = ROOT / 'outputs'
TMP = Path('wv_tri_out')
TMP.mkdir(exist_ok=True)

PROMPT_TEXT = "哼还好我拼命的护住了脸，我英俊的相貌才得以保存。今晚要找机会向她来表白，看你个秋香对我动情不动情。"
PROMPT_SPEECH = str(ROOT / 'templates/星爷_12s参考_24k_mono.wav')


def main():
    py = json.load(open('wv_g0_py.json'))
    wi.Aligner_Model = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    wi.wordvoice = WordVoice(
        model_dir='checkpoints/Fun-CosyVoice3-0.5B',
        llm_path='checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt',
        flow_path='checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt',
        hyper_yaml_path='config/wordvoice.yaml',
    )
    for i, r in enumerate([0, 8, 23]):
        text = py[str(r)]['py']
        out = TMP / f'g0_L{r:02d}_py.wav'
        if out.exists():
            print(f"[skip] {out}")
        else:
            torch.manual_seed(4100 + i)
            np.random.seed(4100 + i)
            print(f"\n===== G0 行{r}: {py[str(r)]['han']} -> {text} =====")
            wi.eval(PROMPT_TEXT, PROMPT_SPEECH, text, {}, str(out), 'zh')
        shutil.copy(out, OUT / f'wv_g0_L{r:02d}_py.wav')
    print('\nG0 交付: outputs/wv_g0_L00/L08/L23_py.wav')
    print('MOSS 对照(已存在): outputs/e41_seg_00/08/23.wav')
    print('耳裁三问: ①可懂度(听得出是那句词吗) ②方言味(山东味有无) ③vs MOSS 版谁更正')


if __name__ == '__main__':
    main()
