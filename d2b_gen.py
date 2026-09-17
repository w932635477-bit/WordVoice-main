# D2 臂B:WordVoice <strong> 标签版 vs 同seed无标签对照(预注册 round3 §臂B)
#   tts_text 标签版='新生儿<strong>儿</strong>没<strong>有</strong>牙'(包字2/字4),对照='新生儿没有牙'
#   关键坑规避(agent2):wordvoice_infer.py:55 把尖括号换空格 -> tts_words 混 'strong' 假字
#   -> monkey-patch wi.normalize_text 过滤 'strong'(不改 wordvoice_infer.py 本体);prompt侧无标签零影响
#   J 系口径(wv_g0.py 同款):星爷 24k ref + 完整转写 PROMPT_TEXT + torch/np 双seed每版前调
# 运行:cd models/WordVoice-main && .venv/bin/python d2b_gen.py 2>&1 | tee d2b_gen.log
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

PROMPT_TEXT = "哼还好我拼命的护住了脸，我英俊的相貌才得以保存。今晚要找机会向她来表白，看你个秋香对我动情不动情。"
PROMPT_SPEECH = str(ROOT / 'templates/星爷_12s参考_24k_mono.wav')
SEED = 4700
# 标签写法勘误(2026-09-02 实跑发现):计划原文「新生儿<strong>儿</strong>…」把字2「儿」重复了一遍
# -> normalize 后 7 字(儿×2),模型真生成 7 字语音(坏样本,已删)。正确=六字内联包裹,字2/4 索引不变。
PAIRS = [
    ('d2b_label', '新生<strong>儿</strong>没<strong>有</strong>牙'),
    ('d2b_nolabel', '新生儿没有牙'),
]

# --- 假字过滤 patch:eval 内部 line 81/123 都走 wi.normalize_text,patch 后 tts_words/word_list 干净 ---
_orig_norm = wi.normalize_text


def norm_no_strong(text, lan='zh'):
    t, d = _orig_norm(text, lan)
    if lan == 'zh':
        t = ' '.join(w for w in t.split() if w != 'strong')
    return t, d


wi.normalize_text = norm_no_strong


def main():
    wi.Aligner_Model = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    wi.wordvoice = WordVoice(
        model_dir='checkpoints/Fun-CosyVoice3-0.5B',
        llm_path='checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt',
        flow_path='checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt',
        hyper_yaml_path='config/wordvoice.yaml',
    )
    for tag, text in PAIRS:
        p = OUT / f'{tag}.wav'
        if p.exists():
            print(f"[skip] {p}")
            continue
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        print(f"\n===== {tag}: {text} (seed={SEED}) =====")
        wi.eval(PROMPT_TEXT, PROMPT_SPEECH, text, {}, str(p), 'zh')
    print('\n臂B 交付: outputs/d2b_label.wav / d2b_nolabel.wav')


if __name__ == '__main__':
    main()
