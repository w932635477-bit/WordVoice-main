# G0b 备选两臂(migration-plan G0b 预注册:拼音版判死后,同日跑):
#   臂A(指令):汉字 tts_text + llm_prompt 尾巴方言指令(wordvoice_infer_dialect.py,仅改 llm_prompt 行)
#   臂B(IPA):tts_text=dialect_g2p 第二返回值(wv_g0b_ipa.json);声调记号被 normalize_text 剥,如实测
#   行 0/8/23,星爷 24k ref 自由生成;判据同 G0(可懂>=2/3 且方言味认可),机器粗筛时长窗 1.0-4.0s
# 运行:cd models/WordVoice-main && .venv/bin/python wv_g0b.py
import json
import shutil
import sys
from pathlib import Path

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')

import numpy as np
import torch

import wordvoice_infer as wi          # 臂B(IPA):走原版
import wordvoice_infer_dialect as wid  # 臂A(指令):走方言指令版
from get_timestamp_mmsfa import MMSFA_Aligner
from cosyvoice.cli.cosyvoice import WordVoice

ROOT = Path('/Users/weilei/DialVox Studio')
OUT = ROOT / 'outputs'
TMP = Path('wv_tri_out')
TMP.mkdir(exist_ok=True)

PROMPT_TEXT = "哼还好我拼命的护住了脸，我英俊的相貌才得以保存。今晚要找机会向她来表白，看你个秋香对我动情不动情。"
PROMPT_SPEECH = str(ROOT / 'templates/星爷_12s参考_24k_mono.wav')


def gen(mod, name, text, seed):
    out = TMP / name
    if out.exists():
        print(f"[skip] {name}")
        return
    torch.manual_seed(seed)
    np.random.seed(seed)
    mod.eval(PROMPT_TEXT, PROMPT_SPEECH, text, {}, str(out), 'zh')


def main():
    ipa = json.load(open('wv_g0b_ipa.json'))
    for mod in (wi, wid):
        mod.Aligner_Model = MMSFA_Aligner(model_path='checkpoints/mms_fa')
        mod.wordvoice = WordVoice(
            model_dir='checkpoints/Fun-CosyVoice3-0.5B',
            llm_path='checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt',
            flow_path='checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt',
            hyper_yaml_path='config/wordvoice.yaml',
        )
    for i, r in enumerate([0, 8, 23]):
        han = ipa[str(r)]['han']
        print(f"\n===== 行{r}: {han} =====")
        gen(wid, f'g0b_L{r:02d}_instr.wav', han, 4200 + i)            # 臂A 汉字+指令
        gen(wi, f'g0b_L{r:02d}_ipa.wav', ipa[str(r)]['ipa'], 4300 + i)  # 臂B IPA
    for r in [0, 8, 23]:
        shutil.copy(TMP / f'g0b_L{r:02d}_instr.wav', OUT / f'wv_g0b_L{r:02d}_instr.wav')
        shutil.copy(TMP / f'g0b_L{r:02d}_ipa.wav', OUT / f'wv_g0b_L{r:02d}_ipa.wav')
    print('\nG0b 交付: outputs/wv_g0b_L00/L08/L23_{instr,ipa}.wav(共6条)')


if __name__ == '__main__':
    main()
