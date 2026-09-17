# G1 时长兑现校准(migration-plan G1 预注册,判据跑前写死):
#   行8「新生儿没有牙」目标字=字2「儿」+字4「有」× dur 单点七锚点 {200..1400}ms
#   + default 基线 1 条,共 15 条;MMS-FA 实测目标字时长拟合指令→实付曲线(wv_g1v.py 裁决)
# 运行:cd models/WordVoice-main && .venv/bin/python wv_g1.py 2>&1 | tee wv_g1_run.log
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
TMP = Path('wv_tri_out')
TMP.mkdir(exist_ok=True)

PROMPT_TEXT = "哼还好我拼命的护住了脸，我英俊的相貌才得以保存。今晚要找机会向她来表白，看你个秋香对我动情不动情。"
PROMPT_SPEECH = str(ROOT / 'templates/星爷_12s参考_24k_mono.wav')

TEXT = '新生儿没有牙'      # 行8,6字
TARGETS = [2, 4]            # 「儿」「有」
ANCHORS = [200, 400, 600, 800, 1000, 1200, 1400]


def gen(name, control, seed):
    out = TMP / name
    if out.exists():
        print(f"[skip] {name}")
        return
    torch.manual_seed(seed)
    np.random.seed(seed)
    wi.eval(PROMPT_TEXT, PROMPT_SPEECH, TEXT, control, str(out), 'zh')


def main():
    wi.Aligner_Model = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    wi.wordvoice = WordVoice(
        model_dir='checkpoints/Fun-CosyVoice3-0.5B',
        llm_path='checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt',
        flow_path='checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt',
        hyper_yaml_path='config/wordvoice.yaml',
    )
    gen('g1_def.wav', {}, 4399)
    k = 0
    for ci in TARGETS:
        for ms in ANCHORS:
            k += 1
            print(f"===== 字{ci}『{TEXT[ci]}』dur={ms}ms ({k}/14) =====")
            gen(f'g1_c{ci}_a{ms}.wav', {'dur': {ci: ms}}, 4400 + k)
    print('\nG1 生成完毕: wv_tri_out/g1_{def, c2_a*, c4_a*}.wav 共15条')


if __name__ == '__main__':
    main()
