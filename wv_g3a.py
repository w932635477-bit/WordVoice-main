# G3 前置:bnd 档位表(migration-plan G3 预注册:J6 只测了 b4 上限,补 b1/b2/b3)
#   行8「新生儿没有牙」最大句中气口=字2后(gap 0.17s),b1/b2/b3 单点 3 条
#   + def 基线(复用 g1_def.wav);MMS-FA 间隙=字3.start-字2.end,产档位表供 16 处配档
# 运行:cd models/WordVoice-main && .venv/bin/python wv_g3a.py 2>&1 | tee wv_g3a_run.log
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

TEXT = '新生儿没有牙'
GIDX = 2  # 气口前字(模板 gap 0.17s 最大句中)
GRADES = ['b1', 'b2', 'b3']


def main():
    wi.Aligner_Model = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    wi.wordvoice = WordVoice(
        model_dir='checkpoints/Fun-CosyVoice3-0.5B',
        llm_path='checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt',
        flow_path='checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt',
        hyper_yaml_path='config/wordvoice.yaml',
    )
    for i, g in enumerate(GRADES):
        out = TMP / f'g3_{g}.wav'
        if out.exists():
            print(f"[skip] {out}")
            continue
        torch.manual_seed(4500 + i)
        np.random.seed(4500 + i)
        print(f"===== 行8 气口@字{GIDX}后 bnd={g} ({i+1}/3) =====")
        wi.eval(PROMPT_TEXT, PROMPT_SPEECH, TEXT, {'bnd': {GIDX: g}}, str(out), 'zh')

    print('\n===== 档位表(MMS-FA 字间间隙)=====')
    for name in ['g1_def.wav'] + [f'g3_{g}.wav' for g in GRADES]:
        p = TMP / name
        words = wi.Aligner_Model.infer(str(p), ' '.join(TEXT), 'zh')
        assert ''.join(w['word'] for w in words) == TEXT, f"{name} 对齐失败"
        gap = (words[GIDX + 1]['start'] - words[GIDX]['end']) * 1000
        print(f"{name:12s}: 间隙 {gap:6.0f}ms")


if __name__ == '__main__':
    main()
