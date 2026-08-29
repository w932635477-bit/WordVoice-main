# 实验 #15 D v2(2026-08-29):#13 D 的 bnd 修正版
#   变化(相对 D):bnd 不再把声学缝隙灌成停顿——只在三处真实气口注入(人2后 b4/州9后 b3/田19后 b3),
#   其余 22 字全 b0 连读;dur 仍用人工切全量(值全部 ≤560ms,在 #14 可用区或自然底,无害)
# 预写验收:人后 ≥0.3s 整段死静音;末字/边12/田渲染 ±30%;硬静音事件 ≤6;耳朵三问全像=V1 支柱过

import json
import sys
sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')

import torch
torch.manual_seed(2026)

import wordvoice_infer as wi
from get_timestamp_mmsfa import MMSFA_Aligner
from cosyvoice.cli.cosyvoice import WordVoice

TTS_TEXT = "禀夫人小人本住在苏州的城边家中有屋又有田生活乐无边"
BREATH_BND = {2: 'b4', 9: 'b3', 19: 'b3'}  # 三处真实气口(人工切:0.41/0.20/0.25s),其余全 b0

manual = json.load(open('/Users/weilei/DialVox Studio/templates/星爷_第5-7行_人工切.json'))
assert manual['text'] == TTS_TEXT

control = {
    'dur': {i: int(round(c['dur'] * 1000)) for i, c in enumerate(manual['chars'])},
    'bnd': {i: BREATH_BND.get(i, 'b0') for i in range(25)},
}
print("D2 control_dict(dur=人工切全量,bnd=三气口+连读):")
print(control)

wi.Aligner_Model = MMSFA_Aligner(model_path='checkpoints/mms_fa')
wi.wordvoice = WordVoice(
    model_dir='checkpoints/Fun-CosyVoice3-0.5B',
    llm_path='checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt',
    flow_path='checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt',
    hyper_yaml_path='config/wordvoice.yaml',
)

prompt_text = "哼还好我拼命的护住了脸，我英俊的相貌才得以保存。今晚要找机会向她来表白，看你个秋香对我动情不动情。"
prompt_speech = '/Users/weilei/DialVox Studio/templates/星爷_12s参考_24k_mono.wav'

wi.eval(prompt_text, prompt_speech, TTS_TEXT, control, 'exp15_D2.wav', 'zh')
print("D2 生成完毕")
