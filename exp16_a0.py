# 实验 #16 A0(2026-08-29):ADR-5 路 A 零注入对照盲测
#   与 D2(#15)唯一变量:control 全空——target 五维(dur/bnd/ton/pit/eng)全 mask,模型完全自决
#   预写验收:总长 vs 原版 8.52s(D2=6.08);硬静音分布;耳朵三问(快慢/板眼/自然度)对比 D2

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
control = {}  # 零注入:什么控制都不给

print("A0 control_dict:空(零注入)")
wi.Aligner_Model = MMSFA_Aligner(model_path='checkpoints/mms_fa')
wi.wordvoice = WordVoice(
    model_dir='checkpoints/Fun-CosyVoice3-0.5B',
    llm_path='checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt',
    flow_path='checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt',
    hyper_yaml_path='config/wordvoice.yaml',
)

prompt_text = "哼还好我拼命的护住了脸，我英俊的相貌才得以保存。今晚要找机会向她来表白，看你个秋香对我动情不动情。"
prompt_speech = '/Users/weilei/DialVox Studio/templates/星爷_12s参考_24k_mono.wav'

wi.eval(prompt_text, prompt_speech, TTS_TEXT, control, 'exp16_A0.wav', 'zh')
print("A0 生成完毕")
