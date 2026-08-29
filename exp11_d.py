# 实验 #11 重跑 D 版(2026-08-29):与 C 同参考/同文本/同引擎,唯一变量 = 板眼数据源
#   C 数据源 = tpl_std.json(MMS-FA 全量模式,#12 已证:正常字 dur 膨胀 1.5-2 倍、gap 全 0、行末值错)
#   D 数据源 = 星爷_第5-7行_人工切.json(包络图人工切,#12 耳检 5/5)
# 预写验收(#11 重跑,跑前定死):
#   数字层(校准过的尺):字2「人」后硬静音 ≥0.3s(注入 b4);三处行末拖长(12边/19田/24边)有能量尾非瞬断
#   耳朵终审:播 原版→D,三问:气口/拖长/快慢 各自像不像原版;三问全像=板眼回灌成立;
#             仍不对=渲染层兑现问题坐实,转 ADR-3 兑现率实验(不再换数据)
# 局限:flow 采样随机,C 当年无种子不可精确复现;D 固定 seed=2026 保证自身可复现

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

manual = json.load(open('/Users/weilei/DialVox Studio/templates/星爷_第5-7行_人工切.json'))
assert manual['text'] == TTS_TEXT, "人工切 json 与 tts_text 不一致"
chars = manual['chars']


def gap_to_bnd(g):
    # 与 wordvoice_infer.py 注释同口径: b0 连读, b1<=0.05, b2<=0.18, b3<=0.4, b4>0.4
    if g is None:
        return 'b3'  # 末字后无下字,bnd 无效果,与 C 同值保持对称
    if g <= 0.001:
        return 'b0'
    if g <= 0.05:
        return 'b1'
    if g <= 0.18:
        return 'b2'
    if g <= 0.4:
        return 'b3'
    return 'b4'


control = {
    'dur': {i: int(round(c['dur'] * 1000)) for i, c in enumerate(chars)},
    'bnd': {i: gap_to_bnd(c['gap_next']) for i, c in enumerate(chars)},
}
print("回灌 control_dict(数据源=人工切真值):")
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

wi.eval(prompt_text, prompt_speech, TTS_TEXT, control, 'exp11_D.wav', 'zh')
print("D 生成完毕")
