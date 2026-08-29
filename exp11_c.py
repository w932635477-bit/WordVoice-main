# 实验 #11 C 生成(2026-08-29):星爷原板眼逐字回灌
# 问题:把星爷本人念这 25 字的实测 dur/gap(星爷_tpl_std.json chars 45-69)全量灌进 control_dict,
#       输出板眼贴不贴原版?(对照 A = exp10_v2_A.wav 自由版,同参考同文本,单变量=只灌 dur+bnd)
# 预写验收:数字=注入落地+与原版逐字偏差;耳朵=播 原版段→A→C,盲听 5 次 ≥4 次判 C 贴原版
# 板眼数据来源:templates/星爷_tpl_std.json(MMS-FA 对星爷.wav 全量 71s 的逐字实测,程序化切片,不手抄)

import json
import sys
sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')

import wordvoice_infer as wi
from get_timestamp_mmsfa import MMSFA_Aligner
from cosyvoice.cli.cosyvoice import WordVoice

SEG = slice(45, 70)  # 星爷.txt 第 5-7 行 25 字,与 exp10 v2 tts_text 同段
TTS_TEXT = "禀夫人小人本住在苏州的城边家中有屋又有田生活乐无边"

tpl = json.load(open('/Users/weilei/DialVox Studio/templates/星爷_tpl_std.json'))['std']
texts = ''.join(tpl['texts'][SEG])
assert texts == TTS_TEXT, f"json 切片与 tts_text 不一致: {texts}"
durs = tpl['durs'][SEG]
gaps = tpl['gaps'][SEG]


def gap_to_bnd(g):
    # 与 wordvoice_infer.py 注释同口径: b0 连读, b1<=0.05, b2<=0.18, b3<=0.4, b4>0.4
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
    'dur': {i: int(round(d * 1000)) for i, d in enumerate(durs)},
    'bnd': {i: gap_to_bnd(g) for i, g in enumerate(gaps)},
}
print("回灌 control_dict:")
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

wi.eval(prompt_text, prompt_speech, TTS_TEXT, control, 'exp11_C.wav', 'zh')
print("C 生成完毕")
