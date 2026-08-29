# 实验 #14 ADR-3 兑现率曲线(2026-08-29):dur 注入→渲染打折函数测量
# 设计:同参考/同文本/同 seed=2026,唯一变量=末字「边」(idx12,句尾拖长位)注入 dur
#   六档:None(基线)/200/400/600/900/1400ms,其余字一律不注入(模型自由)
#   末字置于句尾 ⇒ 渲染时长可从「最后一个静音结束→音频末尾」的连续有声段直测,零假设,不经对齐器
# 预写验收:渲染随注入单调不降;盲听 1400 vs 200 长短可辨;兑现率=(渲染-基线)/(注入-基线)

import json
import sys
sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')

import torch

import wordvoice_infer as wi
from get_timestamp_mmsfa import MMSFA_Aligner
from cosyvoice.cli.cosyvoice import WordVoice

TTS_TEXT = "禀夫人小人本住在苏州的城边"  # 原文前 13 字,末字=边(行5末,原版人工切实测拖长 0.56s)
TARGET = 12
LEVELS = [None, 200, 400, 600, 900, 1400]

wi.Aligner_Model = MMSFA_Aligner(model_path='checkpoints/mms_fa')
wi.wordvoice = WordVoice(
    model_dir='checkpoints/Fun-CosyVoice3-0.5B',
    llm_path='checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt',
    flow_path='checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt',
    hyper_yaml_path='config/wordvoice.yaml',
)

prompt_text = "哼还好我拼命的护住了脸，我英俊的相貌才得以保存。今晚要找机会向她来表白，看你个秋香对我动情不动情。"
prompt_speech = '/Users/weilei/DialVox Studio/templates/星爷_12s参考_24k_mono.wav'

reports = {}
for lv in LEVELS:
    torch.manual_seed(2026)  # 每档同种子,采样条件对齐
    control = {'dur': {TARGET: lv}} if lv else {}
    out = f'exp14_边_{lv}.wav' if lv else 'exp14_边_基线.wav'
    print(f"\n===== 注入 {lv}ms → {out} =====", flush=True)
    wi.eval(prompt_text, prompt_speech, TTS_TEXT, control, out, 'zh')
    reports[str(lv)] = out

json.dump(reports, open('exp14_files.json', 'w'))
print('\n六档生成完毕:', reports)
