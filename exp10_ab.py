# 实验 #10 A/B 生成(2026-08-29):星爷克隆 + 逐字控制二合一
# v1 tts_text = 中性句,用户耳朵裁决要求换星爷原词 → v2 改用参考段紧接的后文(第 5-7 行,25 字)
# 参考 = 星爷 12s(templates/星爷_12s参考_24k_mono.wav,全量音频前 12 秒,24kHz 单声道)
# 文稿 = 星爷.txt 第 1-4 行(45 字,末字「情」MMS-FA end=11.67s,吻合 12s 截段)
# A = 星爷参考 + 自由模式;B = "苏州"(8,9)dur=900ms × 2,"在"(7)后 b4(与 #7/#10v1 同构注入)
# 验收 = 耳朵判"像星爷" + 注入值出现在 generated_control_dict 且 token 求和与实测吻合

import sys
sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')

import wordvoice_infer as wi
from get_timestamp_mmsfa import MMSFA_Aligner
from cosyvoice.cli.cosyvoice import WordVoice

# 初始化 wordvoice_infer.eval 依赖的全局模型(原脚本在 __main__ 里初始化)
wi.Aligner_Model = MMSFA_Aligner(model_path='checkpoints/mms_fa')
wi.wordvoice = WordVoice(
    model_dir='checkpoints/Fun-CosyVoice3-0.5B',
    llm_path='checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt',
    flow_path='checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt',
    hyper_yaml_path='config/wordvoice.yaml',
)

prompt_text = "哼还好我拼命的护住了脸，我英俊的相貌才得以保存。今晚要找机会向她来表白，看你个秋香对我动情不动情。"
prompt_speech = '/Users/weilei/DialVox Studio/templates/星爷_12s参考_24k_mono.wav'
tts_text = "禀夫人小人本住在苏州的城边家中有屋又有田生活乐无边"
lan = 'zh'

# A:星爷参考 + 星爷原词 + 自由版,零干预
wi.eval(prompt_text, prompt_speech, tts_text, {}, 'exp10_v2_A.wav', lan)
# B:同 A,但"苏"(8)"州"(9)dur=900,"在"(7)后 b4(与 #7 同构:停顿字+紧随的二字词拖长)
wi.eval(prompt_text, prompt_speech, tts_text,
        {'dur': {8: 900, 9: 900}, 'bnd': {7: 'b4'}}, 'exp10_v2_B.wav', lan)
print("A/B 生成完毕")
