# 实验 #7 A/B 盲听材料生成(2026-08-29)
# A = 自由模式(模型自己规划韵律)
# B = 控制模式:"公园"两字 dur=900ms(正常约200ms,4倍+),且"去"后插 b4 大停顿
# 验收:盲听 5 次,>=4 次能指出哪版有拖长的字即过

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

prompt_text = "伊阳一约，但听了既惭愧，又害怕，回到书斋灭了灯。水下的。"
prompt_speech = 'demo/prompt_speech_zh.mp3'
tts_text = "今天天气真不错我们一起去公园散步吧"
lan = 'zh'

# A:自由版,零干预
wi.eval(prompt_text, prompt_speech, tts_text, {}, 'exp7_A.wav', lan)
# B:控制版,"公"(12)"园"(13)拖到 900ms,"去"(11)后 b4 停顿(>0.4s)
wi.eval(prompt_text, prompt_speech, tts_text,
        {'dur': {12: 900, 13: 900}, 'bnd': {11: 'b4'}}, 'exp7_B.wav', lan)
print("A/B 生成完毕")
