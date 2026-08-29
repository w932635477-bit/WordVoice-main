# 实验 #17-R M0 复核(2026-08-29):Twyman 条款——「不像先疑参考格式」
# 预注册(跑前写死):
#   背景: M0 三问全负;源码查明 Audio-Tokenizer-v2=48k 输入且强制重采样
#         (moss_audio_tokenizer.py L842-844),24k 参考被上采样进 tokenizer 时 12-24kHz 频段是空的。
#   H0(参考格式是混淆变量): 原生 48k 参考(未降频)下,M0 克隆更像星爷
#   唯一变量: 参考版本——星爷_12s参考_48k_mono.wav(原版前 12s 直截)vs 24k 版(同段降频)
#   固定: 同文本/同 seed=2026/同 max_tokens=400/零控制
#   验收: 耳朵盲听 M0-R vs A0 一问定生死(更像星爷?);护栏照抄(总长/硬静音)只当尺
#   判决: 仍不如 A0 → 参考格式排除,C 路正式关闭转 B;明显改善 → C 路复活补全三问
# 运行:models/moss-mlx-venv/bin/python models/exp17_m0r.py

import time

import mlx.core as mx
from mlx_audio.audio_io import write as audio_write
from mlx_audio.tts import load

TEXT = "禀夫人小人本住在苏州的城边家中有屋又有田生活乐无边"
REF = "/Users/weilei/DialVox Studio/templates/星爷_12s参考_48k_mono.wav"
OUT = "/Users/weilei/DialVox Studio/outputs/"

model = load("OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5", lazy=True)
mx.random.seed(2026)
t0 = time.time()
result = next(model.generate(text=TEXT, ref_audio=REF, max_tokens=400))
path = f"{OUT}exp17_M0R_48kref.wav"
audio_write(path, result.audio, result.sample_rate)
print(f"M0-R(48k 参考,seed=2026)生成耗时 {time.time() - t0:.0f}s -> {path}")
