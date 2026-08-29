# 实验 #17 M0(2026-08-29):ADR-7 路 C 第一步——MOSS-TTS-Local-Transformer-v1.5 克隆对照 A0
# 预注册验收(trustworthy-experiments 框架,跑前写死):
#   H1: MOSS 克隆零控制,像+自然度 ≥ WordVoice A0(#16),硬静音分布相当或更好
#   OEC(主裁决): 耳朵三问盲听(A0/M0 顺序打乱):更像星爷?板眼更像?自然度更好?
#   护栏(程序化取数,只当尺): 总长 vs 原版 8.52s(A0=6.76);silencedetect 硬静音处数(A0=18)
#   唯一变量: 引擎(同参考 12s/同目标文本/零控制——不灌 tokens 不灌 pause)
#   抗随机: 2 seeds(mx.random.seed 2026/7),耳听选代表
#   Twyman 预防针: 总长>10s 先疑生成异常不算好消息;不像先疑参考格式(24k mono 输入)
#   止损(ADR-7): 克隆不像或自然度差 → C 路关闭,集中 B 路
# 运行:models/moss-mlx-venv/bin/python models/exp17_m0.py

import time

import mlx.core as mx
from mlx_audio.audio_io import write as audio_write
from mlx_audio.tts import load

TEXT = "禀夫人小人本住在苏州的城边家中有屋又有田生活乐无边"
REF = "/Users/weilei/DialVox Studio/templates/星爷_12s参考_24k_mono.wav"
OUT = "/Users/weilei/DialVox Studio/outputs/"

print("加载 MOSS-TTS-Local-Transformer-v1.5(4B,首次下载约 8-10GB)...")
model = load("OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5", lazy=True)
print("模型就绪,开始生成")

for seed in (2026, 7):
    mx.random.seed(seed)
    t0 = time.time()
    result = next(model.generate(text=TEXT, ref_audio=REF, max_tokens=400))
    path = f"{OUT}exp17_M0_seed{seed}.wav"
    audio_write(path, result.audio, result.sample_rate)
    print(f"seed={seed} 生成耗时 {time.time() - t0:.0f}s -> {path}")

print("M0 生成完毕")
