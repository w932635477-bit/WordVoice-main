# -*- coding: utf-8 -*-
"""instruct 指令通道复活测试:llm.rl.pt(RL版) vs llm.pt(fork训练版)。

假设:官方宣称 18+ 方言 instruct,本地 llm.pt 全普通话=fork 训练覆盖所致;
llm.rl.pt 是保住 instruct 能力的权重。用官方 example.py:57 格式实测。
判听:四川/山东/粤语三条,是方言还是普通话。
"""
import sys
import os
import time
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')

from cosyvoice.cli.cosyvoice import WordVoice

MODEL_DIR = 'checkpoints/Fun-CosyVoice3-0.5B'
REF = 'dialect_ref/zh_cn.wav'  # 参考只提供音色(婷婷)
TTS_TEXT = '收到好友从远方寄来的生日礼物,那份意外的惊喜与深深的感动让我热泪盈眶。'

TESTS = [
    ('RL_sichuan', '用四川话说这句话<|endofprompt|>'),
    ('RL_shandong', '用山东话说这句话<|endofprompt|>'),
    ('RL_cantonese', '用广东话说这句话<|endofprompt|>'),
]

OUT_DIR = 'out_dialect6'


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("加载 llm.rl.pt(RL版)...")
    t0 = time.time()
    model = WordVoice(model_dir=MODEL_DIR, llm_path=f'{MODEL_DIR}/llm.rl.pt')
    print(f"加载完毕 {time.time()-t0:.1f}s")

    for name, instruct in TESTS:
        t2 = time.time()
        for j in model.inference_instruct2(TTS_TEXT, instruct, REF):
            speech = j['tts_speech']
        out = f'{OUT_DIR}/{name}.wav'
        torchaudio.save(out, speech, model.sample_rate)
        print(f"[{name}] {speech.shape[1]/model.sample_rate:.1f}s -> {out}  耗时{time.time()-t2:.1f}s")

    print("完成,判听:是方言还是普通话。")


if __name__ == '__main__':
    main()
