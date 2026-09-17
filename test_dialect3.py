# -*- coding: utf-8 -*-
"""底座方言能力测试·第三轮:zero-shot 克隆通道。

前两轮结论:instruct 文字指令通道对 0.5B 开源底座无效(两轮判听全普通话)。
本轮改测 zero-shot:给一段方言参考音频(macOS Sinji 粤话合成,独立于 CosyVoice),
看模型能否把方言口音克隆到新句子上。README 宣称方言覆盖 + zero-shot 克隆,
如果这条通道也不带方言,则 0.5B 的方言宣称全盘不可信。

两个条件:
  A. yutext:  粤语参考 + 粤语文本(标准 zero-shot 用法,验证克隆上限)
  B. zhtext:  粤语参考 + 普通话文本(项目目标场景:普通话文字→方言语音)
"""
import sys
import os
import time
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')

from cosyvoice.cli.cosyvoice import WordVoice

CANT_REF = 'dialect_ref/cantonese.wav'
# CosyVoice3 zero-shot 的 prompt_text 必须带 assistant 前缀(example.py:79),
# 否则触发 151646 断言;CosyVoice2 的裸写法(19 行)在这个底座上跑不了
CANT_TEXT_PLAIN = "今天天气好好，我哋一齐去街市，买啲苹果同梨。"   # 与参考音频内容一致
CANT_TEXT = f'You are a helpful assistant.<|endofprompt|>{CANT_TEXT_PLAIN}'
ZH_TEXT = "今天天气真不错，咱们一起去赶集，顺便买点苹果和梨。"

TESTS = {
    'A_cantonese_zs_yutext': CANT_TEXT,   # 粤语文本
    'B_cantonese_zs_zhtext': ZH_TEXT,     # 普通话文本
}

OUT_DIR = 'out_dialect3'


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("加载底座模型(Fun-CosyVoice3-0.5B 全默认)...")
    t0 = time.time()
    model = WordVoice(model_dir='checkpoints/Fun-CosyVoice3-0.5B')
    print(f"模型加载完毕,耗时 {time.time() - t0:.1f}s")

    for name, tts_text in TESTS.items():
        t2 = time.time()
        # text_frontend=False:绕过 fork 里 text_normalize(split=False) 返回列表的 bug
        for j in model.inference_zero_shot(tts_text, CANT_TEXT, CANT_REF, text_frontend=False):
            tts_speech = j['tts_speech']
        out = f'{OUT_DIR}/{name}.wav'
        torchaudio.save(out, tts_speech, model.sample_rate)
        print(f"[{name}] 文本「{tts_text[:12]}...」 -> {out}  耗时 {time.time() - t2:.1f}s")

    print("全部完成。")


if __name__ == '__main__':
    main()
