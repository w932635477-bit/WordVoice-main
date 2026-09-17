# -*- coding: utf-8 -*-
"""韵律/板眼可控性测试(粤语 zero-shot 渠道)。

问题:克隆只保口音,板眼(节奏)是模型自己打的还是文本能控?
三组对照:
  P1 数来宝式节奏文本(短句+对仗+标点密集)——文本节奏能否传导到语音
  P2 同内容普通陈述写法——与 P1 对照
  P3 数来宝式+[breath] 换气标记——官方细粒度标记是否生效(tokenizer.py#L248)
输出 out_dialect5/,判听:节奏感/停顿位置/口音保持。
"""
import sys
import os
import time
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')

from cosyvoice.cli.cosyvoice import WordVoice

C3 = 'You are a helpful assistant.<|endofprompt|>'
REF = 'dialect_ref/cantonese.wav'
PROMPT_TEXT = f'{C3}今天天气好好，我哋一齐去街市，买啲苹果同梨。'

TXT_KUAIBAN = ("打竹板，响连天，各位朋友听我言。"
               "今天天气真正好，咱们一起把集赶。"
               "苹果甜，梨儿脆，装满口袋往家背。")
TXT_PLAIN = "打竹板响连天，各位朋友听我言。今天天气真正好，咱们一起把集赶。苹果甜梨儿脆，装满口袋往家背。"
TXT_KUAIBAN_BREATH = ("打竹板，[breath]响连天，[breath]各位朋友听我言。"
                      "今天天气真正好，[breath]咱们一起把集赶。"
                      "苹果甜，[breath]梨儿脆，[breath]装满口袋往家背。")

TESTS = [
    ('P1_kuaiban_style',  TXT_KUAIBAN),
    ('P2_plain_style',    TXT_PLAIN),
    ('P3_kuaiban_breath', TXT_KUAIBAN_BREATH),
]

OUT_DIR = 'out_dialect5'


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("加载底座模型...")
    t0 = time.time()
    model = WordVoice(model_dir='checkpoints/Fun-CosyVoice3-0.5B')
    print(f"模型加载完毕,耗时 {time.time() - t0:.1f}s")

    for name, tts_text in TESTS:
        t2 = time.time()
        for j in model.inference_zero_shot(tts_text, PROMPT_TEXT, REF, text_frontend=False):
            tts_speech = j['tts_speech']
        out = f'{OUT_DIR}/{name}.wav'
        torchaudio.save(out, tts_speech, model.sample_rate)
        dur = tts_speech.shape[1] / model.sample_rate
        print(f"[{name}] 产出 {dur:.1f}s -> {out}  耗时 {time.time() - t2:.1f}s")

    print("全部完成。")


if __name__ == '__main__':
    main()
