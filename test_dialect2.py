# -*- coding: utf-8 -*-
"""底座方言能力测试·第二轮:Fun-CosyVoice3 底座(CosyVoice3LM)+ 原生 instruct2 通道。

第一轮(test_dialect.py)全普通话的根因:
  1. 加载的是 WordVoice 微调头(wordvoice_llm_zh.pt→WordVoiceLM),训练数据为标准普通话,
     从未见过方言指令,指令被无视;
  2. 指令拼在 prompt_text 尾部是野路子,不是原生 instruct 通道。

本轮改法:WordVoice(model_dir=...) 全默认 → 底座 llm.pt + cosyvoice3.yaml → CosyVoice3LM,
走 CosyVoice2.inference_instruct2(tts_text, instruct_text, prompt_wav):
  - instruct_text 占 prompt_text 位,格式按 151646 断言要求带 <|endofprompt|>;
  - frontend_instruct2 删除 llm_prompt_speech_token(指令替代音频上下文);
  - 音色仍来自 prompt_wav 的说话人 embedding。
"""
import sys
import os
import time
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')

from cosyvoice.cli.cosyvoice import WordVoice

PROMPT_SPEECH = 'demo/prompt_speech_zh.mp3'
TTS_TEXT = "今天天气真不错，咱们一起去赶集，顺便买点苹果和梨。"

# 官方格式(example.py:57):指令在前、<|endofprompt|> 结尾,不能加 assistant 前缀
INSTRUCTIONS = {
    'mandarin': '用标准普通话说这句话',
    'shandong': '用山东话说这句话',
    'cantonese': '用广东话说这句话',
    'sichuan': '用四川话说这句话',
}

OUT_DIR = 'out_dialect2'


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("加载底座模型(Fun-CosyVoice3-0.5B 全默认 = CosyVoice3LM)...")
    t0 = time.time()
    model = WordVoice(model_dir='checkpoints/Fun-CosyVoice3-0.5B')
    print(f"模型加载完毕,耗时 {time.time() - t0:.1f}s")

    for name, ins in INSTRUCTIONS.items():
        instruct_text = f'{ins}<|endofprompt|>'
        t2 = time.time()
        for j in model.inference_instruct2(TTS_TEXT, instruct_text, PROMPT_SPEECH):
            tts_speech = j['tts_speech']
        out = f'{OUT_DIR}/{name}.wav'
        torchaudio.save(out, tts_speech, model.sample_rate)
        print(f"[{name}] {ins} -> {out}  耗时 {time.time() - t2:.1f}s")

    print("全部完成。")


if __name__ == '__main__':
    main()
