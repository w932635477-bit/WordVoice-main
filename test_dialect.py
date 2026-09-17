# -*- coding: utf-8 -*-
"""底座方言能力测试:同一句文本 × 4 种指令(普通话对照/山东/粤语/四川)。

用 WordVoice 推理管道(= 二期实际引擎形态),方言指令拼在 llm_prompt 里,
参照 wordvoice_infer_dialect.py 177-178 行的官方写法。
"""
import sys
import os
import re
import time
import torch
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')

from cosyvoice.cli.cosyvoice import WordVoice
from get_timestamp_mmsfa import MMSFA_Aligner
from get_dsp import extract_words_dsp
from zh_punc import chinese_text_normalization

boundary_class = ['b0', 'b1', 'b2', 'b3', 'b4']
tone_class = ['flat', 'rise', 'rrise', 'fall', 'ffall', 'peak', 'valley']

LAN = 'zh'
PROMPT_TEXT = "伊阳一约，但听了既惭愧，又害怕，回到书斋灭了灯。水下的。"
PROMPT_SPEECH = 'demo/prompt_speech_zh.mp3'
TTS_TEXT = "今天天气真不错，咱们一起去赶集，顺便买点苹果和梨。"

INSTRUCTIONS = {
    'mandarin': '请用标准普通话朗读这句话。',
    'shandong': '请用山东话的口音朗读这句话，像山东本地人说话一样。',
    'cantonese': '请用粤语朗读这句话，像广州本地人说话一样。',
    'sichuan': '请用四川话的口音朗读这句话，像四川本地人说话一样。',
}

OUT_DIR = 'out_dialect'


def normalize_text(text):
    text, _ = chinese_text_normalization(text)
    text = re.sub(r"[^\w\s]|_", ' ', text)
    text = re.sub(r'([一-鿿])', r' \1 ', text)
    return re.sub(r'\s+', ' ', text).strip()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print("加载模型(WordVoice base + Fun-CosyVoice3 底座 + MMSFA 对齐器)...")
    t0 = time.time()
    aligner = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    wordvoice = WordVoice(
        model_dir='checkpoints/Fun-CosyVoice3-0.5B',
        llm_path='checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt',
        flow_path='checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt',
        hyper_yaml_path='config/wordvoice.yaml',
    )
    print(f"模型加载完毕,耗时 {time.time() - t0:.1f}s")

    # ---- prompt 侧:对齐 + 五维 DSP,只算一次 ----
    prompt_words = normalize_text(PROMPT_TEXT)
    tts_words = normalize_text(TTS_TEXT)
    print("提取 prompt 对齐与声学特征...")
    t1 = time.time()
    prompt_align_words = aligner.infer(PROMPT_SPEECH, prompt_words, LAN)
    prompt_align_words = aligner.optimize(PROMPT_SPEECH, prompt_align_words)
    f0_list, eng_list, tone_list, bnd_list = extract_words_dsp(PROMPT_SPEECH, prompt_align_words)
    print(f"prompt 特征提取完毕,耗时 {time.time() - t1:.1f}s")

    word_list = [x["word"] for x in prompt_align_words]
    start_token_list, end_token_list, dur_list = [], [], []
    for i in range(len(word_list)):
        start = int(prompt_align_words[i]["start"] * 25 + 0.6)
        end = max(start + 1, int(prompt_align_words[i]["end"] * 25 + 0.6))
        start_token_list.append(start)
        end_token_list.append(end)
        dur_list.append(end - start)

    # 拼接 prompt + target,target 侧全部用 mask 值(让模型自适应)
    word_list = word_list + tts_words.split()
    n_total = len(word_list)
    n_prompt = len(prompt_align_words)
    dur_list = dur_list + [35] * (n_total - n_prompt)
    eng_list = eng_list + [1.1] * (n_total - len(eng_list))
    f0_list = f0_list + [1.1] * (n_total - len(f0_list))
    bnd_idx = [boundary_class.index(b) if b in boundary_class else 5 for b in bnd_list]
    tone_idx = [tone_class.index(t) if t in tone_class else 7 for t in tone_list]
    bnd_idx = bnd_idx + [5] * (n_total - len(bnd_idx))
    tone_idx = tone_idx + [7] * (n_total - len(tone_idx))

    eng_q = [max(min(int((x - 0.001) * 20), 20), 0) for x in eng_list]
    f0_q = [max(min(int((x + 0.999) * 10), 20), 0) for x in f0_list]

    # ---- 逐方言生成 ----
    for name, instruction in INSTRUCTIONS.items():
        llm_prompt = (f'You are a helpful assistant.<|endofprompt|>{PROMPT_TEXT}'
                      f'\n{instruction}')
        t2 = time.time()
        for j in wordvoice.wordvoice_inference(
                TTS_TEXT, llm_prompt, PROMPT_SPEECH,
                word_list, start_token_list, dur_list,
                bnd_idx, tone_idx, eng_q, f0_q, stream=False):
            tts_speech = j['tts_speech']
        out = f'{OUT_DIR}/{name}.wav'
        torchaudio.save(out, tts_speech, wordvoice.sample_rate)
        print(f"[{name}] {instruction} -> {out}  耗时 {time.time() - t2:.1f}s")

    print("全部完成。")


if __name__ == '__main__':
    main()
