# -*- coding: utf-8 -*-
"""18 条方言种子在 WordVoice(Fun-CosyVoice3-0.5B zero-shot)中的可用性验证。

每条种子:inference_zero_shot(统一快板词一句, prompt=C3+transcript, ref=种子wav)
检查:不报错 / 产出非静音 / 时长合理。输出 out_seedcheck/ 供抽判口音。
"""
import sys
import os
import json
import time
import numpy as np
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')

from cosyvoice.cli.cosyvoice import WordVoice

C3 = 'You are a helpful assistant.<|endofprompt|>'
GEN_TEXT = '今天天气真正好，咱们一起把集赶。'  # 快板词一句,贴近最终用例
OUT_DIR = 'out_seedcheck'


def main():
    with open('dialect_ref/registry.json') as f:
        reg = {k: v for k, v in json.load(f).items() if k.startswith('d_')}
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f'加载 WordVoice... ({len(reg)} 条待验)')
    t0 = time.time()
    model = WordVoice(model_dir='checkpoints/Fun-CosyVoice3-0.5B')
    print(f'模型加载 {time.time()-t0:.1f}s')

    results = []
    for key, entry in reg.items():
        t = time.time()
        try:
            prompt_text = f"{C3}{entry['transcript']}"
            speech = None
            for j in model.inference_zero_shot(GEN_TEXT, prompt_text, entry['wav'], text_frontend=False):
                speech = j['tts_speech']
            if speech is None:
                raise RuntimeError('无产出')
            y = speech.squeeze().numpy()
            rms = float(np.sqrt(np.mean(y ** 2)))
            dur = len(y) / model.sample_rate
            ok = rms > 0.005 and 1 < dur < 10
            out = f'{OUT_DIR}/{key}.wav'
            torchaudio.save(out, speech, model.sample_rate)
            results.append((key, ok, f'{dur:.1f}s rms={rms:.3f}'))
            print(f"{'PASS' if ok else 'FAIL'} {key:16s} {dur:.1f}s rms={rms:.3f}  耗时{time.time()-t:.0f}s")
        except Exception as e:
            results.append((key, False, str(e)[:80]))
            print(f'FAIL {key:16s} {str(e)[:120]}')

    bad = [k for k, ok, _ in results if not ok]
    print(f'--- 小结: {len(results)-len(bad)}/{len(results)} 可用' + (f', 失败: {bad}' if bad else ' ---'))


if __name__ == '__main__':
    main()
