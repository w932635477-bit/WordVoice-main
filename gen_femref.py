# -*- coding: utf-8 -*-
"""dvxfem 复刻音色合成自然语速山东话女声参考(d_shandong_f 替代,runbook §6.11 修法①)。
与判毒的 longanhuan_v3 预设不同源(复刻真人);与数来宝语料同音色,风格统一。
产物 dialect_ref/d_shandong_f2.wav,入册前必须过 ref_healthgate.py。
"""
import os
import sys
import wave

from dotenv import load_dotenv
import dashscope
from dashscope.audio.tts_v2 import SpeechSynthesizer, AudioFormat

sys.path.insert(0, '.')
from gen_seeds_api import fix_wav_header, check_wav  # noqa: E402

load_dotenv()
dashscope.api_key = os.environ['DASHSCOPE_API_KEY']

MODEL = 'cosyvoice-v3-flash'
VOICE = 'cosyvoice-v3-flash-dvxfem-76c2777b383e44f88edbf1fc6b4588e5'
INSTRUCTION = '请用地道的山东话自然说话，口音要浓，语速平稳，像平时聊天拉呱一样，不要快板节奏。'
TEXT = ('夜来俺上街赶了一趟集，买了一兜子苹果，还捎了俩周村烧饼。'
        '今儿个天儿不错，俺把被子拿出来晒了晒，晌午头再包顿饺子吃。')
OUT = 'dialect_ref/d_shandong_f2.wav'

if __name__ == '__main__':
    if os.path.exists(OUT):
        print(f'[skip] {OUT}')
    else:
        s = SpeechSynthesizer(model=MODEL, voice=VOICE, instruction=INSTRUCTION,
                              format=AudioFormat.WAV_24000HZ_MONO_16BIT)
        audio = s.call(TEXT)
        if audio is None:
            raise RuntimeError('合成失败')
        with open(OUT, 'wb') as f:
            f.write(audio)
        fix_wav_header(OUT)
        check_wav(OUT)
    with wave.open(OUT) as w:
        print(f'[ok] {OUT} {w.getnframes() / w.getframerate():.1f}s')
    print(f'转写: {TEXT}')
