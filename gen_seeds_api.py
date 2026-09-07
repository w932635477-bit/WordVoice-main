# -*- coding: utf-8 -*-
"""线上方言种子生成(DashScope CosyVoice 商业 API)。

v2(2026-09-07 用户判听 v1 方言味不够浓,尤其东北话=普通话)改进:
  文本层下药——每方言用地道方言语汇文本(贼拉/巴适得板/得劲儿/美得很...),
  不再让模型用普通话文本念方言。transcript=方言文本,逐字对应。

用法:
  python gen_seeds_api.py            # 小批判听:东北女(浓文本)+东北女(浓文本+增强指令)
                                      #  + 山东女(浓文本)
  python gen_seeds_api.py --all      # 全量女声 9 方言 + 男声专用 3 音色

路线(官方文档口径):
  女声 8 种指令方言:cosyvoice-v3-flash + longanhuan_v3 + instruction「请用X话表达。」
  闽南话女声:专用音色 longanmin_v3(不支持指令,靠闽南化文本)
  男声专用:粤 longanyue_v3 / 东北 longlaotie_v3 / 陕 longshange_v3
  其余男声:enroll_male.py(复刻 voice_id + 增强指令)。
"""
import os
import sys
import json
import time
from dotenv import load_dotenv
import dashscope
from dashscope.audio.tts_v2 import SpeechSynthesizer, AudioFormat

load_dotenv()
dashscope.api_key = os.environ['DASHSCOPE_API_KEY']  # SDK 只认全局,不读环境变量

MODEL = 'cosyvoice-v3-flash'
VOICE_F = 'longanhuan_v3'  # 欢脱元气女,指令通道 8 种方言
OUT_DIR = 'out_api_seed'

# 每方言地道文本(v2 核心:方言味靠文本,不靠模型自觉)
DIALECT_TEXTS = {
    'yue':      '今日天气好好，我哋一齐去街市，买啲苹果同梨，顺便去逛下书店。',
    'dongbei':  '今儿个天儿贼拉好，咱俩一块儿去菜市场，整点儿苹果和梨，顺道再逛逛书店。',
    'shaanxi':  '今儿天气美得很，咱一搭去菜市场，买些苹果和梨，再顺带把书店逛一逛。',
    'shandong': '今儿个天气真好，咱去菜市场，买苹果跟梨，再顺便逛逛书店。',
    'sichuan':  '今天天气巴适得板，我们一起去菜市场，买点儿苹果跟梨儿，再顺便逛一哈书店。',
    'henan':    '今儿个天气真得劲儿，咱一块儿去菜市场，买点苹果跟梨，再顺道儿逛逛书店。',
    'hunan':    '今天天气蛮好滴，我们一起克菜市场，买点苹果和梨，再顺便逛下书店。',
    'anhui':    '今天天气真好滴很，我们一起去菜市场，买苹果跟梨，再顺便逛逛书店。',
    'minnan':   '今仔日天气真好，咱做伙去菜市场，买苹果佮梨，顺续去逛书店。',
}

FEMALE_INSTRUCT = ['yue', 'dongbei', 'shaanxi', 'shandong', 'sichuan', 'henan', 'hunan', 'anhui']
FEMALE_FIXED = [('minnan', 'longanmin_v3')]  # 闽南专用,无指令
MALE_FIXED = [('yue', 'longanyue_v3'), ('dongbei', 'longlaotie_v3'), ('shaanxi', 'longshange_v3')]
INSTRUCT_NAME = {
    'yue': '广东话', 'dongbei': '东北话', 'shaanxi': '陕西话', 'shandong': '山东话',
    'sichuan': '四川话', 'henan': '河南话', 'hunan': '湖南话', 'anhui': '安徽话',
}

# 小批判听:东北双策略对比 + 山东浓文本(东北=用户点名最不满意)
SMALL_BATCH = ['dongbei', 'shandong']


def fix_wav_header(path: str) -> None:
    """DashScope 流式返回的 wav 头大小字段是占位值(≈2^31),按实际文件大小修正。"""
    import struct
    size = os.path.getsize(path)
    with open(path, 'r+b') as f:
        f.seek(4)
        f.write(struct.pack('<I', size - 8))   # RIFF size
        f.seek(40)
        f.write(struct.pack('<I', size - 44))  # data size(标准 44 字节头)


def check_wav(path: str) -> None:
    """质检:时长 4-12s 且非静音(rms 达标),防止坏种子入注册表。"""
    import wave
    import numpy as np
    with wave.open(path) as w:
        dur = w.getnframes() / w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    assert 4 < dur < 12, f'时长异常 {dur:.1f}s'
    rms = np.sqrt(np.mean(data.astype(np.float64) ** 2))
    assert rms > 200, f'疑似静音 rms={rms:.0f}'


def synth(path: str, voice: str, instruction: str | None, text: str) -> None:
    """生成一条种子并写 wav。instruction=None 表示音色自带方言,不用指令。"""
    kwargs = {}
    if instruction:
        kwargs['instruction'] = instruction
    s = SpeechSynthesizer(
        model=MODEL,
        voice=voice,
        format=AudioFormat.WAV_24000HZ_MONO_16BIT,
        **kwargs,
    )
    audio = s.call(text)
    if audio is None:
        raise RuntimeError(f'合成失败(被拦或配额): {path}')
    with open(path, 'wb') as f:
        f.write(audio)
    fix_wav_header(path)
    check_wav(path)
    print(f'[ok] {path} {len(audio)/1024:.0f}KB')


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    if not os.environ.get('DASHSCOPE_API_KEY'):
        sys.exit('缺 DASHSCOPE_API_KEY(应来自 .env)')

    all_mode = '--all' in sys.argv
    tasks = []  # (out_path, voice, instruction, text)
    if all_mode:
        for code in FEMALE_INSTRUCT:
            tasks.append((f'{OUT_DIR}/api_{code}_f.wav', VOICE_F,
                          f'请用{INSTRUCT_NAME[code]}表达。', DIALECT_TEXTS[code]))
        for code, voice in FEMALE_FIXED + MALE_FIXED:
            g = 'f' if (code, voice) in FEMALE_FIXED else 'm'
            tasks.append((f'{OUT_DIR}/api_{code}_{g}.wav', voice, None, DIALECT_TEXTS[code]))
    else:
        t = DIALECT_TEXTS['dongbei']
        tasks.append((f'{OUT_DIR}/api_dongbei_f.wav', VOICE_F, '请用东北话表达。', t))
        tasks.append((f'{OUT_DIR}/api_shandong_f.wav', VOICE_F,
                      '请用山东话表达。', DIALECT_TEXTS['shandong']))

    for path, voice, instruction, text in tasks:
        if os.path.exists(path):
            print(f'[skip] {path} 已存在')
            continue
        t0 = time.time()
        synth(path, voice, instruction, text)
        print(f'     耗时 {time.time()-t0:.1f}s')

    log = {
        'model': MODEL,
        'voice_female_instruct': VOICE_F,
        'texts': DIALECT_TEXTS,
        'generated': [t[0] for t in tasks],
        'date': time.strftime('%Y-%m-%d %H:%M'),
    }
    with open(f'{OUT_DIR}/gen_log.json', 'w') as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    print('参数已记录 out_api_seed/gen_log.json')


if __name__ == '__main__':
    main()
