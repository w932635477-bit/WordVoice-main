# -*- coding: utf-8 -*-
"""男声缺口方言复刻链路(补 6 种:山东/四川/河南/湖南/安徽/闽南)。

系统音色表定案:v3-flash 男声全部 Instruct:不支持,方言指令仅 longanhuan_v3(女)。
唯一路 = 复刻:合成 10-20s 男声源 → 上传公网 → create_voice → 轮询 OK → 指令切方言。

用法:
  python enroll_male.py                    # 全链:源→上传→复刻→山东话男声 1 条
  python enroll_male.py --voice_id XXX     # 跳过复刻,只测合成(voice_id 已创建时)
"""
import os
import sys
import json
import time
import subprocess
from dotenv import load_dotenv
import dashscope
from dashscope.audio.tts_v2 import SpeechSynthesizer, AudioFormat, VoiceEnrollmentService

from gen_seeds_api import fix_wav_header, check_wav

load_dotenv()
dashscope.api_key = os.environ['DASHSCOPE_API_KEY']

MODEL = 'cosyvoice-v3-flash'
SRC_VOICE = 'longsanshu_v3'  # 沉稳质感男 25-45(音色表确认存在)
# 约 45 字 → 13s 左右,落在复刻要求的 10-20s
SRC_TEXT = '今天天气真好，我们一起去菜市场，买了苹果和梨，还顺便逛了逛书店。回来的路上碰到老邻居，聊了几句家常。'
SRC_WAV = 'out_api_seed/enroll_src_m.wav'
OUT_DIR = 'out_api_seed'
PREFIX = 'dvxmale'
STATE_FILE = 'out_api_seed/enroll_state.json'

# 复刻补的 6 种方言(男声专用音色覆盖不了的);指令自由格式,可用增强版
ENROLL_DIALECTS = ['shandong', 'sichuan', 'henan', 'hunan', 'anhui', 'minnan']
ENROLL_NAME = {'shandong': '山东话', 'sichuan': '四川话', 'henan': '河南话',
               'hunan': '湖南话', 'anhui': '安徽话', 'minnan': '闽南话'}
from gen_seeds_api import DIALECT_TEXTS, fix_wav_header, check_wav  # noqa: E402


def synth_source() -> None:
    if os.path.exists(SRC_WAV):
        print(f'[skip] {SRC_WAV} 已存在')
        return
    s = SpeechSynthesizer(model=MODEL, voice=SRC_VOICE, format=AudioFormat.WAV_24000HZ_MONO_16BIT)
    audio = s.call(SRC_TEXT)
    if audio is None:
        raise RuntimeError('复刻源合成失败')
    with open(SRC_WAV, 'wb') as f:
        f.write(audio)
    fix_wav_header(SRC_WAV)
    import wave
    with wave.open(SRC_WAV) as w:
        dur = w.getnframes() / w.getframerate()
    print(f'[ok] 复刻源 {dur:.1f}s -> {SRC_WAV}')
    assert 10 <= dur <= 20, f'源时长 {dur:.1f}s 不在复刻要求 10-20s'


def upload_public_url(path: str) -> str:
    """传 litterbox(catbox 临时版,保留 1h,直链无跳转)。tmpfiles.org /dl/ 已 302,阿里云拉不动。"""
    r = subprocess.run(
        ['curl', '-s', '-F', 'reqtype=fileupload', '-F', 'time=1h',
         '-F', f'fileToUpload=@{path}', 'https://litterbox.catbox.moe/resources/internals/api.php'],
        capture_output=True, text=True, timeout=180,
    )
    url = r.stdout.strip()
    assert url.startswith('https://'), f'上传失败: {r.stdout[:200]}'
    return url


def enroll() -> str:
    svc = VoiceEnrollmentService()
    url = upload_public_url(SRC_WAV)
    print(f'[ok] 公网 URL {url}')
    voice_id = svc.create_voice(target_model=MODEL, prefix=PREFIX, url=url)
    print(f'[ok] voice_id={voice_id},轮询状态...')
    for i in range(30):
        out = svc.query_voice(voice_id)
        print(f'  [{i}] {out}')
        status = out.get('status') if isinstance(out, dict) else None
        if status == 'OK':
            with open(STATE_FILE, 'w') as f:
                json.dump({'voice_id': voice_id, 'source_voice': SRC_VOICE, 'url': url,
                           'time': time.strftime('%Y-%m-%d %H:%M')}, f, ensure_ascii=False, indent=2)
            return voice_id
        if status not in (None, 'PENDING', 'RUNNING', 'DEPLOYING'):
            raise RuntimeError(f'复刻失败 status={status}')
        time.sleep(3)
    raise RuntimeError('轮询超时')


def synth_dialect(voice_id: str, code: str) -> None:
    """复刻音色+地道文本+增强指令(复刻无格式限制)生成一条男声种子。"""
    out = f'{OUT_DIR}/api_{code}_m.wav'
    if os.path.exists(out):
        print(f'[skip] {out} 已存在')
        return
    s = SpeechSynthesizer(model=MODEL, voice=voice_id,
                          instruction=f'请用地道的{ENROLL_NAME[code]}表达，口音要浓。',
                          format=AudioFormat.WAV_24000HZ_MONO_16BIT)
    audio = s.call(DIALECT_TEXTS[code])
    if audio is None:
        raise RuntimeError(f'{code} 男声合成失败')
    with open(out, 'wb') as f:
        f.write(audio)
    fix_wav_header(out)
    check_wav(out)
    print(f'[ok] {out} {ENROLL_NAME[code]}')


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    if '--voice_id' in sys.argv:
        voice_id = sys.argv[sys.argv.index('--voice_id') + 1]
    elif os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            voice_id = json.load(f)['voice_id']
        print(f'[skip] 复用已有 voice_id={voice_id}')
    else:
        synth_source()
        voice_id = enroll()
    codes = ENROLL_DIALECTS if '--all' in sys.argv else ['shandong']  # 先小批山东判听
    for code in codes:
        synth_dialect(voice_id, code)


if __name__ == '__main__':
    main()
