# -*- coding: utf-8 -*-
"""阶段2 正式语料扩量产线(2026-09-12,训练文档 §三 阶段2 Step 2 go)。
与 gen_shulaibao.py(24 条样本,单一事实源凭证,勿动)同款合成参数:
  百炼 cosyvoice-v3-flash + 复刻音色 dvxmale/dvxfem + 山东+快板节奏 instruction。
差异:语料外置 corpus_shulaibao_v2.jsonl(key/gender/txt),输出 shulaibao_full/ 目录。
用法: .venv/bin/python gen_shulaibao_v2.py [N]   # N=只合成前 N 条(冒烟/分批),缺省全量
幂等:已存在的 wav 自动 skip;失败条自动重试 3 次(百炼偶发限流)。
"""
import json
import os
import sys
import time
import wave

from dotenv import load_dotenv
import dashscope
from dashscope.audio.tts_v2 import SpeechSynthesizer, AudioFormat

sys.path.insert(0, '.')
from gen_seeds_api import fix_wav_header, check_wav  # noqa: E402

load_dotenv()
dashscope.api_key = os.environ['DASHSCOPE_API_KEY']

MODEL = 'cosyvoice-v3-flash'
INSTRUCTION = '请用地道的山东话表达，口音要浓，节奏要快，像说数来宝快板一样干脆利落。'
VOICES = {'m': 'cosyvoice-v3-flash-dvxmale-cfbee2459c7b4bdaab1553bf747e7314',
          'f': 'cosyvoice-v3-flash-dvxfem-76c2777b383e44f88edbf1fc6b4588e5'}
CORPUS_FILE = 'corpus_shulaibao_v2.jsonl'
OUT_ROOT = '../WordVoice-5A-Pipeline/shulaibao_full'


def synth(key: str, voice: str, text: str) -> str:
    wav_dir = f'{OUT_ROOT}/audio_files'
    out = f'{wav_dir}/{key}.wav'
    if os.path.exists(out):
        print(f'[skip] {out}', flush=True)
        return out
    for attempt in range(3):
        try:
            s = SpeechSynthesizer(model=MODEL, voice=voice, instruction=INSTRUCTION,
                                  format=AudioFormat.WAV_24000HZ_MONO_16BIT)
            audio = s.call(text)
            if audio is None:
                raise RuntimeError('audio is None')
            break
        except Exception as e:  # noqa: BLE001 百炼偶发限流/网络抖动,退避重试
            if attempt == 2:
                raise RuntimeError(f'{key} 合成失败(3次): {e}') from e
            wait = 5 * (attempt + 1)
            print(f'[retry{attempt + 1}] {key} {e} 等{wait}s', flush=True)
            time.sleep(wait)
    with open(out, 'wb') as f:
        f.write(audio)
    fix_wav_header(out)
    check_wav(out)
    with wave.open(out) as w:
        dur = w.getnframes() / w.getframerate()
    print(f'[ok] {key} {dur:.1f}s', flush=True)
    return out


def main() -> None:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    with open(CORPUS_FILE, encoding='utf-8') as f:
        corpus = [json.loads(l) for l in f if l.strip()]
    if limit:
        corpus = corpus[:limit]
    os.makedirs(f'{OUT_ROOT}/audio_files', exist_ok=True)
    os.makedirs(f'{OUT_ROOT}/json_files', exist_ok=True)
    lines = []
    total_dur = 0.0
    for row in corpus:
        synth(row['key'], VOICES[row['gender']], row['txt'])
        with wave.open(f'{OUT_ROOT}/audio_files/{row["key"]}.wav') as w:
            total_dur += w.getnframes() / w.getframerate()
        lines.append(json.dumps({'key': row['key'], 'audio': f'{row["key"]}.wav', 'txt': row['txt']},
                                ensure_ascii=False))
    out_jsonl = f'{OUT_ROOT}/json_files/shulaibao_full.jsonl'
    with open(out_jsonl, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'[ok] {len(lines)} 条 {total_dur / 60:.1f}min -> {out_jsonl}', flush=True)


if __name__ == '__main__':
    main()
