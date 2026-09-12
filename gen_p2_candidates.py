# -*- coding: utf-8 -*-
"""P2 候选生成(9-12 用户指令:bb_18 人耳判死普通话后,筛非 longanhuan 合成女声过健康门)。
官方音色表定案(2026-09-12,help.aliyun.com/zh/model-studio/cosyvoice-voice-list):
  v3-flash 女声系统音色全部 Instruct 不支持(首跑 428 真因),唯一支持方言指令的 longanhuan_v3=毒家族(E7/E8);
  复刻音色支持任意自然语言指令 → 女声唯一路=复刻(enroll_male.py 同款管线,源换女声)。
  E8-C 已证嵌入无罪、毒在 token;复刻音色重新生成 token,分布与 longanhuan 不同,能否过门由 ref_healthgate.py 裁决。
文本=d_shandong_f 同句(过门后可直接替 registry 条目,transcript 零改动)。
输出: probe_out/p2_shandong_<tag>.wav + out_api_seed/p2_state_<tag>.json(voice_id 入 registry api 段用)。
用法: .venv/bin/python gen_p2_candidates.py   (各步幂等,已存在即跳过)
"""
import json
import os
import sys
import time

from dotenv import load_dotenv
import dashscope
from dashscope.audio.tts_v2 import SpeechSynthesizer, AudioFormat, VoiceEnrollmentService

sys.path.insert(0, '.')
from gen_seeds_api import fix_wav_header, check_wav  # noqa: E402
from enroll_male import upload_public_url, SRC_TEXT  # noqa: E402(复用男声同款 45 字源文本/上传器)

load_dotenv()
dashscope.api_key = os.environ['DASHSCOPE_API_KEY']

MODEL = 'cosyvoice-v3-flash'
TEXT = '今儿个天气真好，咱去菜市场，买苹果跟梨，再顺便逛逛书店。'   # d_shandong_f 同句
INSTRUCTION = '请用地道的山东话表达，口音要浓。'   # gen_baseline B 臂增强文案(复刻音色无格式限制)
PREFIX = 'dvxfem'
# 候选源音色:非 longanhuan 家族女声;音色表全不支持 Instruct → 纯合成不带指令
SPECS = [('wan', 'longwan_v3', '细腻柔声女'), ('chun', 'longxiaochun_v3', '知性积极女'),
         ('hua', 'longhua_v3', '元气甜美女')]


def synth_source(tag: str, voice: str) -> str:
    out = f'out_api_seed/p2_src_{tag}.wav'
    if os.path.exists(out):
        print(f'[skip] {out} 已存在', flush=True)
        return out
    s = SpeechSynthesizer(model=MODEL, voice=voice, format=AudioFormat.WAV_24000HZ_MONO_16BIT)
    audio = s.call(SRC_TEXT)   # 源不带指令:这些音色 Instruct 不支持
    if audio is None:
        raise RuntimeError(f'源合成失败 {voice}')
    with open(out, 'wb') as f:
        f.write(audio)
    fix_wav_header(out)
    check_wav(out)
    import wave
    with wave.open(out) as w:
        dur = w.getnframes() / w.getframerate()
    print(f'[ok] 源 {tag}({voice}) {dur:.1f}s -> {out}', flush=True)
    assert 10 <= dur <= 20, f'源时长 {dur:.1f}s 不在复刻要求 10-20s'
    return out


def enroll(tag: str, voice: str, src_wav: str) -> str:
    state = f'out_api_seed/p2_state_{tag}.json'
    if os.path.exists(state):
        with open(state) as f:
            vid = json.load(f)['voice_id']
        print(f'[skip] {tag} 复用已有 voice_id={vid}', flush=True)
        return vid
    svc = VoiceEnrollmentService()
    url = upload_public_url(src_wav)
    print(f'[ok] {tag} 公网 URL {url}', flush=True)
    vid = svc.create_voice(target_model=MODEL, prefix=PREFIX, url=url)
    for i in range(30):
        out = svc.query_voice(vid)
        status = out.get('status') if isinstance(out, dict) else None
        print(f'  [{i}] {out}', flush=True)
        if status == 'OK':
            with open(state, 'w') as f:
                json.dump({'voice_id': vid, 'source_voice': voice, 'url': url,
                           'time': time.strftime('%Y-%m-%d %H:%M')}, f, ensure_ascii=False, indent=2)
            return vid
        if status not in (None, 'PENDING', 'RUNNING', 'DEPLOYING'):
            raise RuntimeError(f'{tag} 复刻失败 status={status}')
        time.sleep(3)
    raise RuntimeError(f'{tag} 轮询超时')


def synth_candidate(tag: str, vid: str) -> None:
    out = f'probe_out/p2_shandong_{tag}.wav'
    if os.path.exists(out):
        print(f'[skip] {out} 已存在', flush=True)
        return
    s = SpeechSynthesizer(model=MODEL, voice=vid, instruction=INSTRUCTION,
                          format=AudioFormat.WAV_24000HZ_MONO_16BIT)
    audio = s.call(TEXT)
    if audio is None:
        raise RuntimeError(f'{tag} 候选合成失败')
    with open(out, 'wb') as f:
        f.write(audio)
    fix_wav_header(out)
    check_wav(out)
    print(f'[ok] 候选 {out}', flush=True)


if __name__ == '__main__':
    os.makedirs('out_api_seed', exist_ok=True)
    os.makedirs('probe_out', exist_ok=True)
    for tag, voice, desc in SPECS:
        print(f'--- {tag} = {voice}({desc}) ---', flush=True)
        vid = enroll(tag, voice, synth_source(tag, voice))
        synth_candidate(tag, vid)
