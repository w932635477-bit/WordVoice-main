# -*- coding: utf-8 -*-
"""方言转换管线:用户上传模板 → 指定方言版,保留模板的停顿板眼结构。

用法:
  python dialect_pipeline.py                                # 交互模式:列出可选方言,选编号即生成(模板默认快板)
  python dialect_pipeline.py <template.wav> <text.txt> <dialect_id> [输出.wav]

流程:
  1. dialect_ref/registry.json 取方言条目(wav 种子 + api 生成参数)
  2. 能量法提取模板停顿结构(语音段序列)
  3. DashScope CV3 API 生成(voice+instruction 按 registry.api,用户选啥方言就走啥通道)
  4. 板眼对齐:生成段逐段变速到模板段长,段间停顿直接用模板的
  5. 校验:时长锁±0.2s(超差则全局伸缩兜底)、削波检查

2026-09-07: 生成段从本地 CV3 zero-shot 换 DashScope API(本地 instruct 判死,
18 条 API 种子定稿后按 registry.api 参数直连,方言选择=换 dialect_id)。
2026-09-08: v4 五维移植——变速换 rubberband R3(相位声码器大幅拉伸糊音,弃用);
新增 prosody_transfer=pyworld 句级F0轮廓+能量包络按模板移植(字级调形不动,声调辨义红线)。
CLPCNet 路线因 Adobe 非商用许可+无预训练权重判死(取证见 docs/research/dsp-prosody-transfer-tools.md)。
2026-09-08: v6 修卡顿——①切口候选细化到字间隙级(0.04s,pause_structure 的 0.15s 句读阈值
会把字间隙合并藏掉,切口与板眼提取分两套粒度);②WORLD F0 重合成层砍除(快板爆破音伪影,
v4/v5 两轮判听均加剧卡顿),能量增益保留(纯 RMS 增益不过声码器)。句级F0维挂账。
"""
import sys
import os
import json
import shutil
import subprocess
import tempfile
import numpy as np
import librosa
import soundfile as sf

from dotenv import load_dotenv
import dashscope
from dashscope.audio.tts_v2 import SpeechSynthesizer, AudioFormat

from gen_seeds_api import fix_wav_header

load_dotenv()
dashscope.api_key = os.environ['DASHSCOPE_API_KEY']  # SDK 只认全局,不读环境变量

SR = 24000
MODEL = 'cosyvoice-v3-flash'
TMP_WAV = 'outputs/_api_gen_tmp.wav'
PAUSE_MIN_S = 0.15     # 语音段最短长度(过滤杂段)
ENERGY_RATIO = 0.06     # 能量低于峰值6%算静音
DUR_TOL = 0.2           # 时长锁容差(学 V1 自动校验)


def pause_structure(y):
    """能量法 → 句读级语音段列表 [(start_s, end_s), ...]
    间隙<PAUSE_MIN_S 的相邻段合并(字间微间隙不算停顿,只认句读级板眼)"""
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=256)[0]
    hop = 256 / SR
    thr = rms.max() * ENERGY_RATIO
    voiced = rms >= thr
    raw = []
    start = None
    for i, v in enumerate(voiced):
        if v and start is None:
            start = i
        elif not v and start is not None:
            raw.append((start * hop, i * hop))
            start = None
    if start is not None:
        raw.append((start * hop, len(voiced) * hop))
    merged = []
    for s, e in raw:
        if e - s < 0.05:  # 毛刺段直接丢
            continue
        if merged and s - merged[-1][1] < PAUSE_MIN_S:
            merged[-1] = (merged[-1][0], e)  # 微间隙:并段
        else:
            merged.append((s, e))
    return merged


def stretch_to(y, target_s):
    """变速不变调:rubberband R3(--fine)。librosa 相位声码器大幅拉伸糊音,2026-09-08 弃用;
    CLI 缺席时退 librosa 兜底(质量降级,跑通优先)。"""
    cur = len(y) / SR
    n = int(target_s * SR)
    if cur <= 0.02 or abs(cur - target_s) < 0.02:
        return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
    out = None
    if shutil.which('rubberband'):
        with tempfile.TemporaryDirectory() as d:
            src, dst = os.path.join(d, 'in.wav'), os.path.join(d, 'out.wav')
            sf.write(src, y, SR)
            subprocess.run(['rubberband', '--fine', '--tempo', str(cur / target_s), src, dst],
                           check=True, capture_output=True)
            if os.path.exists(dst):
                out, _ = sf.read(dst, dtype='float32')
                if out.ndim > 1:
                    out = out.mean(axis=1)
    if out is None:
        out = librosa.effects.time_stretch(y, rate=cur / target_s)
    return out[:n] if len(out) >= n else np.pad(out, (0, n - len(out)))


GAIN_RANGE = (0.5, 2.0)    # 能量增益钳幅(±6dB,防炸防消失)


def energy_transfer(y: np.ndarray, tpl_y: np.ndarray) -> np.ndarray:
    """能量维:模板相对RMS包络 → 逐帧增益移植(纯增益,不过声码器)。
    句级F0移植(WORLD 重合成)经 v4/v5 两轮判听确证加剧卡顿(快板爆破音伪影),v6 砍除挂账;
    字级调形从来不动(声调辨义红线)。"""
    hop = 240  # 10ms
    g = librosa.feature.rms(y=y, frame_length=512, hop_length=hop)[0]
    t = librosa.feature.rms(y=tpl_y, frame_length=512, hop_length=hop)[0]
    m = min(len(g), len(t))
    if m == 0 or t.max() < 1e-9:
        return y
    ratio = (t[:m] / t.max()) / (g[:m] / (g.max() + 1e-9) + 1e-9)
    k = max(3, int(0.1 / (hop / SR)) | 1)
    ratio = np.clip(np.convolve(np.pad(ratio, k // 2, mode='edge'), np.ones(k) / k, mode='valid'),
                    *GAIN_RANGE)
    return (y * np.repeat(ratio, hop)[:len(y)]).astype(np.float32)


def synth_api(text: str, api: dict, speech_rate: float | None = None) -> np.ndarray:
    """registry.api 参数 → 生成音频。落盘修头(DashScope 流式头是占位值)再读。"""
    kwargs = {}
    if api.get('instruction'):
        kwargs['instruction'] = api['instruction']
    if speech_rate:
        kwargs['speech_rate'] = speech_rate
    s = SpeechSynthesizer(model=MODEL, voice=api['voice'],
                          format=AudioFormat.WAV_24000HZ_MONO_16BIT, **kwargs)
    audio = s.call(text)
    if audio is None:
        raise RuntimeError(f'API 合成失败(被拦或配额): voice={api["voice"]}')
    os.makedirs(os.path.dirname(TMP_WAV), exist_ok=True)
    with open(TMP_WAV, 'wb') as f:
        f.write(audio)
    fix_wav_header(TMP_WAV)
    y, _ = librosa.load(TMP_WAV, sr=SR)
    return y


def pick_dialect() -> tuple[str, str]:
    """交互模式:列出全部可选方言(CV3 API 通道),返回选中的 (dialect_id, label)。"""
    with open('dialect_ref/registry.json') as f:
        full = json.load(f)
    options = [(k, v['label']) for k, v in full.items() if 'api' in v]
    print(f'可选方言({len(options)} 条,种子判听+WordVoice 双验证已过):')
    for i, (k, label) in enumerate(options, 1):
        print(f'  {i:2d}. {k:14s} {label}')
    while True:
        raw = input(f'选择编号 1-{len(options)}: ').strip()
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]
        print('编号无效,重输')


def main():
    if len(sys.argv) >= 4:
        template_wav, text_file, dialect_id = sys.argv[1], sys.argv[2], sys.argv[3]
        out_path = sys.argv[4] if len(sys.argv) > 4 else f'outputs/dialect_out_{dialect_id}.wav'
    else:  # 用户可选方言入口:无参数进入交互选择,模板默认快板演示
        dialect_id, label = pick_dialect()
        template_wav, text_file = 'test_template/template_kuaiban.wav', 'test_template/template_kuaiban.txt'
        out_path = f'outputs/dialect_out_{dialect_id}.wav'
        print(f'[选择] {label}  模板默认快板演示(自定义模板请用参数模式)')
    os.makedirs('outputs', exist_ok=True)

    with open('dialect_ref/registry.json') as f:
        reg = json.load(f)[dialect_id]
    with open(text_file) as f:
        tpl_text = f.read().strip()

    tpl_y, _ = librosa.load(template_wav, sr=SR)
    tpl_segs = pause_structure(tpl_y)
    print(f"[模板] {len(tpl_y)/SR:.2f}s 语音段{len(tpl_segs)}个 板眼结构={[f'{e-s:.2f}' for s, e in tpl_segs]}")

    print(f"[生成] API voice={reg['api']['voice']} {reg['api'].get('instruction', '')}")
    gen = synth_api(tpl_text, reg['api'])
    gen_segs = pause_structure(gen)
    print(f"[生成] {len(gen)/SR:.2f}s 语音段{len(gen_segs)}个")

    # 板眼对齐 v3(修糊音+卡顿):
    # ①时长差>±15% 时用 API speech_rate 二次生成预补偿,把后期变速压到小幅度(相位声码器拉 40% 必糊)
    # ②纯语音流整条一次变速(逐段变速在比例恒定时无收益,还引入段间相位断裂)
    # ③各板切口 snap 到能量谷(不切在字中间),段首尾 6ms 淡入淡出消边界咔哒
    if not gen_segs:
        print("!! 生成无有效语音段,输出原始模板静音结构")
        final = np.zeros_like(tpl_y)
    else:
        gen_voiced_s = sum(e - s for s, e in gen_segs)
        tpl_voiced_s = sum(e - s for s, e in tpl_segs)
        ratio = tpl_voiced_s / gen_voiced_s
        if ratio > 1.15 or ratio < 0.85:
            # API 对 speech_rate 响应非线性,按实测迭代校正(最多两轮),残余变速压进±10%
            rate = max(0.5, min(2.0, round(1.0 / ratio, 2)))
            for _ in range(2):
                gen = synth_api(tpl_text, reg['api'], speech_rate=rate)
                gen_segs = pause_structure(gen)
                gen_voiced_s = sum(e - s for s, e in gen_segs)
                ratio = tpl_voiced_s / gen_voiced_s
                print(f"[生成] speech_rate={rate} → 语音 {gen_voiced_s:.2f}s, 剩余变速比 {ratio:.2f}")
                if 0.9 <= ratio <= 1.1:
                    break
                rate = max(0.5, min(2.0, round(rate / ratio, 2)))
        gen_voiced = np.concatenate([gen[int(s * SR):int(e * SR)] for s, e in gen_segs])
        stretched = stretch_to(gen_voiced, tpl_voiced_s)
        # 切口定位(v6 修卡顿):切口候选=生成语音微间隙库(字间隙级 ≥0.04s;
        # pause_structure 的 0.15s 句读阈值只为板眼提取,会把字间隙合并藏掉)。
        # snap 优先吸附 ±0.35s 内最近微间隙;吸附不到才退最深能量谷
        # (能量谷分不清「字间隙」与「字内弱段」鼻尾/擦音,切字中=卡顿,两轮判听实锤)
        rms_g = librosa.feature.rms(y=gen, frame_length=512, hop_length=256)[0]
        _h, _thr, _st, gaps = 256 / SR, rms_g.max() * ENERGY_RATIO, None, []
        for i, v in enumerate(rms_g < _thr):
            if v and _st is None:
                _st = i
            elif not v and _st is not None:
                if (i - _st) * _h >= 0.04:
                    gaps.append((_st * _h, i * _h))
                _st = None
        _gr = len(stretched) / SR / sum(e - s for s, e in gen_segs)
        cuts = []
        for k_seg, (s0, e0) in enumerate(gen_segs):
            off = sum(e - s for s, e in gen_segs[:k_seg]) * _gr
            for gs, ge in gaps:  # 段内字间隙微间隙 → stretched 域切口候选
                mid = (gs + ge) / 2
                if s0 + 0.03 < mid < e0 - 0.03:
                    cuts.append(off + (mid - s0) * _gr)
            cuts.append(off + (e0 - s0) * _gr)  # 句读段边界
        cuts = sorted(set(round(c, 3) for c in cuts))
        rms = librosa.feature.rms(y=stretched, frame_length=512, hop_length=128)[0]

        def snap(pos_s: float) -> float:
            near = [g for g in cuts if abs(g - pos_s) <= 0.35]
            if near:
                return min(near, key=lambda g: abs(g - pos_s))
            lo = max(0, int((pos_s - 0.35) * SR / 128))
            hi = min(len(rms) - 1, int((pos_s + 0.35) * SR / 128))
            return (lo + int(np.argmin(rms[lo:hi + 1]))) * 128 / SR if hi > lo else pos_s

        def fade(seg: np.ndarray) -> np.ndarray:
            n = int(SR * 0.006)
            seg[:n] *= np.linspace(0, 1, n)
            seg[-n:] *= np.linspace(1, 0, n)
            return seg

        pieces, prev_end = [], None
        for i, (ts, te) in enumerate(tpl_segs):
            want = sum(e - s for s, e in tpl_segs[:i]) / tpl_voiced_s * len(stretched) / SR
            nxt = sum(e - s for s, e in tpl_segs[:i + 1]) / tpl_voiced_s * len(stretched) / SR
            a, b = 0.0 if i == 0 else snap(want), len(stretched) / SR if i == len(tpl_segs) - 1 else snap(nxt)
            b = max(b, a + 0.05)  # 真间隙吸附可能让相邻切口重合,保底段长防负切片
            seg = fade(stretch_to(stretched[int(a * SR):int(b * SR)], te - ts))
            silence = ts if prev_end is None else ts - prev_end
            pieces.append(np.zeros(max(0, int(silence * SR))))
            pieces.append(seg)
            prev_end = te
        final = np.concatenate(pieces)
        final = energy_transfer(final, tpl_y)
        print('[五维] 能量包络已按模板移植(句级F0维挂账:WORLD 重合成两轮判听加剧卡顿,v6 砍除)')

    out_dur, tpl_dur = len(final) / SR, len(tpl_y) / SR
    clip = int(np.sum(np.abs(final) > 0.999))
    print(f"[校验] 输出{out_dur:.2f}s vs 模板{tpl_dur:.2f}s 差{abs(out_dur - tpl_dur):.2f}s 削波={clip}")
    if abs(out_dur - tpl_dur) > DUR_TOL:
        final = stretch_to(final, tpl_dur)
        print(f"[校验] 超差,全局伸缩锁到 {tpl_dur:.2f}s")
    clip = int(np.sum(np.abs(final) > 0.999))
    if clip > 0:
        peak = np.abs(final).max()
        final = final / peak * 0.98
        print(f"[校验] 削波{clip}样本,归一化到0.98")

    sf.write(out_path, final, SR)
    print(f"[输出] {out_path}")


if __name__ == '__main__':
    main()
