# -*- coding: utf-8 -*-
"""图模式全链管线(dialect-voice-clone-flow.mmd 正身):模板音色 × 方言读音 × 模板板眼。

用法:
  python voice_clone.py <template.wav> <text.txt> <dialect_id> [选项]
  --from A --to G  步骤区间(默认 A 到 G 全链);--force 忽略缓存重跑;--cpu Seed-VC 退 CPU

七步(2026-09-08 架构修复:SaaS 无人耳自愈链):
  A 模板资产:双条件选窗(HNR 最高 + F0 音区 ±2st,12s 滑窗)→ 干净参考音 44.1k
  B 字级标注:MMSFA 对齐模板 → tpl_words.json(板眼轴;文本须与音频严格配套)
  C 方言生成+自愈:CV3 分句→裁边+响度归一+可控段间静音拼接;字级暴力段占比
    评估,C_TRIES 轮重掷留最优(全局偏差>8% 带 speech_rate 校正)——CV3 节奏是骰子,
    重掷在最便宜的 C 步做,不让 E 步 PSOLA 暴力扭曲兜底
  D 换音色:Seed-VC(源=C 方言版,目标=A 参考音)F0 闭环 semi-tone-shift ≤3 轮(MPS)
  E 板眼移植:PSOLA@44.1k 字级 DurationTier 锁模板 + 气口移植(非真气口间隙音频域
    删样本到 <60ms 连贯——压缩式压间隙 PSOLA 因子~0.14 单步掉 DNSMOS 0.45,消融
    定案;真气口保模板间隙)+ 能量包络移植(模板包络中值滤波去竹板瞬态;=QC 基件)
  F 发飘修复:门控 OU 微移 + 包络跟随激励,闭环校准——测 E 输出与模板 jitter/HF
    自适应放大 σ/gain 至模板 75%/85%(G 线 70%/80% 留 margin;PSOLA 抹平 jitter
    1.76→1.16,固定 σ92 补不回)
  G 质检闸门:voice_qc 14 指标(断裂绝对线/字级暴力度/气口结构/段间电平/DNSMOS
    双线);PASS 出厂,FAIL 拒出厂+报告落盘(SaaS 接口读 json)

旧五步已废(2026-09-08 diag6 实测):块式 rubberband 板眼在换色前=断裂 9 处 vs 新序 3 处,
vocoder 重建会抹掉精细时长结构,板眼必须放换色后;能量峰窗无 F0 条件会选错音区(v1 事故)。
"""
import json
import os
import re
import subprocess
import sys

import librosa
import numpy as np
import parselmouth
import soundfile as sf
from parselmouth.praat import call
from scipy.interpolate import CubicSpline
from scipy.signal import butter, lfilter, medfilt, sosfilt

from dialect_pipeline import GAIN_RANGE, synth_api

SR44 = 44100          # 换色/板眼/修复链(Seed-VC 44.1k,板眼 PSOLA 须与 vocoder 同率)
SR24 = 24000          # CV3 API / MMSFA / F0 测量
BASE = os.path.dirname(os.path.abspath(__file__))
XXH = os.path.join(BASE, 'xxh_tools')
SEEDVC_DIR = os.path.join(BASE, '..', 'seed-vc')
SEEDVC_PY = os.path.join(BASE, '..', 'vc-venv', 'bin', 'python')
REF_SECONDS = 12.0    # A 步参考音长度(Seed-VC 已验证)
REF_STEP = 2.0        # 滑窗步进
F0_TOL_ST = 2.0       # 选窗 F0 音区容差(全曲中位 ±2st)
F0_GATE_ST = 0.5      # D 步 F0 闭环闸门
SIGMA_D, TAU, EXC_GAIN = 92e-6, 5e-3, 0.42  # F 步微移/激励(星爷用例标定)
SEG_GAP = 0.12         # C 步拼接段间静音(可控,替代 CV3 随机首尾静音)
TRIM_PAD = 0.08        # C 步裁边保留垫
C_TRIES = 3            # C 步节奏自愈重掷轮数
WARP_LO, WARP_HI = 0.67, 1.5   # 字级时长因子暴力界(与 voice_qc.warp_violence 同尺)
WARP_GATE = 0.32       # 暴力段占比闸门(已批27.3%/崩坏37.7%)
GAP_COH = 0.055        # E 步非真气口间隙目标(<60ms 人耳连贯阈)
GAP_KEEP = 0.3         # E 步真气口判定容差(距模板真气口中心)
STEPS = 'ABCDEFG'


def f0_med(path: str) -> float:
    y, _ = librosa.load(path, sr=SR24)
    snd = parselmouth.Sound(y.astype(np.float64), SR24)
    return call(call(snd, 'To Pitch', 0.01, 75, 500), 'Get mean', 0, 0, 'Hertz')


def step_a(tpl_y: np.ndarray, cache: str) -> str:
    """双条件选窗(HNR 最高 且 F0 中位在全曲 ±2st 内)→ ref.wav 44.1k。
    v1 教训:仅 HNR 会选到高亢喊麦段,音区跑偏 3st+,换色必发尖。"""
    snd = parselmouth.Sound(tpl_y.astype(np.float64), SR44)
    f0_all = call(snd, 'To Pitch', 0.01, 75, 500)
    f0_glob = call(f0_all, 'Get mean', 0, 0, 'Hertz')
    lo, hi = f0_glob * 2 ** (-F0_TOL_ST / 12), f0_glob * 2 ** (F0_TOL_ST / 12)
    hv = call(snd, 'To Harmonicity (cc)', 0.01, 75, 0.1, 4.5).as_array().ravel()
    hv[hv <= -10] = np.nan  # -10 以下=无声帧占位
    f0f, tg = f0_all.selected_array['frequency'], f0_all.ts()

    best = fallback = None
    for t0 in np.arange(0, len(tpl_y) / SR44 - REF_SECONDS, REF_STEP):
        hnr = np.nanmedian(hv[int(t0 * 100):int((t0 + REF_SECONDS) * 100)])
        m = (tg >= t0) & (tg < t0 + REF_SECONDS)
        ff = f0f[m]
        ff = ff[ff > 0]
        if len(ff) < 100 or np.isnan(hnr):
            continue
        med = float(np.median(ff))
        if fallback is None or hnr > fallback[1]:
            fallback = (t0, hnr, med)
        if lo <= med <= hi and (best is None or hnr > best[1]):
            best = (t0, hnr, med)
    win = best or fallback  # 全曲音区不合格(极端变调素材)退 HNR 最高,保跑通
    if win is None:        # 素材 <12s:整条做参考音
        ref = tpl_y
        note = '整条'
    else:
        ref = tpl_y[int(win[0] * SR44):int((win[0] + REF_SECONDS) * SR44)]
        note = f'@{win[0]:.1f}s HNR={win[1]:.1f}dB F0={win[2]:.0f}Hz'
    path = os.path.join(cache, 'ref.wav')
    sf.write(path, ref, SR44)
    print(f"[A] 参考音 {len(ref)/SR44:.1f}s({note},全曲F0中位{f0_glob:.0f}Hz) → {path}")
    return path


def step_b(wav_path: str, text: str, cache: str, tag: str) -> list:
    """MMSFA 字级对齐 → [{word,start,end}]。音频文本必须严格配套(尾部死静音会致字漂移)。"""
    sys.path.insert(0, XXH)
    from get_timestamp_mmsfa import MMSFA_Aligner
    aligner = MMSFA_Aligner(model_path=os.path.join(BASE, 'checkpoints', 'mms_fa'), device='cpu')
    words = aligner.infer(wav_path, ' '.join(text.replace('\n', '')), lan='zh')
    path = os.path.join(cache, f'{tag}_words.json')
    with open(path, 'w') as f:
        json.dump(words, f, ensure_ascii=False, indent=1)
    print(f"[B] {tag}: {len(words)} 字 → {path}")
    return words


def _trim_edges(y: np.ndarray, thresh_db: float = -42.0) -> np.ndarray:
    """裁段首尾静音(留 TRIM_PAD)+ 首尾 10ms 余弦 ramp:CV3 每段自带随机首尾静音,
    裸拼=人造断口;裁边后硬切瞬态(click)会压 DNSMOS,ramp 消除(实测 2.35→回升)。"""
    hop = int(0.025 * SR24)
    rms = librosa.feature.rms(y=y, frame_length=int(0.05 * SR24), hop_length=hop)[0]
    idx = np.where(20 * np.log10(rms + 1e-9) > thresh_db)[0]
    if len(idx) == 0:
        return y
    a = max(0, int(idx[0] * hop - TRIM_PAD * SR24))
    b = min(len(y), int((idx[-1] + 1) * hop + TRIM_PAD * SR24))
    z = y[a:b].copy()
    r = min(int(0.01 * SR24), len(z) // 4)  # 10ms 余弦半窗,短段自适应
    if r > 0:
        w = 0.5 - 0.5 * np.cos(np.pi * np.arange(r) / r)
        z[:r] *= w
        z[-r:] *= w[::-1]
    return z


def _rms_norm(pieces: list) -> list:
    """段间响度归一(每段 RMS 对齐全段中位):CV3 逐段响度随机,裸拼=忽大忽小。"""
    rms = [float(np.sqrt(np.mean(p ** 2)) + 1e-9) for p in pieces]
    med = float(np.median(rms))
    return [p * (med / r) for p, r in zip(pieces, rms)]


def _word_warp(gen_words: list, tpl_words: list) -> float:
    """字级时长因子出界占比(<WARP_LO 或 >WARP_HI):与模板板眼的节奏贴合度,
    C 步自愈与 G 步闸门同尺(voice_qc.warp_violence)。"""
    facs = np.array([(t['end'] - t['start']) / max(g['end'] - g['start'], 1e-3)
                     for g, t in zip(gen_words, tpl_words)])
    return float(((facs < WARP_LO) | (facs > WARP_HI)).mean())


def _breath_centers(tpl_y: np.ndarray) -> list:
    """模板真气口中心(-42dB RMS ≥80ms)。标注间隙≠听感间隙:字间拖腔/伴奏让标注
    间隙里有声(人耳听连贯),成品只能以真静音处为气口锚点(2026-09-08 架构修复)。"""
    hop = int(0.025 * SR44)
    rms = librosa.feature.rms(y=tpl_y, frame_length=int(0.05 * SR44), hop_length=hop)[0]
    silent = 20 * np.log10(rms + 1e-9) < -42.0
    centers, i = [], 0
    while i < len(silent):
        if silent[i]:
            j = i
            while j < len(silent) and silent[j]:
                j += 1
            if (j - i) * 0.025 >= 0.08:
                centers.append((i + j) / 2 * 0.025)
            i = j
        else:
            i += 1
    return centers


def step_c(text: str, api: dict, cache: str, tpl_words: list) -> list:
    """CV3 分句生成→裁边+响度归一+可控段间静音拼接→MMSFA 标注→节奏自愈重掷。
    切分优先级:文本行(数来宝行=自然句界)> 标点 > 100字块兜底。
    实测(2026-09-08):DashScope >150 字整篇调用不可靠,单句 ≤100 字稳定。
    自愈(2026-09-08 架构修复):CV3 单次节奏是骰子——生成后立即以字级暴力段
    占比评估贴合度,不合格重掷,C_TRIES 轮留最优(全局时长偏差>8% 时带 speech_rate
    校正)。重掷在最便宜的 C 步完成,不让 E 步 PSOLA 暴力扭曲兜底(骰子差时
    实测暴力段 27%→38%、断裂 3→9、听感全面崩坏而九指标全 PASS)。"""
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    if len(lines) <= 1:
        lines = [s + t for s, t in re.findall(r'([^。!?;!?;,]*)([。!?;!?;,]?)', text) if s.strip()]
    chunks = [c for s in lines for c in ([s] if len(s) <= 100 else
                                         [s[i:i + 100] for i in range(0, len(s), 100)])]
    d_tpl = tpl_words[-1]['end']
    path = os.path.join(cache, 'gen.wav')
    rate, best = None, None  # best=(violence, gen, words)
    for rnd in range(C_TRIES):
        pieces = _rms_norm([_trim_edges(synth_api(c, api, speech_rate=rate))
                            for c in (chunks or [text])])
        if len(pieces) == 1:
            gen = pieces[0]
        else:
            sil = np.zeros(int(SEG_GAP * SR24))
            gen = np.concatenate([x for p in pieces for x in (p, sil)])[:-len(sil)]
        sf.write(path, gen, SR24)
        words = step_b(path, text, cache, 'gen')
        v = _word_warp(words, tpl_words)
        dev = len(gen) / SR24 / d_tpl
        print(f"[C] 轮{rnd + 1}/{C_TRIES} rate={rate or 1.0:.2f} {len(pieces)}段 "
              f"{len(gen) / SR24:.1f}s(模板{d_tpl:.1f}×{dev:.2f}) 字级暴力段占比{v:.1%}", flush=True)
        if best is None or v < best[0]:
            best = (v, gen, words)
        if v <= WARP_GATE:
            break
        if abs(dev - 1) > 0.08:
            rate = round(min(2.0, max(0.5, (rate or 1.0) * dev)), 2)  # gen 偏长→下轮提速
    if best[2] is not words:  # 留最优:末轮非最优则回写落盘
        sf.write(path, best[1], SR24)
        with open(os.path.join(cache, 'gen_words.json'), 'w') as f:
            json.dump(best[2], f, ensure_ascii=False, indent=1)
        print(f"[C] 回写最优轮:暴力段占比{best[0]:.1%}")
    print(f"[C] 定稿 → {path} {len(best[1]) / SR24:.2f}s 暴力段占比{best[0]:.1%}")
    return best[2]


def step_d(gen_path: str, ref_path: str, tpl_f0: float, cache: str, cpu: bool) -> str:
    """Seed-VC 换音色 + F0 闭环:测输出 F0 vs 模板,|Δ|>0.5st 则补偿 semi-tone-shift 重跑。
    闸门教训:无 F0 闸时 +1.2st 尖版溜过,人耳当了最后闸门=失败。MPS RTF≈2.3,70s 约 3 分钟/轮。"""
    env = {**os.environ, 'SEEDVC_CPU': '1'} if cpu else os.environ
    # 子进程 cwd=SEEDVC_DIR,source/target/output 必须绝对路径
    gen_path, ref_path = os.path.abspath(gen_path), os.path.abspath(ref_path)
    shift = 0
    wav = ''
    for rnd in range(3):
        out_dir = os.path.abspath(os.path.join(cache, f'seedvc_s{shift}'))
        os.makedirs(out_dir, exist_ok=True)
        wavs = [f for f in os.listdir(out_dir) if f.endswith('.wav')]
        if wavs:
            wav = os.path.join(out_dir, wavs[0])  # 断点续跑:该轮已换色
        else:
            print(f"[D] 轮{rnd+1} shift={shift:+d} 换色中(MPS 约{os.path.getsize(gen_path)/SR24/24000*2.3:.0f}分钟)…", flush=True)
            subprocess.run([SEEDVC_PY, 'inference.py', '--source', gen_path, '--target', ref_path,
                            '--output', out_dir, '--diffusion-steps', '50',
                            '--f0-condition', 'true', '--auto-f0-adjust', 'true',
                            '--semi-tone-shift', str(shift)],
                           cwd=SEEDVC_DIR, check=True, env=env)
            wav = os.path.join(out_dir, next(f for f in sorted(os.listdir(out_dir)) if f.endswith('.wav')))
        delta = 12 * np.log2(f0_med(wav) / tpl_f0)
        print(f"[D] 轮{rnd+1} shift={shift:+d} → ΔF0={delta:+.2f}st", flush=True)
        if abs(delta) <= F0_GATE_ST:
            break
        shift -= round(delta)
    with open(os.path.join(cache, 'f0_state.json'), 'w') as f:
        json.dump({'shift': shift}, f)  # F 步亮度补偿要读
    y, _ = librosa.load(wav, sr=SR44)
    path = os.path.join(cache, 'sprime.wav')
    sf.write(path, y, SR44)
    print(f"[S'] 换色版定稿 shift={shift:+d} → {path}")
    return path


def step_e(sprime_path: str, tpl_y: np.ndarray, tpl_words: list, gen_words: list, cache: str) -> str:
    """层2 PSOLA@44.1k:S'(换色版)字级映射到模板轴(DurationTier 分段线性),
    根除块式变速的相邻块跳变;能量包络时间等效移植。输出=QC 基件(DNSMOS 在微移前测)。

    气口移植(2026-09-08 架构修复):标注间隙≠听感间隙——模板字间拖腔/伴奏让
    标注间隙里有声(人耳听连贯),gen 的句读停顿映射进去=同时长真空=一顿一顿。
    修复:非模板真气口位置的间隙在音频域删样本到 GAP_COH(<60ms 连贯阈)——消融
    实测 PSOLA 压缩式压间隙(因子~0.14)单步掉 DNSMOS 0.45/BAK 0.6,删样本零重采;
    真气口 ±GAP_KEEP 内保模板间隙。省下的时值让给相邻字。

    包络移植:模板 RMS 先中值滤波(0.31s)去竹板打击瞬态(消融实测瞬态被 ratio
    抬进成品,包络损耗 -0.39→-0.23);成品 -36dB 下帧不抬升(静音门控,防假拖腔)。"""
    if len(tpl_words) != len(gen_words):
        print(f"[E] 警告:字数不等 模板{len(tpl_words)}/生成{len(gen_words)},取短者对齐")
    y, _ = librosa.load(sprime_path, sr=SR44)
    scale = len(y) / SR44 / (gen_words[-1]['end'] + 0.05)  # gen 轴 → S' 轴微校正
    d_tpl = len(tpl_y) / SR44
    breath = _breath_centers(tpl_y)

    def is_real_breath(mid: float) -> bool:
        return any(abs(mid - b) < GAP_KEEP for b in breath)

    # 非真气口间隙删样本(中段对称删,留首尾各 GAP_COH/2;切口落在 C 步静音垫内)
    keep = np.ones(len(y), dtype=bool)
    for i in range(len(gen_words) - 1):
        gs, ge = gen_words[i]['end'] * scale, gen_words[i + 1]['start'] * scale
        g_gap = ge - gs
        mid = tpl_words[i]['end'] + (tpl_words[i + 1]['start'] - tpl_words[i]['end']) / 2
        if g_gap > GAP_COH and not (g_gap < 0.1 or is_real_breath(mid)):
            cut = int((g_gap - GAP_COH) / 2 * SR44)
            c = int((gs + g_gap / 2) * SR44)
            keep[max(0, c - cut // 2):min(len(y), c + cut - cut // 2)] = False
    y = y[keep]
    cum = np.cumsum(~keep)  # gen 轴时间 → 删减后轴(PSOLA 输入时间)
    remap = lambda t: (int(t * SR44) - cum[min(int(t * SR44), len(cum) - 1)]) / SR44

    pts = [(0.0, 0.0)]
    for i, (g, t) in enumerate(zip(gen_words, tpl_words)):
        if i == 0:
            pts.append((remap(g['start'] * scale), t['start']))
        pts.append((remap(g['end'] * scale), t['end']))
        if i + 1 < len(gen_words):
            t_gap = tpl_words[i + 1]['start'] - t['end']
            mid = t['end'] + t_gap / 2
            # 非真气口间隙已在音频域删到 GAP_COH,映射自然;真气口保模板间隙
            g_gap_now = remap(gen_words[i + 1]['start'] * scale) - remap(g['end'] * scale)
            target = t_gap if is_real_breath(mid) else g_gap_now
            pts.append((remap(gen_words[i + 1]['start'] * scale), t['end'] + target))
    pts.append((len(y) / SR44, d_tpl))
    pts.sort()
    mono = []
    for x, v in pts:
        x = max(x, (mono[-1][0] + 0.002) if mono else 0.0)
        v = max(v, (mono[-1][1] + 0.002) if mono else 0.0)
        mono.append((x, v))

    # DurationTier 因子分段常数(边界内缩 2ms 双点放斜率:积分精确,听感连续)
    eps = 0.002
    factors = []
    for (x0, y0), (x1, y1) in zip(mono, mono[1:]):
        d = x1 - x0
        if d < 2 * eps + 1e-4:
            continue
        s = max(0.1, min(4.0, (y1 - y0) / d))
        factors.append((x0 + eps, s))
        factors.append((x1 - eps, s))
    factors.insert(0, (0.0, factors[0][1]))
    factors.append((len(y) / SR44, factors[-1][1]))

    snd = parselmouth.Sound(y.astype(np.float64), SR44)
    manip = call(snd, 'To Manipulation', 0.01, 75, 500)
    tier = call('Create DurationTier', 'dur', 0, len(y) / SR44)
    for x, v in factors:
        call(tier, 'Add point', x, v)
    call([manip, tier], 'Replace duration tier')
    z = call(manip, 'Get resynthesis (overlap-add)').values[0].astype(np.float32)

    # 能量包络移植(时间等效:hop 10ms@SR44,0.1s 平滑,GAIN_RANGE 同源)。
    # 模板包络中值滤波(31帧=0.31s)去竹板打击瞬态;静音门控 -36dB:成品近静音帧
    # 不抬升——模板间隙里的拖腔/竹板能量若被移进成品静音,会造出 -36dB 假拖腔
    # 嗡声(75-100ms 软断口:压 DNSMOS、触发断裂检测)。DSP 造不出拖腔,宁要真空。
    hop = int(0.01 * SR44)
    g = librosa.feature.rms(y=z, frame_length=512, hop_length=hop)[0]
    t = medfilt(librosa.feature.rms(y=tpl_y, frame_length=512, hop_length=hop)[0], 31)
    t[t <= 0] = np.median(t[t > 0])  # 中值后零帧占位,防除零
    m = min(len(g), len(t))
    ratio = (t[:m] / t.max()) / (g[:m] / (g.max() + 1e-9) + 1e-9)
    k = max(3, int(0.1 / (hop / SR44)) | 1)
    # ratio 上限收 1.6(消融:2.0→2.66 / 1.6→2.71 / 1.4→2.73,动态范围指标富余可让)
    ratio = np.clip(np.convolve(np.pad(ratio, k // 2, mode='edge'), np.ones(k) / k, 'valid'), 0.5, 1.6)
    silent = g[:len(ratio)] < g.max() * 10 ** (-36 / 20)
    ratio[silent] = 1.0
    z = (z * np.repeat(ratio, hop)[:len(z)]).astype(np.float32)

    n = int(d_tpl * SR44)
    z = z[:n] if len(z) >= n else np.pad(z, (0, n - len(z)))
    peak = np.abs(z).max()
    if peak > 0.98:
        z = z / peak * 0.98
    path = os.path.join(cache, 'aligned.wav')
    sf.write(path, z, SR44)
    print(f"[E] 板眼移植 {len(z)/SR44:.2f}s 锁模板{d_tpl:.2f}s → {path}(QC 基件)")
    return path


def step_f(src: str, dst: str, shift: int = 0, template: str | None = None) -> str:
    """发飘修复 v6:门控 OU 微移(有声段注入周期抖动,尾音/静音保原始相位)
    + 包络跟随激励(高频激励跟随局部响度,治 Seed-VC 过平滑的「发飘」)。

    闭环校准(2026-09-08 架构修复):σ/激励增益不再写死旧链标定值——测 E 步输出
    与模板的 jitter/HF,自适应放大到模板 75%/83%(G 闸门线 70%/80% 留 margin;
    输入已达标时比例=1,原参数口径不变)。PSOLA 板眼会把 jitter 1.76→1.16 抹平,
    固定 σ92 补不回(实测 1.34<线),闭环按实测缺口定力度。激励 gain 上限 ×1.35:
    超调实测 HF 冲 106% 且成品 DNSMOS 掉 0.20(jitter/HF 与 DNSMOS 物理反相关,
    权衡点=三项全过线,不为单项冲指标)。
    激励增益随 D 步 shift 亮度补偿:下移 N st 频谱整体变暗,×2^(-shift/12) 对冲。"""
    y, _ = librosa.load(src, sr=SR44)
    sig_d, exc_gain = SIGMA_D, EXC_GAIN
    if template:
        import voice_qc
        y24 = voice_qc.load(src)
        j_in, h_in = voice_qc.jitter(y24), voice_qc.hf_ratio(y24)
        t24 = voice_qc.load(template)
        j_t, h_t = voice_qc.jitter(t24), voice_qc.hf_ratio(t24)
        sig_d = SIGMA_D * min(2.0, max(1.0, (j_t * 0.73) / j_in))
        exc_gain = EXC_GAIN * min(1.35, max(1.0, (h_t * 0.83) / h_in))
        print(f"[F] 闭环校准 jitter {j_in:.2f}%(模板{j_t:.2f}→目标{j_t * 0.75:.2f})"
              f" σ×{sig_d / SIGMA_D:.2f};HF {h_in:.4f}(目标{h_t * 0.85:.4f}) gain×{exc_gain / EXC_GAIN:.2f}")

    n = len(y)
    t = np.arange(n) / SR44
    hop = int(0.025 * SR44)
    env_fr = np.sqrt(np.convolve(y ** 2, np.ones(hop) / hop, mode='same'))
    gate = np.clip(env_fr / (np.percentile(env_fr, 95) + 1e-9), 0, 1) ** 2.0

    k = (1 / SR44) / TAU
    d = lfilter([np.sqrt(k)], [1, -(1 - k)], np.random.default_rng(42).standard_normal(n)) * sig_d * gate
    z = CubicSpline(t, y)(t + d).astype(np.float32)

    sos = butter(4, [2000 / (SR44 / 2), 8000 / (SR44 / 2)], btype='band', output='sos')
    exc = sosfilt(sos, np.tanh(z * 3))
    env_exc = np.sqrt(np.convolve(exc ** 2, np.ones(hop) / hop, 'same')) + 1e-9
    gain = exc_gain * 2 ** (-shift / 12)
    mix = gain * exc * (env_fr / env_exc) * 0.5 * gate
    out = z + mix.astype(np.float32)

    peak = np.abs(out).max()
    if peak > 0.98:
        out = out / peak * 0.98
    sf.write(dst, out, SR44)
    if template:
        import voice_qc
        y24 = voice_qc.load(dst)
        print(f"[F] 修复后 jitter {voice_qc.jitter(y24):.2f}%(线≥{j_t * 0.7:.2f})"
              f" HF {voice_qc.hf_ratio(y24):.4f}(线≥{h_t * 0.8:.4f})")
    print(f"[F] 发飘修复 → {dst}")
    return dst


def step_g(final_path: str, template_wav: str, tpl_words_path: str, dns_base: str,
           gen_words_path: str, cache: str) -> bool:
    """voice_qc 闸门(2026-09-08 重构:原九指标对断裂/扭曲/气口/段间电平四维全盲,
    9/9 PASS 与人耳崩坏并存):断裂绝对线+字级扭曲暴力度+气口结构+段间电平+
    DNSMOS 成品底线。PASS 出厂,FAIL 拒出厂(报告落盘,SaaS 接口读 json)。"""
    import voice_qc
    res = voice_qc.compare(final_path, template_wav, tpl_words_path, dns_base=dns_base,
                           gen_words_json=gen_words_path)
    ok = voice_qc.report(res)
    with open(os.path.join(cache, 'qc_report.json'), 'w') as f:
        json.dump({'checks': [{'name': n, 'value': v, 'pass': bool(o), 'rule': r}
                              for n, v, o, r in res['checks']],
                   'verdict': 'PASS' if ok else 'FAIL'}, f, ensure_ascii=False, indent=1)
    print(f"[G] {'PASS 可出厂' if ok else 'FAIL 拒出厂'} 报告 → {cache}/qc_report.json")
    return ok


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    opts = sys.argv[1:][len(args):]
    if len(args) < 3:
        sys.exit(__doc__)
    template_wav, text_file, dialect_id = args[0], args[1], args[2]
    step_from = opts[opts.index('--from') + 1] if '--from' in opts else 'A'
    step_to = opts[opts.index('--to') + 1] if '--to' in opts else 'G'
    force, cpu = '--force' in opts, '--cpu' in opts
    assert step_from in STEPS and step_to in STEPS

    cache = f'outputs/vc_cache/{os.path.splitext(os.path.basename(template_wav))[0]}_{dialect_id}'
    os.makedirs(cache, exist_ok=True)
    with open(os.path.join(BASE, 'dialect_ref', 'registry.json')) as f:
        api = json.load(f)[dialect_id]['api']
    with open(text_file) as f:
        text = f.read().strip()

    def cached(name):
        path = os.path.join(cache, name)
        return None if (force or not os.path.exists(path)) else path

    run = lambda s: STEPS.index(step_from) <= STEPS.index(s) <= STEPS.index(step_to)

    tpl_y, _ = librosa.load(template_wav, sr=SR44)
    ref_path = cached('ref.wav') or (run('A') and step_a(tpl_y, cache))
    if not ref_path:
        sys.exit('参考音缺失:先跑 A 步')

    if run('B') and not cached('tpl_words.json'):
        step_b(template_wav, text, cache, 'tpl')
    if not cached('tpl_words.json'):
        sys.exit('模板标注缺失:先跑 B 步')

    if run('C') and not cached('gen.wav'):
        step_c(text, api, cache, json.load(open(cached('tpl_words.json'))))
    if not cached('gen_words.json'):
        sys.exit('方言版缺失:先跑 C 步')

    sprime = cached('sprime.wav')
    if run('D') and not sprime:
        sprime = step_d(cached('gen.wav'), ref_path, f0_med(template_wav), cache, cpu)
    if not sprime:
        sys.exit('换色版缺失:先跑 D 步')

    aligned = cached('aligned.wav')
    if run('E') and not aligned:
        aligned = step_e(sprime, tpl_y, json.load(open(cached('tpl_words.json'))),
                         json.load(open(cached('gen_words.json'))), cache)
    if not aligned:
        sys.exit('对齐版缺失:先跑 E 步')

    f0_state = os.path.join(cache, 'f0_state.json')
    shift = json.load(open(f0_state))['shift'] if os.path.exists(f0_state) else 0
    final = cached('final.wav') or (run('F') and step_f(aligned, os.path.join(cache, 'final.wav'), shift, template_wav))
    if not final:
        sys.exit('成品缺失:先跑 F 步')

    if run('G'):
        ok = step_g(final, template_wav, cached('tpl_words.json'), aligned,
                    cached('gen_words.json'), cache)
        print(f"[完成] {'出厂:' + final if ok else '拒出厂,报告见上'}")
        sys.exit(0 if ok else 1)
    print(f"[完成] 至 {step_to} 步,产物在 {cache}/")


if __name__ == '__main__':
    main()
