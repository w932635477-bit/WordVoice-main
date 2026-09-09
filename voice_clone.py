# -*- coding: utf-8 -*-
"""图模式全链管线(dialect-voice-clone-flow.mmd 正身):模板音色 × 方言读音 × 模板板眼。

用法:
  python voice_clone.py <template.wav> <text.txt> <dialect_id> [选项]
  --from A --to G  步骤区间(默认 A 到 G 全链);--force 忽略缓存重跑;--cpu Seed-VC 退 CPU

七步(2026-09-08 架构修复:SaaS 无人耳自愈链):
  A 模板资产:双条件选窗(HNR 最高 + F0 音区 ±2st,12s 滑窗)→ 干净参考音 44.1k
  B 字级标注:MMSFA 对齐模板 → tpl_words.json(板眼轴;文本须与音频严格配套)
  C 方言生成+自愈:CV3 分句→裁边+响度归一+可控段间静音拼接;字级暴力段占比
    评估,C_TRIES 轮选择性重生成(只重掷偏差>6% 句、保留已收敛句)+各句独立
    speech_rate 校正(节奏控制前移生成端,2026-09-09 定案)——CV3 同参数输出
    确定性(实测同 md5),rate 是唯一节奏杠杆,重掷=换 rate,保留=省 API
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
import hashlib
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
C_TRIES = 4            # C 步节奏自愈重掷轮数
WARP_LO, WARP_HI = 0.67, 1.5   # 字级时长因子暴力界(与 voice_qc.warp_violence 同尺)
WARP_GATE = 0.32       # 暴力段占比闸门(已批27.3%/崩坏37.7%)
E_FACTOR_MAX = 0.15    # E 步 PSOLA 因子限幅 ±15%(节奏由 C 步句级 rate 负责,DSP 只微调)
GAP_KEEP = 0.3         # E 步真气口判定容差(距模板真气口中心)
GAP_SEARCH = 0.040     # E 步删气口切口精修:能量最小值搜索半径(mer.vin 三步法)
GAP_XFADE = 0.005      # E 步删气口拼接 crossfade 时长(接缝软过渡消新 click)
STEPS = 'ABCDEFG'


def f0_med(path: str) -> float:
    y, _ = librosa.load(path, sr=SR24)
    snd = parselmouth.Sound(y.astype(np.float64), SR24)
    return call(call(snd, 'To Pitch', 0.01, 75, 500), 'Get mean', 0, 0, 'Hertz')


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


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
    句级 rate(2026-09-09 SSML 冒烟定案:节奏控制前移生成端):每轮生成后按句
    实测偏差独立校正 rates[i]←gen句时长/模板句时长——替代全篇单一 rate。63% 字
    被拉压超±15% 的根因是 CV3 自由节奏与模板板眼错配,句级校正让生成端先贴一程,
    E 步 DSP 只做微调不再硬掰。字数映射失配(标点口径等)自动退化全局 rate。
    选择性重生成(2026-09-09 定案:CV3 同参数确定性输出(实测同 md5),重掷唯一
    作用=换 rate;词级内联 prosody 标签双向对称变长=不可用,句级 rate 即节奏控制
    天花板,且服务端钳 [0.5,2.0]):只重生成偏差>6% 句、保留已收敛句,纯省 API。
    句级偏差 gen 侧用音频域段长(免疫 MMSFA 全文件对齐的静音归属抖动)。"""
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    if len(lines) <= 1:
        lines = [s + t for s, t in re.findall(r'([^。!?;!?;,]*)([。!?;!?;,]?)', text) if s.strip()]
    chunks = [c for s in lines for c in ([s] if len(s) <= 100 else
                                         [s[i:i + 100] for i in range(0, len(s), 100)])]
    d_tpl = tpl_words[-1]['end']
    path = os.path.join(cache, 'gen.wav')
    rates = [1.0] * len(chunks)  # 句级 rate 向量(synth_api 逐 chunk 独立传)
    # chunk→字序映射(字数对齐 MMSFA 整篇标注;失配退化全局)
    chars = [len(re.sub(r'\s', '', c)) for c in chunks]
    bounds = ([0] + list(np.cumsum(chars[:-1]))) if chunks and sum(chars) == len(tpl_words) else None
    rate, best = None, None  # rate=退化模式全局值;best=(violence, gen, words)
    keep = [None] * len(chunks)  # 已收敛句的归一段(好句骰子不重掷)
    over = set(range(len(chunks)))  # 待重掷句(首轮全量)
    prev = {}  # i -> (本轮生成所用 rate, 本轮实测句级偏差)——在线估计该句响应幂律
    for rnd in range(C_TRIES):
        raw = []
        for i, (c, r) in enumerate(zip(chunks, rates)):
            if i not in over and keep[i] is not None:
                raw.append(keep[i])
            else:
                raw.append(_trim_edges(synth_api(c, api, speech_rate=(r if r != 1.0 else None))))
        pieces = _rms_norm(raw)  # 保留段已贴中位,重复归一漂移可忽略
        for i in over:
            keep[i] = pieces[i]  # 本轮掷过的句存保留(下轮仍超阈会再进 over)
        if len(pieces) == 1:
            gen = pieces[0]
        else:
            sil = np.zeros(int(SEG_GAP * SR24))
            gen = np.concatenate([x for p in pieces for x in (p, sil)])[:-len(sil)]
        sf.write(path, gen, SR24)
        words = step_b(path, text, cache, 'gen')
        v = _word_warp(words, tpl_words)
        dev = len(gen) / SR24 / d_tpl
        adj = 0
        over = set()
        if bounds is not None:
            for i in range(len(chunks)):  # 句级偏差→下轮只重掷超阈句并校正 rate
                # 双侧纯发声跨度(都不含句间停顿,停顿由 E 步真气口逻辑管):gen=裁边
                # 段长(拼接位置本循环精确已知,MMSFA 全文件对齐对静音归属不稳定,
                # 同音频「哼」两次对齐 0.34s/1.22s,词跨度口径抖动 ±0.6s);tpl=首词
                # 起点→末词终点(含句后气口会把 gen 逼去用语音填模板停顿,句3 实差
                # -1.5% 被记 -18.8% 卡 rate 地板的实测踩坑)
                g_dur = len(pieces[i]) / SR24
                e_idx = min(bounds[i] + chars[i] - 1, len(tpl_words) - 1)
                t_dur = tpl_words[e_idx]['end'] - tpl_words[bounds[i]]['start']
                if t_dur > 0.1 and g_dur > 0.1:
                    d_i = g_dur / t_dur
                    if abs(d_i - 1) > 0.06:
                        # rate 校正指数(响应幂律反解):CV3 同参数确定性输出(实测同
                        # md5)无骰子,rate 是唯一节奏杠杆;响应幂律逐句异构(7字短句
                        # 实测 p≈0.55 慢方向压缩,11字长句近严格 p≈1,全局激进指数 1.8
                        # 冷启动把长句打飞 +52% 且污染后续 Newton 估计)——冷启动温和
                        # 乘性 d^1(实测 31/37 句 2-3 轮收敛),轮2起用该句两轮
                        # (rate,dev) 实测幂律 Newton 反解一步到位
                        if i in prev and prev[i][0] > 0 and prev[i][0] != rates[i]:
                            p_i = np.log(prev[i][1] / d_i) / np.log(rates[i] / prev[i][0])
                            exp = 1.0 / p_i if 0.3 < p_i < 3.0 else 1.0
                        else:
                            exp = 1.0
                        prev[i] = (rates[i], d_i)
                        new_r = round(min(2.0, max(0.5, rates[i] * d_i ** exp)), 2)
                        if new_r != rates[i]:
                            rates[i] = new_r
                            over.add(i)  # rate 变了才重掷(rate 不变+CV3 确定性=重掷纯烧 API)
                        adj += 1
        else:
            over = set(range(len(chunks)))  # 失配退化:算不了句级偏差,全量重掷
            if abs(dev - 1) > 0.08:
                rate = round(min(2.0, max(0.5, (rate or 1.0) * dev)), 2)  # gen 偏长→下轮提速
        span = f"rate[{min(rates):.2f}-{max(rates):.2f}]余超阈{adj}句" if bounds else f"rate={rate or 1.0:.2f}"
        print(f"[C] 轮{rnd + 1}/{C_TRIES} {span} {len(pieces)}段 "
              f"{len(gen) / SR24:.1f}s(模板{d_tpl:.1f}×{dev:.2f}) 字级暴力段占比{v:.1%}", flush=True)
        # best 口径:句级超阈数优先(直指 E 步因子超限段——v 的 ±50% 尺度对句级
        # 偏差欠敏感,句1过冲+52% 那轮 v 反而最优的实测踩坑),v 平决
        if best is None or (adj, v) < best[0]:
            best = ((adj, v), gen, words)
        if v <= WARP_GATE and adj == 0:
            break  # 达标且句级全收敛才停(仅达标就停=校正 rates 永远轮空转,轮1实测踩坑)
    if best[2] is not words:  # 留最优:末轮非最优则回写落盘
        sf.write(path, best[1], SR24)
        with open(os.path.join(cache, 'gen_words.json'), 'w') as f:
            json.dump(best[2], f, ensure_ascii=False, indent=1)
        print(f"[C] 回写最优轮:超阈{best[0][0]}句 暴力段占比{best[0][1]:.1%}")
    print(f"[C] 定稿 → {path} {len(best[1]) / SR24:.2f}s 超阈{best[0][0]}句 暴力段占比{best[0][1]:.1%}")
    return best[2]


def step_d(gen_path: str, ref_path: str, tpl_f0: float, cache: str, cpu: bool) -> str:
    """Seed-VC 换音色 + F0 闭环:测输出 F0 vs 模板,|Δ|>0.5st 则补偿 semi-tone-shift 重跑。
    闸门教训:无 F0 闸时 +1.2st 尖版溜过,人耳当了最后闸门=失败。MPS RTF≈2.3,70s 约 3 分钟/轮。"""
    env = {**os.environ, 'SEEDVC_CPU': '1'} if cpu else os.environ
    # 子进程 cwd=SEEDVC_DIR,source/target/output 必须绝对路径
    gen_path, ref_path = os.path.abspath(gen_path), os.path.abspath(ref_path)
    gen_md5 = _md5(gen_path)  # 换色缓存键=源 gen 指纹(2026-09-09 事故:旧换色+新标注
    # 错源 13% → E 步 PSOLA 任意拉伸 → 清晰度崩坏而 DNSMOS 全盲;缓存必须绑定源)
    shift = 0
    wav = ''
    for rnd in range(3):
        out_dir = os.path.abspath(os.path.join(cache, f'seedvc_s{shift}'))
        os.makedirs(out_dir, exist_ok=True)
        wavs = [f for f in os.listdir(out_dir) if f.endswith('.wav')]
        fp = os.path.join(out_dir, '.src_md5')
        if wavs and os.path.exists(fp) and open(fp).read() == gen_md5:
            wav = os.path.join(out_dir, wavs[0])  # 断点续跑:该轮已换色且源匹配
        elif wavs:
            for f in os.listdir(out_dir):  # 源已变:旧换色产物作废
                os.remove(os.path.join(out_dir, f))
            wavs = []
        if not wavs:
            print(f"[D] 轮{rnd+1} shift={shift:+d} 换色中(MPS 约{os.path.getsize(gen_path)/SR24/24000*2.3:.0f}分钟)…", flush=True)
            subprocess.run([SEEDVC_PY, 'inference.py', '--source', gen_path, '--target', ref_path,
                            '--output', out_dir, '--diffusion-steps', '50',
                            '--f0-condition', 'true', '--auto-f0-adjust', 'true',
                            '--semi-tone-shift', str(shift)],
                           cwd=SEEDVC_DIR, check=True, env=env)
            wav = os.path.join(out_dir, next(f for f in sorted(os.listdir(out_dir)) if f.endswith('.wav')))
            with open(fp, 'w') as f:
                f.write(gen_md5)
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
    with open(os.path.join(cache, 'sprime.src.json'), 'w') as f:
        json.dump({'gen_md5': gen_md5}, f)  # E/main 消费:换色缓存绑定源 gen
    print(f"[S'] 换色版定稿 shift={shift:+d} → {path}")
    return path


def _refined_gap_cut(y: np.ndarray, wins: list) -> tuple:
    """删气口切口三步精修(mer.vin 法,2026-09-09 DSP 深挖实测定案):
    ①删窗中心在 ±GAP_SEARCH 内以 10ms RMS 帧搜能量最小值(标注间隙≠真静点);
    ②两沿吸附最近过零点(消新 click);③邻字钳位——搜索永不出间隙,只可能更好
    不可能更坏。拼接用 GAP_XFADE 线性 crossfade。断口连续→后续 PSOLA 基音标注
    稳:删气口 -0.30 分解为 纯删-0.14 + 断口×PSOLA 交互-0.16,精修压交互,
    管线形态实测 2.839→2.920(+0.08 DNSMOS),裸域打平(测删法必须测过 PSOLA)。
    返回(拼接音频, [(原段起,新段起)] 映射)——crossfade 每接缝吃掉 xf 样本,
    时间轴须按拼接实况重映射(step_e remap 消费)。"""
    hop = int(0.01 * SR44)
    rms = librosa.feature.rms(y=y, frame_length=int(0.02 * SR44), hop_length=hop)[0]
    search, xf = int(GAP_SEARCH * SR44), int(GAP_XFADE * SR44)

    def zc_before(k: int, lo: int) -> int:
        while k > lo and not (y[k - 1] <= 0 >= y[k] or y[k - 1] >= 0 <= y[k]):
            k -= 1
        return k

    def zc_after(k: int, hi: int) -> int:
        while k < hi - 1 and not (y[k] <= 0 >= y[k + 1] or y[k] >= 0 <= y[k + 1]):
            k += 1
        return k

    pieces, starts, pos = [], [], 0
    for a, b, lo, hi in wins:
        w = b - a
        c = (a + b) // 2
        f0, f1 = max(0, (c - search) // hop), min(len(rms), (c + search) // hop)
        if f1 > f0:
            c = (f0 + int(np.argmin(rms[f0:f1]))) * hop
        a2 = zc_before(max(lo + 1, c - w // 2), lo)          # 钳位:永不出间隙
        b2 = zc_after(min(hi - 1, c + w - w // 2), hi)
        if b2 <= a2:
            a2, b2 = a, b  # 间隙过窄精修失效,退回原切口
        starts.append(pos)
        pieces.append(y[pos:a2])
        pos = b2
    starts.append(pos)
    pieces.append(y[pos:])

    out, maps = pieces[0], [(0, 0)]
    for i in range(1, len(pieces)):
        if len(out) >= xf and len(pieces[i]) >= xf:
            t = np.linspace(0, 1, xf, dtype=np.float32)
            n0 = len(out) - xf
            out = np.concatenate([out[:-xf], out[-xf:] * (1 - t) + pieces[i][:xf] * t,
                                  pieces[i][xf:]])
        else:
            n0 = len(out)
            out = np.concatenate([out, pieces[i]])
        maps.append((starts[i], n0))
    return out.astype(np.float32), maps


def step_e(sprime_path: str, tpl_y: np.ndarray, tpl_words: list, gen_words: list, cache: str) -> str:
    """层2 PSOLA@44.1k:S'(换色版)字级映射到模板轴(DurationTier 分段线性),
    根除块式变速的相邻块跳变;能量包络时间等效移植。输出=QC 基件(DNSMOS 在微移前测)。

    气口移植(2026-09-08 架构修复):标注间隙≠听感间隙——模板字间拖腔/伴奏让
    标注间隙里有声(人耳听连贯),gen 的句读停顿映射进去=同时长真空=一顿一顿。
    修复:非模板真气口位置的静音(音频域检测,-42dB/80ms 与 G 闸门同尺,免疫
    MMSFA 标注噪声)按预算删样本——预算=S' 总长−模板长,等比例分配到各停顿(长
    停顿多删):删后 PSOLA 全局因子≈0 只做字级微调。v2 一刀切删 8.5s 教训:须拉
    +8.8% 且局部超±15% 限幅,末尾补零死静音+断裂 9→14;逐处「模板间隙配额」也不
    可行(探针实测:字级线性映射把停顿摊进模板字内,38 窗 30 个配额 0,总删量仍
    7.4s)。真气口 ±GAP_KEEP 内保模板间隙。省下的时值让给相邻字。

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

    # 非真气口静音删样本:音频域静音检测驱动(2026-09-09 定案,替代 MMSFA 标注
    # 间隙驱动——全文件对齐噪声让真静音被标成语音而漏删,G 实测气口 43 处 vs 模板
    # 11 超线;检测口径与 G 闸门气口结构同尺 -42dB/80ms)。删量按预算等比例分配
    # (见上 docstring);切口过三步精修(能量最小值定心→过零吸附→crossfade)
    gedges = np.array([w['start'] for w in gen_words] + [gen_words[-1]['end']])

    def tpl_axis(t: float) -> float:
        """S' 轴时间 → 模板轴时间(字级线性查表;静音中心的真气口判定用,
        间隙处 f 出 [0,1] 线性外插,GAP_KEEP 容差 0.3s 内误差可忽略)"""
        tg = t / scale
        j = max(0, min(int(np.searchsorted(gedges, tg, 'right')) - 1, len(gen_words) - 1))
        f = (tg - gen_words[j]['start']) / max(gen_words[j]['end'] - gen_words[j]['start'], 1e-3)
        return tpl_words[j]['start'] + f * (tpl_words[j]['end'] - tpl_words[j]['start'])

    hop_g = int(0.025 * SR44)
    rms_g = librosa.feature.rms(y=y, frame_length=int(0.05 * SR44), hop_length=hop_g)[0]
    sil = 20 * np.log10(rms_g + 1e-9) < -42.0
    sil_segs = []  # (t0,t1) 非真气口静音段
    i = 0
    while i < len(sil):
        if sil[i]:
            j = i
            while j < len(sil) and sil[j]:
                j += 1
            t0, t1 = i * 0.025, j * 0.025
            if (t1 - t0) >= 0.08 and not is_real_breath(tpl_axis((t0 + t1) / 2)):
                sil_segs.append((t0, t1))
            i = j
        else:
            i += 1
    budget = max(0.0, len(y) / SR44 - d_tpl)  # 删量预算=超出模板的量
    g_tot = sum(t1 - t0 for t0, t1 in sil_segs)
    wins = []  # (删窗 a,b, 静音钳位 lo,hi)样本坐标
    for t0, t1 in sil_segs:
        cut = int((t1 - t0) * (budget / g_tot) * SR44) if g_tot > 0 else 0
        if cut <= 0:
            continue
        c = int((t0 + t1) / 2 * SR44)
        wins.append((max(0, c - cut // 2), min(len(y), c + cut - cut // 2),
                     max(0, int(t0 * SR44)), min(len(y), int(t1 * SR44))))
    n_before = len(y)
    y, maps = _refined_gap_cut(y, wins)

    def remap(t):  # gen 轴时间 → 删减后轴(PSOLA 输入时间;crossfade 接缝吃样,按 maps 精确)
        i = min(int(t * SR44), n_before - 1)
        s = n = 0
        for ms, mn in maps:
            if ms <= i:
                s, n = ms, mn
        return (n + i - s) / SR44

    pts = [(0.0, 0.0, False)]  # (源x, 目标v, 真气口标记=此点是间隙段的终点)
    for i, (g, t) in enumerate(zip(gen_words, tpl_words)):
        if i == 0:
            pts.append((remap(g['start'] * scale), t['start'], False))
        pts.append((remap(g['end'] * scale), t['end'], False))
        if i + 1 < len(gen_words):
            t_gap = tpl_words[i + 1]['start'] - t['end']
            mid = t['end'] + t_gap / 2
            # 非真气口间隙已在音频域按预算缩(见上),映射自然;真气口保模板间隙
            g_gap_now = remap(gen_words[i + 1]['start'] * scale) - remap(g['end'] * scale)
            rb = is_real_breath(mid)
            pts.append((remap(gen_words[i + 1]['start'] * scale),
                        t['end'] + (t_gap if rb else g_gap_now), rb))
    pts.append((len(y) / SR44, d_tpl, False))
    pts.sort()
    mono = []
    for x, v, rb in pts:
        x = max(x, (mono[-1][0] + 0.002) if mono else 0.0)
        v = max(v, (mono[-1][1] + 0.002) if mono else 0.0)
        mono.append((x, v, rb))

    # DurationTier 因子分段常数(边界内缩 2ms 双点放斜率:积分精确,听感连续)。
    # 因子限 ±15%(2026-09-09 定案):63% 字被拉压超±15%=「拉伸压缩过渡感」的直接
    # 载体——节奏贴合职责移交 C 步句级 rate,E 步只做微调不再硬掰;限幅后字终点
    # 会偏离模板点(音质换精确板眼),超限字数在下面打印,持续超限=回 C 步收紧 rate。
    eps = 0.002

    # 赤字补间隙(2026-09-09 方案2):字级限幅 ±15% 吸收不掉的时长赤字(方言纯
    # 发声比模板短 9.4% 的物理赤字),原由末尾补死静音吃(断裂感);改为按真气口
    # 间隙目标时长比例分摊进间隙——PSOLA 拉静音无音质损失,字因子不背赤字。实现
    # =间隙段终点及其后所有 mono 点目标值累计平移(字的目标时长不变只整体后移),
    # 间隙段因子不钳(拉静音无伤;0.2~5.0 宽界防数值极端),字段照旧 ±15%。
    pairs = [k for k in range(len(mono) - 1)
             if mono[k + 1][0] - mono[k][0] >= 2 * eps + 1e-4]  # 有效段(与因子循环同尺)
    raw = {k: (mono[k + 1][1] - mono[k][1]) / (mono[k + 1][0] - mono[k][0]) for k in pairs}
    gaps = {k for k in pairs if mono[k + 1][2]}  # 间隙段=终点带真气口标记的段
    l_now = sum((raw[k] if k in gaps else
                 min(max(raw[k], 1 - E_FACTOR_MAX), 1 + E_FACTOR_MAX)) *
                (mono[k + 1][0] - mono[k][0]) for k in pairs)
    deficit = d_tpl - l_now
    g_tot = sum(raw[k] * (mono[k + 1][0] - mono[k][0]) for k in gaps)
    if deficit > 1e-3 and g_tot > 0:  # 超长(负赤字)罕见,末尾裁兜底不分摊
        sh, acc = [0.0] * len(mono), 0.0
        for k in range(len(mono) - 1):
            if k in gaps:
                acc += deficit * raw[k] * (mono[k + 1][0] - mono[k][0]) / g_tot
            sh[k + 1] = acc
        mono = [(x, v + s, rb) for (x, v, rb), s in zip(mono, sh)]

    factors = []
    n_over = n_seg = 0
    for k in pairs:
        (x0, y0, _), (x1, y1, g1) = mono[k], mono[k + 1]
        raw_k = (y1 - y0) / (x1 - x0)
        if g1:  # 间隙段:拉静音无伤,不钳,不计超限统计
            s = float(np.clip(raw_k, 0.2, 5.0))
        else:
            n_seg += 1
            n_over += abs(raw_k - 1) > E_FACTOR_MAX
            s = float(np.clip(raw_k, 1 - E_FACTOR_MAX, 1 + E_FACTOR_MAX))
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
    extra = f" 赤字{deficit:.2f}s分摊{len(gaps)}处真气口" if deficit > 1e-3 and g_tot > 0 else ""
    print(f"[E] 板眼移植 {len(z)/SR44:.2f}s 锁模板{d_tpl:.2f}s 因子±15%超限段{n_over}/{n_seg}"
          f"({n_over / max(n_seg, 1):.0%}——持续>30% 回 C 步收紧句级 rate){extra} → {path}(QC 基件)")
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
           gen_words_path: str, cache: str, text_file: str) -> bool:
    """voice_qc 闸门(2026-09-08 重构:原九指标对断裂/扭曲/气口/段间电平四维全盲,
    9/9 PASS 与人耳崩坏并存):断裂绝对线+字级扭曲暴力度+气口结构+段间电平+
    DNSMOS 成品底线。PASS 出厂,FAIL 拒出厂(报告落盘,SaaS 接口读 json)。
    2026-09-09 接机判面板(试金石三件):四产物×三指标每步增量定位劣化层,
    面板 FAIL=拒出厂,定位层=闭环定向重跑起点。"""
    import voice_qc
    res = voice_qc.compare(final_path, template_wav, tpl_words_path, dns_base=dns_base,
                           gen_words_json=gen_words_path)
    ok = voice_qc.report(res)
    pres = voice_qc.panel(cache, text_file)
    ok = ok and pres['ok']
    with open(os.path.join(cache, 'qc_report.json'), 'w') as f:
        json.dump({'checks': [{'name': n, 'value': v, 'pass': bool(o), 'rule': r}
                              for n, v, o, r in res['checks']],
                   'panel': {'ok': pres['ok'], 'bad_steps': pres['bad_steps'],
                             'cer': pres['cer'], 'utmos': pres['utmos'], 'timbre': pres['timbre']},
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
    if sprime:  # 换色缓存必须绑定当前 gen(错源→E 步任意拉伸,2026-09-09 事故)
        try:
            src_md5 = json.load(open(os.path.join(cache, 'sprime.src.json')))['gen_md5']
        except (OSError, KeyError, json.JSONDecodeError):
            src_md5 = None
        if src_md5 != _md5(cached('gen.wav')):
            print('[D] 换色缓存与当前 gen 错源,作废重跑')
            sprime = None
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
                    cached('gen_words.json'), cache, text_file)
        print(f"[完成] {'出厂:' + final if ok else '拒出厂,报告见上'}")
        sys.exit(0 if ok else 1)
    print(f"[完成] 至 {step_to} 步,产物在 {cache}/")


if __name__ == '__main__':
    main()
