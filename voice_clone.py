# -*- coding: utf-8 -*-
"""图模式全链管线(dialect-voice-clone-flow.mmd 正身):模板音色 × 方言读音 × 模板板眼。

用法:
  python voice_clone.py <template.wav> <text.txt> <dialect_id> [选项]
  --from A --to G  步骤区间(默认 A 到 G 全链);--force 忽略缓存重跑;--cpu Seed-VC 退 CPU

七步(2026-09-08 实测验证链定稿,星爷用例九指标 9/9 PASS):
  A 模板资产:双条件选窗(HNR 最高 + F0 音区 ±2st,12s 滑窗)→ 干净参考音 44.1k
  B 字级标注:MMSFA 对齐模板 → tpl_words.json(板眼轴;文本须与音频严格配套)
  C 方言生成:CV3 API 分句生成→拼接;MMSFA 对齐拼接件 → gen_words.json
  D 换音色:Seed-VC(源=C 方言版,目标=A 参考音)F0 闭环 semi-tone-shift ≤3 轮(MPS)
  E 板眼移植:层2 PSOLA@44.1k 字级 DurationTier 时长锁模板 + 能量包络移植(=QC 基件)
  F 发飘修复:门控 OU 微移 σ92 + 包络跟随激励(jitter 恢复至模板 70%+)
  G 质检闸门:voice_qc 九指标;DNSMOS 以 E 步基件测(微移与 DNSMOS 物理反相关),自然度以成品测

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
from scipy.signal import butter, lfilter, sosfilt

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


def step_c(text: str, api: dict, cache: str) -> list:
    """CV3 分句生成→拼接,MMSFA 标注拼接件(层2 的生成轴)。
    切分优先级:文本行(数来宝行=自然句界)> 标点 > 100字块兜底。
    实测(2026-09-08):DashScope >150 字整篇调用不可靠——290字截断成2.41s或直接被拦,
    单句 ≤100 字稳定(~200ms/字);分句拼接即验证链 gen2_lines 的原始做法。"""
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    if len(lines) <= 1:
        lines = [s + t for s, t in re.findall(r'([^。!?;!?;,]*)([。!?;!?;,]?)', text) if s.strip()]
    chunks = [c for s in lines for c in ([s] if len(s) <= 100 else
                                         [s[i:i + 100] for i in range(0, len(s), 100)])]
    pieces = [synth_api(c, api) for c in (chunks or [text])]
    gen = np.concatenate(pieces)
    path = os.path.join(cache, 'gen.wav')
    sf.write(path, gen, SR24)
    print(f"[C] CV3 分句{len(pieces)}段 → {path} {len(gen)/SR24:.2f}s")
    return step_b(path, text, cache, 'gen')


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
    根除块式变速的相邻块跳变;能量包络时间等效移植。输出=QC 基件(DNSMOS 在微移前测)。"""
    if len(tpl_words) != len(gen_words):
        print(f"[E] 警告:字数不等 模板{len(tpl_words)}/生成{len(gen_words)},取短者对齐")
    y, _ = librosa.load(sprime_path, sr=SR44)
    scale = len(y) / SR44 / (gen_words[-1]['end'] + 0.05)  # gen 轴 → S' 轴微校正
    d_tpl = len(tpl_y) / SR44

    pts = [(0.0, 0.0)]
    for g, t in zip(gen_words, tpl_words):
        pts.append((g['start'] * scale, t['start']))
        pts.append((g['end'] * scale, t['end']))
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

    # 能量包络移植(时间等效:hop 10ms@SR44,0.1s 平滑,GAIN_RANGE 同源)
    hop = int(0.01 * SR44)
    g = librosa.feature.rms(y=z, frame_length=512, hop_length=hop)[0]
    t = librosa.feature.rms(y=tpl_y, frame_length=512, hop_length=hop)[0]
    m = min(len(g), len(t))
    ratio = (t[:m] / t.max()) / (g[:m] / (g.max() + 1e-9) + 1e-9)
    k = max(3, int(0.1 / (hop / SR44)) | 1)
    ratio = np.clip(np.convolve(np.pad(ratio, k // 2, mode='edge'), np.ones(k) / k, 'valid'), *GAIN_RANGE)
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


def step_f(src: str, dst: str, shift: int = 0) -> str:
    """发飘修复 v5:门控 OU 微移(有声段注入周期抖动,尾音/静音保原始相位)
    + 包络跟随激励(高频激励跟随局部响度,治 Seed-VC 过平滑的「发飘」)。
    激励增益随 D 步 shift 亮度补偿:下移 N st 频谱整体变暗,×2^(-shift/12) 对冲
    (shift=0 恒为标定值 0.42,星爷已批件口径不变)。"""
    y, _ = librosa.load(src, sr=SR44)
    n = len(y)
    t = np.arange(n) / SR44
    hop = int(0.025 * SR44)
    env_fr = np.sqrt(np.convolve(y ** 2, np.ones(hop) / hop, mode='same'))
    gate = np.clip(env_fr / (np.percentile(env_fr, 95) + 1e-9), 0, 1) ** 2.0

    k = (1 / SR44) / TAU
    d = lfilter([np.sqrt(k)], [1, -(1 - k)], np.random.default_rng(42).standard_normal(n)) * SIGMA_D * gate
    z = CubicSpline(t, y)(t + d).astype(np.float32)

    sos = butter(4, [2000 / (SR44 / 2), 8000 / (SR44 / 2)], btype='band', output='sos')
    exc = sosfilt(sos, np.tanh(z * 3))
    env_exc = np.sqrt(np.convolve(exc ** 2, np.ones(hop) / hop, 'same')) + 1e-9
    gain = EXC_GAIN * 2 ** (-shift / 12)
    mix = gain * exc * (env_fr / env_exc) * 0.5 * gate
    out = z + mix.astype(np.float32)

    peak = np.abs(out).max()
    if peak > 0.98:
        out = out / peak * 0.98
    sf.write(dst, out, SR44)
    print(f"[F] 发飘修复 → {dst}")
    return dst


def step_g(final_path: str, template_wav: str, tpl_words_path: str, dns_base: str, cache: str) -> bool:
    """voice_qc 九指标闸门:PASS 出厂,FAIL 拒出厂(报告落盘,SaaS 接口读 json)。"""
    import voice_qc
    res = voice_qc.compare(final_path, template_wav, tpl_words_path, dns_base=dns_base)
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
        step_c(text, api, cache)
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
    final = cached('final.wav') or (run('F') and step_f(aligned, os.path.join(cache, 'final.wav'), shift))
    if not final:
        sys.exit('成品缺失:先跑 F 步')

    if run('G'):
        ok = step_g(final, template_wav, cached('tpl_words.json'), aligned, cache)
        print(f"[完成] {'出厂:' + final if ok else '拒出厂,报告见上'}")
        sys.exit(0 if ok else 1)
    print(f"[完成] 至 {step_to} 步,产物在 {cache}/")


if __name__ == '__main__':
    main()
