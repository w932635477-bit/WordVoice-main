# -*- coding: utf-8 -*-
"""voice_qc —— 声音质量监控(2026-09-08 建,星爷四症状链定稿的规则集)。

SaaS 质检位:管线末端出厂闸门,也可独立 CLI 对任意音频+模板出机判报告。
五症状 → 指标映射(全部同链路相对模板比,绝对分不跨风格比):
  发尖 → F0 音区偏差(半音;v1 选窗事故的教训,必须有 F0 维)
  发哑 → HNR 洁净度(dB)
  发飘 → 声门级 jitter(Periodic,cc 口径,Pitch 对象 10ms 帧平滑测不出)
        + 高频能量占比(>4kHz/全带,有声帧中位)
  板眼 → 时长锁定 + 断裂处数(需模板字级时间戳排除句读)+ 动态范围保持
  音质 → DNSMOS OVRL 回归(微软官方 onnx,本地)

用法:
  python voice_qc.py <audio.wav> --template <tpl.wav> [--words tpl_words.json]
                     [--json out.json] [--gate-only]
无 --template 时只出绝对指标(F0/HNR/jitter/HF/DNSMOS),不判 PASS/FAIL。
"""
import argparse
import json
import os
import re

import librosa
import numpy as np
import parselmouth
import soundfile as sf
from parselmouth.praat import call

SR = 24000
DNSMOS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints', 'dnsmos')

# 规则线(星爷用例标定;同链路相对比,跨素材需重标定则改这里)
RULES = {
    'f0_st': 0.5,        # 发尖:F0 音区偏差 ≤0.5 半音
    'hnr_db': 5.0,       # 发哑:HNR ≥5dB
    'jitter_ratio': 0.7, # 发飘:jitter ≥模板 70%(注入微扰可救,见 fix_drift)
    'hf_ratio': 0.8,     # 发飘:高频占比 ≥模板 80%
    'dur_dev': 0.02,     # 板眼:总时长偏差 ≤2%(锁模板)
    'dyn_ratio': 0.6,    # 板眼:动态范围 ≥模板 60%
    'dnsmos_gap': 0.15,  # 音质:DNSMOS OVRL ≥模板-0.15
    'tail_db': 1.5,      # 杂音尾音:字尾4-8kHz绝对能量偏差≤±1.5dB(星爷v4事故标定)
    # 2026-09-08 架构修复新增:9/9 PASS 与人耳崩坏并存实证了原闸门盲区,以下四维
    # 与用户历史判听对齐标定(已批件 driftfix_hifi 过 / 崩坏件拒,断点见各注释)
    'break_abs': 6,           # 板眼:断裂绝对线(已批3/崩坏9;原相对线对模板口径40恒放行)
    'warp_gate': 0.32,        # 板眼:字级扭曲暴力度(已批27.3%/崩坏37.7%,因子<0.67或>1.5)
    'pause_margin': 30,      # 板眼:成品气口≤模板+30(-42dB≥80ms口径;2026-09-08 复校:已批39/
                              # 崩坏40 无区分度,数量不是质量载体;新链删样本+-36dB包络门限暴露
                              # 字间自然衰减真空(32处,听感软过渡)。降级为灾难防线(50+级切碎),
                              # 连贯性由断裂绝对线+删样本式气口移植保障)
    'seg_jump_margin': 48,   # 电平:相邻有声段RMS跳变>3dB处数≤模板+48(已批实测59,竹板段间
                              # 能量跳变是材性;新链响度归一+包络移植后33,优于已批——防极端
                              # 拼接未归一类劣化)
    'dnsmos_final_gap': 0.25, # 音质:成品DNSMOS底线(防2.0级崩;机判对听感敏感度有限,纯底线)
    'dnsmos_final_abs': 2.2,
    # 2026-09-09 机判面板(试金石三件全过:三指标与人耳裁决同向,E 步单步 -1.0 MOS
    # 精确命中缓存错源根因层,且抓住 DNSMOS 盲区——DNSMOS 给崩坏件 2.84 还超模板)。
    # CER 有方言噪声底(山东口音 SenseVoice 转写天然错~14%)→ 只用增量不用绝对线;
    # UTMOS 绝对分不跨风格(模板原声才 2.05)→ 同链路相对比。
    'cer_step': 0.03,       # 面板:CER 每步增量 ≤3pp(错源事故 E 步 +3.1pp;好链预期 <1pp)
    'cer_total': 0.05,      # 面板:CER gen→final 总增量 ≤5pp(错源事故 6.2pp)
    'utmos_step': 0.5,      # 面板:UTMOS 每步跌幅 ≤0.5(错源事故 E 步 -1.0;F 步注入
                            # jitter 设计内跌~0.35,jitter 与音质指标物理反相关)
    'timbre_floor': 0.5,    # 面板:换色后音色相似 ≥0.5(未换色~0.14;模板自比 0.92 天花板)
    'timbre_drop': 0.15,    # 面板:final vs sprime 音色跌幅 ≤0.15(板眼/微移不得丢音色)
}


def load(path: str) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR)
    return y


def f0_hnr(y: np.ndarray) -> tuple:
    """F0 均值 + HNR 中位(Harmonicity cc 全曲一次,数组过滤静音占位)。"""
    snd = parselmouth.Sound(y.astype(np.float64), SR)
    f0 = call(call(snd, "To Pitch", 0.01, 75, 500), "Get mean", 0, 0, "Hertz")
    h = call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 4.5)
    v = h.as_array().ravel()
    v = v[v > -10]  # -10 以下=无声段占位
    return f0, float(np.median(v))


def jitter(y: np.ndarray) -> float:
    """声门级 local jitter %(PointProcess periodic,cc——绕开 Pitch 帧平滑)。"""
    snd = parselmouth.Sound(y.astype(np.float64), SR)
    pp = call(snd, "To PointProcess (periodic, cc)", 75, 500)
    return call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3) * 100


def hf_ratio(y: np.ndarray) -> float:
    """>4kHz 能量占全带比,有声帧(能量>P30)中位。"""
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
    fr = librosa.fft_frequencies(sr=SR, n_fft=2048)
    tot = S.sum(axis=0) + 1e-12
    voiced = tot > np.percentile(tot, 30)
    return float(np.median(S[fr > 4000].sum(axis=0)[voiced] / tot[voiced]))


def dynamic_range_db(y: np.ndarray) -> float:
    """有声段动态范围:P95/P50 能量差(dB)。压缩=范围塌。"""
    e = librosa.feature.rms(y=y, frame_length=512, hop_length=int(0.025 * SR))[0]
    e = e[e > np.percentile(e, 20)]
    return float(10 * np.log10(np.percentile(e, 95) / np.percentile(e, 50)))


def tail_band_db(y: np.ndarray, tails: list) -> float | None:
    """字尾 60-210ms 窗 4-8kHz 绝对能量(全曲 P95 能量归一 dB,中位)。
    杂音尾音指标:激励器/微移在低响度尾音注入过量高频时抬升。"""
    if not tails:
        return None
    ref = 10 * np.log10(np.percentile(
        np.convolve(y ** 2, np.ones(600) / 600, 'same'), 95) + 1e-12)
    fr = librosa.fft_frequencies(sr=SR, n_fft=512)
    vals = []
    for a, b in tails:
        seg = y[int(a * SR):int(b * SR)]
        if len(seg) < 512:
            continue
        S = np.abs(librosa.stft(seg, n_fft=512, hop_length=128)) ** 2
        vals.append(10 * np.log10(S[(fr > 4000) & (fr < 8000)].sum() + 1e-12) - ref)
    return float(np.median(vals)) if vals else None


def breaks(y: np.ndarray, pause_centers: list) -> list:
    """断裂检测:RMS 骤降-恢复模式(diag6 口径),排除模板句读中心 0.15s 内。"""
    x = y / (np.abs(y).max() + 1e-9)
    rms = librosa.feature.rms(y=x, frame_length=512, hop_length=int(0.025 * SR))[0]
    raw = []
    for i in range(len(rms) - 40):
        t = i * 0.025
        if rms[i] > 0.15 and rms[i + 3] < rms[i] * 0.25 and rms[i + 40] > 0.1:
            if all(abs(t - pc) > 0.15 for pc in pause_centers):
                raw.append(t)
    agg = []
    for t in raw:  # 0.5s 聚合
        if not agg or t - agg[-1] > 0.5:
            agg.append(t)
    return agg


def pauses(y: np.ndarray, thresh_db: float = -42.0, min_gap: float = 0.08) -> list:
    """静音断口(≥min_gap 秒)→ [(中心, 时长)]。气口结构指标用:断裂测骤降模式,
    气口测真空静音——连唱体材被句读切碎时断口数暴涨(模板11/崩坏40)。"""
    rms = librosa.feature.rms(y=y, frame_length=int(0.05 * SR), hop_length=int(0.025 * SR))[0]
    db = 20 * np.log10(rms + 1e-9)
    silent = db < thresh_db
    out, start = [], None
    for i, s in enumerate(silent):
        if s and start is None:
            start = i
        elif not s and start is not None:
            if (i - start) * 0.025 >= min_gap:
                out.append(((start + i) / 2 * 0.025, (i - start) * 0.025))
            start = None
    if start is not None and (len(silent) - start) * 0.025 >= min_gap:
        out.append(((start + len(silent)) / 2 * 0.025, (len(silent) - start) * 0.025))
    return out


def seg_level_jumps(y: np.ndarray, ps: list, thresh_db: float = 3.0) -> int:
    """相邻有声段 RMS 差 >thresh_db 计数:段间电平忽大忽小(拼接未归一/包络移植失效)。"""
    if not ps:
        return 0
    bounds = sorted({0.0, len(y) / SR} | {b for c, d in ps for b in (c - d / 2, c + d / 2)})
    lv = []
    for a, b in zip(bounds, bounds[1:]):
        seg = y[int(a * SR):int(b * SR)]
        if len(seg) < int(0.15 * SR):
            continue
        lv.append(10 * np.log10(np.mean(seg ** 2) + 1e-12))
    return sum(1 for x, z in zip(lv, lv[1:]) if abs(z - x) > thresh_db)


def warp_violence(gen_words_json: str, tpl_words_json: str) -> float | None:
    """E 步字级时长因子出界占比(<0.67 或 >1.5):不清晰/卡顿的直接载体。
    口径与 voice_clone._word_warp 一致(C 步自愈与 G 步闸门同尺;裁边后
    gen 轴→S' 轴的全局 scale≈1,直接字时长比)。"""
    try:
        gw, tw = json.load(open(gen_words_json)), json.load(open(tpl_words_json))
    except (OSError, json.JSONDecodeError):
        return None
    facs = np.array([(t['end'] - t['start']) / max(g['end'] - g['start'], 1e-3)
                     for g, t in zip(gw, tw)])
    return float(((facs < 0.67) | (facs > 1.5)).mean())


def dnsmos(y: np.ndarray) -> dict:
    """DNSMOS SIG/BAK/OVRL(官方 onnx 本地跑;绝对分仅同链路可比)。"""
    import onnxruntime as ort
    from scipy.signal import resample_poly
    sess = ort.InferenceSession(os.path.join(DNSMOS_DIR, 'sig_bak_ovr.onnx'))
    p808 = ort.InferenceSession(os.path.join(DNSMOS_DIR, 'model_v8.onnx'))
    x16 = resample_poly(y.astype(np.float32), 1, SR // 16000)
    poly = {'sig': np.poly1d([-0.08365, 1.1314, 0.0181]),
            'bak': np.poly1d([-0.0677, 1.1155, 0.046]),
            'ovr': np.poly1d([-0.0677, 1.1155, 0.046])}
    # ponytail: polyfit 校准系数取官方 dnsmos_local.py,首跑已对齐 API 分
    sigs, baks, ovrs, p808s = [], [], [], []
    seg_len = 16000 * 9 + 160  # 9.01s 官方段长
    for i in range(0, max(1, len(x16) - seg_len + 1), 16000):
        seg = x16[i:i + seg_len]
        if len(seg) < seg_len:
            seg = np.pad(seg, (0, seg_len - len(seg)))
        raw = {'input_1': seg[np.newaxis, :].astype(np.float32)}
        out = sess.run(None, raw)[0][0]
        sigs.append(poly['sig'](out[0])); baks.append(poly['bak'](out[1]))
        ovrs.append(poly['ovr'](out[2]))
        mel = librosa.feature.melspectrogram(y=seg[:-160], sr=16000, n_fft=320,
                                             hop_length=160, n_mels=120, fmin=0,
                                             fmax=8000).T[:900]  # p808 固定 900 帧
        mel_input = np.tanh((librosa.power_to_db(mel, amin=1e-10) + 40) / 40).astype(np.float32)
        p808s.append(p808.run(None, {'input_1': mel_input[np.newaxis]})[0][0][0])
    return {'SIG': float(np.mean(sigs)), 'BAK': float(np.mean(baks)),
            'OVRL': float(np.mean(ovrs)), 'P808': float(np.mean(p808s))}


# ---------- 机判面板三件(2026-09-09 试金石通过后接入;全部懒加载,不面板不付费) ----------

def _edit_dist(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


_asr = None  # (AutoModel, rich_transcription_postprocess)


def cer(path: str, ref_text: str) -> float:
    """SenseVoice 转写 vs 参考文本的 CER。方言噪声底~14%,面板只消费增量口径。"""
    global _asr
    if _asr is None:
        from funasr import AutoModel
        from funasr.utils.postprocess_utils import rich_transcription_postprocess
        _asr = (AutoModel(model='iic/SenseVoiceSmall', device='cpu', disable_update=True),
                rich_transcription_postprocess)
    res = _asr[0].generate(input=path, cache={}, language='zh', use_itn=True, batch_size_s=60)
    cjk = lambda s: re.sub(r'[^一-鿿]', '', s)
    return _edit_dist(cjk(_asr[1](res[0]['text'])), cjk(ref_text)) / max(len(cjk(ref_text)), 1)


_um = None  # utmosv2 model


def utmos(path: str) -> float:
    """UTMOSv2 无参考 MOS(本地 fusion_stage3,818MB)。绝对分不跨风格,同链路相对比。
    multi-spec 分支每次随机取 ~4s 窗(源码 select_random_start,不分 train/valid),
    单次调用=抽签(实测 71s 文件同文件漂 0.34→1.36);num_repetitions=10 取均值压稳。"""
    global _um
    if _um is None:
        os.environ['HF_ENDPOINT'] = 'https://huggingface.co'  # hf-mirror 实测不可达,直连
        import utmosv2
        _um = utmosv2.create_model(device='cpu')  # predict 是 keyword-only:data=/sr=/device=
    y, sr = sf.read(path, dtype='float32')
    if y.ndim > 1:
        y = y.mean(axis=1)
    return float(_um.predict(data=y, sr=sr, device='cpu', num_repetitions=10))


_spk, _spk_ref = None, None  # wespeaker 模型, (ref_path, ref_embedding)


def timbre_cos(path: str, ref_path: str) -> float:
    """WeSpeaker CAM+(20 万小时中文)音色余弦相似 vs 换色目标参考音。"""
    global _spk, _spk_ref
    if _spk is None:
        import wespeaker
        _spk = wespeaker.load_model('campplus')
    if _spk_ref is None or _spk_ref[0] != ref_path:
        _spk_ref = (ref_path, np.asarray(_spk.extract_embedding(ref_path)).ravel())
    e, r = np.asarray(_spk.extract_embedding(path)).ravel(), _spk_ref[1]
    return float(np.dot(e, r) / (np.linalg.norm(e) * np.linalg.norm(r) + 1e-9))


PANEL_STEPS = {'gen.wav': 'C生成', 'sprime.wav': 'D换色', 'aligned.wav': 'E板眼', 'final.wav': 'F成品'}


def panel(cache: str, text_file: str) -> dict:
    """机判面板:四产物 × 三指标(CER/UTMOS/音色)+ 每步增量 → 劣化层定位。
    定位即闭环重跑起点(bad_step X → `--from X --to G` 定向重跑,免全链)。
    ref.wav=音色基准(A 步选窗=换色目标);缺产物测到哪算哪(--to E 时无 final)。"""
    with open(text_file) as f:
        ref_text = f.read()
    ref_wav = os.path.join(cache, 'ref.wav')
    names = [n for n in PANEL_STEPS if os.path.exists(os.path.join(cache, n))]
    cer_v = {n: cer(os.path.join(cache, n), ref_text) for n in names}
    um_v = {n: utmos(os.path.join(cache, n)) for n in names}
    tc_v = {n: timbre_cos(os.path.join(cache, n), ref_wav) for n in names}

    print('=' * 62)
    print('机判面板(内容CER / 音质UTMOS / 音色WeSpeaker vs ref)')
    print('=' * 62)
    deltas = {}  # (从,到) -> (Δcer_pp, Δutmos);D 步起判音色
    for i, n in enumerate(names):
        dc, du, mark = '—', '—', ''
        if i:
            p = names[i - 1]
            dc = f"{(cer_v[n] - cer_v[p]) * 100:+.1f}pp"
            du = f"{um_v[n] - um_v[p]:+.2f}"
            deltas[(p, n)] = (cer_v[n] - cer_v[p], um_v[n] - um_v[p])
            mark = f"  ← 劣化层 {PANEL_STEPS[n][0]}" if (cer_v[n] - cer_v[p]) > RULES['cer_step'] \
                or (um_v[p] - um_v[n]) > RULES['utmos_step'] else ''
        print(f"{PANEL_STEPS[n]:<5}{n:<11} CER {cer_v[n]:>5.1%}  UTMOS {um_v[n]:.3f}  "
              f"音色 {tc_v[n]:.3f}  步增量 {dc}/{du}{mark}")

    checks = [
        ('面板 CER总增量', f"{(cer_v[names[-1]] - cer_v[names[0]]) * 100:+.1f}pp"
         f"({names[0]}→{names[-1]})",
         cer_v[names[-1]] - cer_v[names[0]] <= RULES['cer_total'],
         f"≤{RULES['cer_total'] * 100:.0f}pp"),
        ('面板 CER步增量', f"max {max(d[0] for d in deltas.values()) * 100:+.1f}pp"
         if deltas else '—',
         all(d[0] <= RULES['cer_step'] for d in deltas.values()) if deltas else True,
         f"每步≤{RULES['cer_step'] * 100:.0f}pp"),
        ('面板 UTMOS步跌幅',
         f"max -{max(-d[1] for d in deltas.values()):.2f}" if deltas else '—',
         all(-d[1] <= RULES['utmos_step'] for d in deltas.values()) if deltas else True,
         f"每步跌≤{RULES['utmos_step']}"),
    ]
    tc_after = [tc_v[n] for n in names if n != 'gen.wav']
    checks.append(('面板 换色音色', f"min {min(tc_after):.3f}(gen 未换色 {tc_v[names[0]]:.3f} 供参照)",
                   min(tc_after) >= RULES['timbre_floor'], f"≥{RULES['timbre_floor']}"))
    if 'sprime.wav' in tc_v and 'final.wav' in tc_v:
        checks.append(('面板 音色保持', f"final {tc_v['final.wav']:.3f} vs sprime {tc_v['sprime.wav']:.3f}"
                       f"({tc_v['final.wav'] - tc_v['sprime.wav']:+.3f})",
                       tc_v['final.wav'] - tc_v['sprime.wav'] >= -RULES['timbre_drop'],
                       f"跌幅≤{RULES['timbre_drop']}"))
    for name, val, ok, rule in checks:
        print(f"{'✅' if ok else '❌'} {name:<13} {val:<38} 规则:{rule}")
    bad = [PANEL_STEPS[b][0] for (a, b), d in deltas.items()
           if d[0] > RULES['cer_step'] or -d[1] > RULES['utmos_step']]
    ok = all(c[2] for c in checks)
    if not ok and bad:
        print(f"定位:劣化层 {'/'.join(sorted(set(bad)))} → 建议 --from {'/'.join(sorted(set(bad)))} --to G 定向重跑")
    print(f"面板结论:{'PASS' if ok else 'FAIL'}")
    return {'ok': ok, 'bad_steps': sorted(set(bad)), 'cer': cer_v, 'utmos': um_v, 'timbre': tc_v,
            'checks': checks}


def measure(path: str) -> dict:
    y = load(path)
    f0, hnr = f0_hnr(y)
    return {
        'dur': len(y) / SR, 'f0': f0, 'hnr': hnr,
        'jitter': jitter(y), 'hf': hf_ratio(y), 'dyn': dynamic_range_db(y),
    }


def compare(audio: str, template: str, words_json: str | None = None,
            dns_base: str | None = None, gen_words_json: str | None = None) -> dict:
    """全指标测量 + 相对模板规则判定。words_json=模板字级时间戳(板眼句读排除用)。

    dns_base=DNSMOS 基件(微移前中间件,缺省=成品自身)。jitter 注入与 DNSMOS
    物理反相关(DNSMOS 把周期抖动计为失真,人耳计为自然——真唱腔 OVRL 也不高),
    故音质指标在微移前工位测,自然度指标(jitter/HF)在成品工位测。
    gen_words_json=生成轴字时间戳(字级扭曲暴力度用,C 步自愈与闸门同尺)。"""
    a, t = measure(audio), measure(template)
    a['dnsmos'], t['dnsmos'] = dnsmos(load(dns_base or audio)), dnsmos(load(template))
    a['dnsmos_final'] = dnsmos(load(audio))

    pause_centers = []
    if words_json:
        w = json.load(open(words_json))
        pause_centers = [w[i]['end'] + (w[i + 1]['start'] - w[i]['end']) / 2
                         for i in range(len(w) - 1) if w[i + 1]['start'] - w[i]['end'] >= 0.12]
    a['breaks'] = breaks(load(audio), pause_centers)
    t['breaks'] = breaks(load(template), pause_centers)
    a['pauses'] = pauses(load(audio))
    t['pauses'] = pauses(load(template))
    a['seg_jumps'] = seg_level_jumps(load(audio), a['pauses'])
    t['seg_jumps'] = seg_level_jumps(load(template), t['pauses'])
    warp = warp_violence(gen_words_json, words_json) if gen_words_json and words_json else None

    checks = [
        ('发尖 F0音区偏差', f"{12 * np.log2(a['f0'] / t['f0']):+.2f}st",
         abs(12 * np.log2(a['f0'] / t['f0'])) <= RULES['f0_st'], f"|Δ|≤{RULES['f0_st']}st"),
        ('发哑 HNR洁净度', f"{a['hnr']:.1f}dB(模板{t['hnr']:.1f})",
         a['hnr'] >= RULES['hnr_db'], f"≥{RULES['hnr_db']}dB"),
        ('发飘 jitter声门级', f"{a['jitter']:.2f}%(模板{t['jitter']:.2f},"
         f"恢复{a['jitter'] / t['jitter'] * 100:.0f}%)",
         a['jitter'] >= t['jitter'] * RULES['jitter_ratio'], f"≥模板{RULES['jitter_ratio'] * 100:.0f}%"),
        ('发飘 高频占比', f"{a['hf']:.3f}(模板{t['hf']:.3f},{a['hf'] / t['hf'] * 100:.0f}%)",
         a['hf'] >= t['hf'] * RULES['hf_ratio'], f"≥模板{RULES['hf_ratio'] * 100:.0f}%"),
        ('板眼 时长锁定', f"{a['dur']:.2f}s vs 模板{t['dur']:.2f}s"
         f"(偏差{abs(a['dur'] - t['dur']) / t['dur'] * 100:.1f}%)",
         abs(a['dur'] - t['dur']) <= t['dur'] * RULES['dur_dev'], f"≤{RULES['dur_dev'] * 100:.0f}%"),
        ('板眼 断裂处数', f"{len(a['breaks'])}处(模板自身口径{len(t['breaks'])})"
         f"{'@' + ','.join(f'{x:.0f}s' for x in a['breaks'][:8]) if a['breaks'] else ''}",
         len(a['breaks']) <= RULES['break_abs'],
         f"≤{RULES['break_abs']}(绝对线;原相对线对连唱模板恒放行)"),
        ('板眼 动态范围', f"{a['dyn']:.1f}dB/模板{t['dyn']:.1f}dB={a['dyn'] / t['dyn']:.2f}",
         a['dyn'] >= t['dyn'] * RULES['dyn_ratio'], f"≥模板{RULES['dyn_ratio'] * 100:.0f}%"),
        ('音质 DNSMOS OVRL', f"{a['dnsmos']['OVRL']:.2f} vs 模板{t['dnsmos']['OVRL']:.2f}"
         f"(差{a['dnsmos']['OVRL'] - t['dnsmos']['OVRL']:+.2f},基件:{dns_base or '成品'})",
         a['dnsmos']['OVRL'] >= t['dnsmos']['OVRL'] - RULES['dnsmos_gap'],
         f"≥模板-{RULES['dnsmos_gap']}"),
        ('音质 DNSMOS成品底线', f"{a['dnsmos_final']['OVRL']:.2f} vs 模板{t['dnsmos']['OVRL']:.2f}",
         a['dnsmos_final']['OVRL'] >= max(RULES['dnsmos_final_abs'],
                                          t['dnsmos']['OVRL'] - RULES['dnsmos_final_gap']),
         f"≥max({RULES['dnsmos_final_abs']},模板-{RULES['dnsmos_final_gap']})"),
        ('板眼 气口结构', f"成品{len(a['pauses'])}处/共{sum(d for _, d in a['pauses']):.1f}s"
         f" vs 模板{len(t['pauses'])}处/共{sum(d for _, d in t['pauses']):.1f}s(-42dB≥80ms)",
         len(a['pauses']) <= len(t['pauses']) + RULES['pause_margin'],
         f"≤模板+{RULES['pause_margin']}"),
        ('电平 段间跳变', f"{a['seg_jumps']}处>3dB(模板自身{t['seg_jumps']})",
         a['seg_jumps'] <= t['seg_jumps'] + RULES['seg_jump_margin'],
         f"≤模板+{RULES['seg_jump_margin']}"),
    ]
    if warp is not None:
        checks.append(('板眼 字级扭曲暴力度', f"{warp:.1%}(因子<0.67或>1.5)",
                       warp <= RULES['warp_gate'], f"≤{RULES['warp_gate'] * 100:.0f}%"))
    if words_json:  # 杂音尾音指标(需模板字轴定位尾音窗)
        w = json.load(open(words_json))
        tails = [(x['end'] + 0.06, x['end'] + 0.21) for x in w if x['end'] + 0.21 < len(load(template)) / SR]
        ta, tt = tail_band_db(load(audio), tails), tail_band_db(load(template), tails)
        if ta is not None and tt is not None:
            checks.append(('杂音尾音 字尾4-8k', f"{ta:.1f}dB vs 模板{tt:.1f}dB(偏{ta - tt:+.1f})",
                           abs(ta - tt) <= RULES['tail_db'], f"|Δ|≤{RULES['tail_db']}dB"))
    return {'audio': a, 'template': t, 'checks': checks}


def report(res: dict) -> bool:
    print('=' * 62)
    print('voice_qc 声音质量监控报告')
    print('=' * 62)
    for name, val, ok, rule in res['checks']:
        print(f"{'✅' if ok else '❌'} {name:<14} {val:<36} 规则:{rule}")
    n_fail = sum(1 for c in res['checks'] if not c[2])
    verdict = 'PASS —— 可出厂(人工抽检兜底)' if n_fail == 0 else f'FAIL —— {n_fail} 项不达标,禁止出厂'
    print('=' * 62)
    print(f'机判结论:{verdict}')
    return n_fail == 0


def main():
    ap = argparse.ArgumentParser(description='声音质量监控(SaaS 质检位)')
    ap.add_argument('audio', nargs='?', help='待测音频 wav(--panel 模式免)')
    ap.add_argument('--template', help='模板 wav(相对比基准;缺省只出绝对指标)')
    ap.add_argument('--words', help='模板字级时间戳 json(板眼句读排除;可选)')
    ap.add_argument('--dns-base', dest='dns_base',
                    help='DNSMOS 基件(微移前中间件;缺省=成品自身)')
    ap.add_argument('--gen-words', dest='gen_words',
                    help='生成轴字时间戳 json(字级扭曲暴力度指标;可选)')
    ap.add_argument('--panel', dest='panel_dir',
                    help='机判面板模式:管线 cache 目录(四产物×三指标+劣化层定位)')
    ap.add_argument('--ref-text', dest='ref_text', help='CER 参考文本 txt(面板模式必填)')
    ap.add_argument('--json', dest='json_out', help='机判结果另存 json(SaaS 接口)')
    args = ap.parse_args()

    if args.panel_dir:
        if not args.ref_text:
            ap.error('--panel 需要 --ref-text')
        pres = panel(args.panel_dir, args.ref_text)
        raise SystemExit(0 if pres['ok'] else 1)

    if not args.template:
        m = measure(args.audio)
        m['dnsmos'] = dnsmos(load(args.audio))
        print(json.dumps(m, ensure_ascii=False, indent=1, default=str))
        return

    res = compare(args.audio, args.template, args.words, args.dns_base, args.gen_words)
    ok = report(res)
    if args.json_out:
        slim = {'checks': [{'name': n, 'value': v, 'pass': bool(o), 'rule': r}
                           for n, v, o, r in res['checks']],
                'verdict': 'PASS' if ok else 'FAIL',
                'audio': {k: v for k, v in res['audio'].items() if k != 'dnsmos'},
                'audio_dnsmos': res['audio']['dnsmos']}
        with open(args.json_out, 'w') as f:
            json.dump(slim, f, ensure_ascii=False, indent=1)
        print(f"[json] {args.json_out}")
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
