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
    'break_ratio': 0.3,  # 板眼:断裂 ≤max(10, 模板口径30%)
    'tail_db': 1.5,      # 杂音尾音:字尾4-8kHz绝对能量偏差≤±1.5dB(星爷v4事故标定)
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


def measure(path: str) -> dict:
    y = load(path)
    f0, hnr = f0_hnr(y)
    return {
        'dur': len(y) / SR, 'f0': f0, 'hnr': hnr,
        'jitter': jitter(y), 'hf': hf_ratio(y), 'dyn': dynamic_range_db(y),
    }


def compare(audio: str, template: str, words_json: str | None = None,
            dns_base: str | None = None) -> dict:
    """全指标测量 + 相对模板规则判定。words_json=模板字级时间戳(板眼句读排除用)。

    dns_base=DNSMOS 基件(微移前中间件,缺省=成品自身)。jitter 注入与 DNSMOS
    物理反相关(DNSMOS 把周期抖动计为失真,人耳计为自然——真唱腔 OVRL 也不高),
    故音质指标在微移前工位测,自然度指标(jitter/HF)在成品工位测。"""
    a, t = measure(audio), measure(template)
    a['dnsmos'], t['dnsmos'] = dnsmos(load(dns_base or audio)), dnsmos(load(template))

    pause_centers = []
    if words_json:
        w = json.load(open(words_json))
        pause_centers = [w[i]['end'] + (w[i + 1]['start'] - w[i]['end']) / 2
                         for i in range(len(w) - 1) if w[i + 1]['start'] - w[i]['end'] >= 0.12]
    a['breaks'] = breaks(load(audio), pause_centers)
    t['breaks'] = breaks(load(template), pause_centers)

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
         len(a['breaks']) <= max(10, len(t['breaks']) * (1 + RULES['break_ratio'])),
         f"≤max(10,模板+{RULES['break_ratio'] * 100:.0f}%)"),
        ('板眼 动态范围', f"{a['dyn']:.1f}dB/模板{t['dyn']:.1f}dB={a['dyn'] / t['dyn']:.2f}",
         a['dyn'] >= t['dyn'] * RULES['dyn_ratio'], f"≥模板{RULES['dyn_ratio'] * 100:.0f}%"),
        ('音质 DNSMOS OVRL', f"{a['dnsmos']['OVRL']:.2f} vs 模板{t['dnsmos']['OVRL']:.2f}"
         f"(差{a['dnsmos']['OVRL'] - t['dnsmos']['OVRL']:+.2f},基件:{dns_base or '成品'})",
         a['dnsmos']['OVRL'] >= t['dnsmos']['OVRL'] - RULES['dnsmos_gap'],
         f"≥模板-{RULES['dnsmos_gap']}"),
    ]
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
    ap.add_argument('audio', help='待测音频 wav')
    ap.add_argument('--template', help='模板 wav(相对比基准;缺省只出绝对指标)')
    ap.add_argument('--words', help='模板字级时间戳 json(板眼句读排除;可选)')
    ap.add_argument('--dns-base', dest='dns_base',
                    help='DNSMOS 基件(微移前中间件;缺省=成品自身)')
    ap.add_argument('--json', dest='json_out', help='机判结果另存 json(SaaS 接口)')
    args = ap.parse_args()

    if not args.template:
        m = measure(args.audio)
        m['dnsmos'] = dnsmos(load(args.audio))
        print(json.dumps(m, ensure_ascii=False, indent=1, default=str))
        return

    res = compare(args.audio, args.template, args.words, args.dns_base)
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
