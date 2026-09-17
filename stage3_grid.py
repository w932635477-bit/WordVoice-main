# -*- coding: utf-8 -*-
"""阶段3 网格变换路线(替代 track: 逐字 splice)。

设计见 docs/design/stage3-grid-transform-adr.md,执行计划 docs/plans/2026-09-13-grid-transform-plan.md。

链条:
  自由唱(全 mask) → MMSFA 提底稿 dur
    → 行总量 = 0.157·n + 0.081(有声口径),×1.2 过喂        [同文本时可直用模板实测值]
    → 行内 dur = 底稿相对结构缩放到行总量;行末字按【行长查表】取系数
    → bnd = 搬模板的行内停顿分布 + 行末模板档
    → eng/f0/tone = 中位数填充
    → 生成 → 裁边(峰值-60dB + 50ms 垫)

用法:
  .venv/bin/python stage3_grid.py smoke 5      # 单行冒烟(模板第5行,7字)
  .venv/bin/python stage3_grid.py full         # 全篇 37 行
"""
import json
import os
import sys

import numpy as np
import torch
import torchaudio

sys.path.append('.')
import stage3_star_dialect as s3  # noqa: E402

OUT = 'stage3_out/grid_out'
COND = 'stage3_out/star_cond.json'

# ---- 实测常数(Task 1,见 grid_fingerprint.json)----
GRID_K = 0.157          # s/字,【有声时长】口径(不是 span!)
GRID_B = 0.081
OVERFEED = 1.2          # 补实测 17% 系统性压缩
LAST_BOOST = {5: 1.14, 6: 1.15, 7: 1.62, 8: 1.50, 9: 1.29, 11: 1.49, 12: 1.53}
MASK_DUR, MASK_BND, MASK_TONE, MASK_ENG, MASK_F0 = 35, 5, 7, 20, 20
N_BND_BINS = 5


def boost_of(n: int) -> float:
    if n in LAST_BOOST:
        return LAST_BOOST[n]
    ks = sorted(LAST_BOOST)
    return LAST_BOOST[min(ks, key=lambda k: abs(k - n))]


def load_cond():
    return json.load(open(COND, encoding='utf-8'))


def star_medians(cond):
    last = [cond['bnd_idx'][hi - 1] for lo, hi in cond['lines']]
    return {
        'tone': int(np.median(cond['tone_idx'])),
        'eng': int(np.median(cond['eng_q'])),
        'f0': int(np.median(cond['f0_q'])),
        # 末字档 = 末字分布的众数(不是全体 bnd 的众数;两者不同:全体众数是 1,末字众数是 3)
        'last_bnd': int(np.bincount(last).argmax()),
    }


def bnd_profile(cond):
    """模板行内 bnd 的「相对位置 → 档位」剖面。

    用【分位映射】而不是【分箱取众数】:后者会把 86 个真停顿(b2+b3)全压成 b1,
    等于丢掉模板的节奏骨架(arb2 就是栽在这里)。分位映射保比例。
    返回 (sorted_pos, sorted_bnd) —— 按 pos 排序后的样本,供 bnd_for 查分位。
    """
    pos, val = [], []
    for lo, hi in cond['lines']:
        n = hi - lo
        for i in range(n - 1):
            pos.append(i / max(n - 2, 1))
            val.append(cond['bnd_idx'][lo + i])
    order = np.argsort(np.array(pos))
    return np.array(pos)[order], np.array(val)[order]


def bnd_for(n: int, prof, last_bnd: int):
    """给 n 个字铺 bnd:行内 m=n-1 个位置按分位从模板剖面取样,末位用行末档。"""
    pos_sorted, bnd_sorted = prof
    m = n - 1
    out = []
    for j in range(m):
        q = j / max(m - 1, 1)
        k = int(np.clip(round(q * (len(bnd_sorted) - 1)), 0, len(bnd_sorted) - 1))
        out.append(int(bnd_sorted[k]))
    out.append(last_bnd)
    return out


def grid_durs(free_tok, n: int, target_s: float):
    """底稿相对结构 → 网格谱:总量=target_s,行末字按查表系数,行内按底稿比例缩。"""
    free = np.array(free_tok[:n], dtype=float)
    bn = boost_of(n)
    total = target_s * 25
    last = total * bn / (bn + (n - 1))          # 行末字份额
    rest = total - last
    base = free[:-1]
    scale = rest / max(base.sum(), 1e-6)
    out = np.concatenate([base * scale, [last]])
    return [int(max(1, min(35, round(x)))) for x in out]


def gen(model, reg, ref_cond, text, dur, bnd, tone_v, eng_v, f0_v, seed):
    n = len(dur)
    torch.manual_seed(seed)
    cond7 = (ref_cond['words'] + s3.normalize_chars(text).split(), ref_cond['start_tok'],
             ref_cond['dur_tok'] + list(dur), ref_cond['bnd_idx'] + list(bnd),
             ref_cond['tone_idx'] + [tone_v] * n, ref_cond['eng_q'] + [eng_v] * n,
             ref_cond['f0_q'] + [f0_v] * n)
    for j in model.wordvoice_inference(
            text, s3.C3 + reg[s3.REF_KEY]['transcript'], reg[s3.REF_KEY]['wav'],
            *cond7, stream=False):
        speech = j['tts_speech']
    return speech


def gen_free(model, reg, ref_cond, text, seed):
    n = len(s3.normalize_chars(text).split())
    return gen(model, reg, ref_cond, text, [MASK_DUR] * n, [MASK_BND] * n,
               MASK_TONE, MASK_ENG, MASK_F0, seed)


def trim(x: np.ndarray, sr: int, rel_db: float = 60.0, pad_s: float = 0.05) -> np.ndarray:
    """裁到首个/末个高于(峰值−rel_db)的帧,再留 pad。相对分位数会把行末降声字剪掉。"""
    w, h = 600, 120
    n = 1 + (len(x) - w) // h
    if n < 1:
        return x
    idx = np.arange(w)[None, :] + h * np.arange(n)[:, None]
    db = 20 * np.log10(np.sqrt((x[idx] ** 2).mean(axis=1) + 1e-20))
    hit = np.where(db >= db.max() - rel_db)[0]
    if not len(hit):
        return x
    pad = int(pad_s * sr)
    return x[max(0, hit[0] * h - pad):min(len(x), hit[-1] * h + w + pad)]


def dur_of(aligner, wav, text):
    al = aligner.optimize(wav, aligner.infer(wav, s3.normalize_chars(text), 'zh'))
    out = []
    for a in al:
        s = int(a['start'] * 25 + 0.6)
        e = max(s + 1, int(a['end'] * 25 + 0.6))
        out.append(e - s)
    return out, al


def cmd_measure():
    """Task 4:与旧 splice 路线(v6)同口径量五项。"""
    cond = load_cond()
    wav = f'{OUT}/star_grid_full.wav'
    if not os.path.exists(wav):
        sys.exit(f'缺 {wav},先跑 full')
    aligner = s3.load_aligner()
    text = ''.join(cond['words'])
    al = aligner.optimize(wav, aligner.infer(wav, s3.normalize_chars(text), 'zh'))
    n = min(len(al), len(cond['words']))
    gd = np.array([a['end'] - a['start'] for a in al[:n]])
    td = np.array([cond['ends'][i] - cond['starts'][i] for i in range(n)])
    r = float(np.corrcoef(gd, td)[0, 1])
    x, sr = torchaudio.load(wav)
    x = x[0].numpy().astype(np.float64)
    w, h = 600, 120
    m = 1 + (len(x) - w) // h
    idx = np.arange(w)[None, :] + h * np.arange(m)[:, None]
    db = 20 * np.log10(np.sqrt((x[idx] ** 2).mean(axis=1) + 1e-20))
    ref = np.percentile(db, 95)
    deep = float((db < ref - 40).mean() * 100)
    b = db < (ref - 25)
    runs, i = [], 0
    while i < len(b):
        if b[i]:
            j = i
            while j < len(b) and b[j]:
                j += 1
            if (j - i) * h / sr >= 0.03:
                runs.append((j - i) * h / sr)
            i = j
        else:
            i += 1
    dur_s = len(x) / sr
    out = {
        'duration_s': round(dur_s, 2),
        'aligned_words': len(al),
        'word_dur_r': round(r, 3),
        'voiced_ratio': round(float(gd.sum() / td.sum()), 3),
        'deep_valley_pct': round(deep, 1),
        'valley_segments': len(runs),
        'valley_total_s': round(float(sum(runs)), 2),
    }
    json.dump(out, open(f'{OUT}/grid_measure.json', 'w'), indent=1)
    print('=' * 66)
    print(f'{"指标":<20}{"v6(旧路线)":>14}{"网格(新)":>14}{"门禁":>14}')
    rows = [('全篇时长', '72.41s', f'{dur_s:.2f}s', '68–75s'),
            ('逐字时长相关 r', '0.699', f'{r:.3f}', '>=0.70'),
            ('有声比', '1.02x', f'{gd.sum()/td.sum():.2f}x', '0.95–1.05x'),
            ('行内深谷占比', '8.2%', f'{deep:.1f}%', '<=8%'),
            ('谷底段数', '69', f'{len(runs)}', '<=70')]
    for a, bv, cv, d in rows:
        print(f'{a:<20}{bv:>14}{cv:>14}{d:>14}')
    print('=' * 66)
    print(json.dumps(out, ensure_ascii=False))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'measure':
        cmd_measure()
        return
    os.makedirs(OUT, exist_ok=True)
    cond = load_cond()
    reg = json.load(open('dialect_ref/registry.json'))
    aligner = s3.load_aligner()
    ref_cond = s3.build_ref_condition(aligner, reg)
    med = star_medians(cond)
    prof = bnd_profile(cond)
    inner = [cond['bnd_idx'][i] for lo, hi in cond['lines'] for i in range(lo, hi - 1)]
    import collections
    print(f'模板行内 bnd 分布: {dict(sorted(collections.Counter(inner).items()))}   '
          f'末字档={med["last_bnd"]}  剖面样本={len(prof[1])}')
    print(f'  抽样检查(分位 0/.25/.5/.75/1): '
          f'{[int(prof[1][int(q*(len(prof[1])-1))]) for q in (0, .25, .5, .75, 1)]}')

    mode = sys.argv[1] if len(sys.argv) > 1 else 'smoke'
    lines = [(int(sys.argv[2]) if len(sys.argv) > 2 else 5)] if mode == 'smoke' else range(len(cond['lines']))

    model = s3.load_model()
    sr = model.sample_rate
    pieces, rms_all, report = [], [], []

    for li in lines:
        lo, hi = cond['lines'][li]
        text = ''.join(cond['words'][lo:hi])
        n = hi - lo
        tpl_voiced = sum(cond['dur_tok'][lo:hi]) / 25
        tpl_span = cond['ends'][hi - 1] - cond['starts'][lo]

        free = gen_free(model, reg, ref_cond, text, s3.SEED_BASE + 200 + li)
        wav_free = f'{OUT}/free_line{li:02d}.wav'
        torchaudio.save(wav_free, free, sr)
        free_tok, _ = dur_of(aligner, wav_free, text)

        target = tpl_voiced * OVERFEED
        dur = grid_durs(free_tok, n, target)
        # 行内 bnd 一律 b0(连读),不搬模板的 bnd。
        # 理由(实测反证):模板的 b2/b3 标签描述的是"字边界之间有 60-180ms 空隙",
        # 而星爷在那段空隙里【仍在发声】(实测该处能量只比语音低 7.4dB、频谱形状同语音);
        # 但模型的 bnd 词汇表里 b2 = 一段【静音】。搬运它 = 让模型在 86 处插静音,
        # 实测把行内深谷从 8.2% 推到 28.2%、谷底段 69→168。故不搬。
        # 行末也置 0:行间停顿由拼接时垫模板实测气口(line_gaps)负责,避免双重垫。
        bnd = [0] * n
        sp = gen(model, reg, ref_cond, text, dur, bnd, med['tone'], med['eng'], med['f0'],
                 s3.SEED_BASE + 300 + li)
        wav = f'{OUT}/grid_line{li:02d}.wav'
        torchaudio.save(wav, sp, sr)
        got_tok, al = dur_of(aligner, wav, text)
        got_span = al[-1]['end'] - al[0]['start']

        x = sp[0].numpy().astype(np.float64)
        t = trim(x, sr)
        pieces.append(torch.from_numpy(t).unsqueeze(0))
        rms_all.append(float(np.sqrt((t ** 2).mean())))

        lb = got_tok[-1] / max(np.mean(got_tok[:n]), 1e-6)
        report.append(dict(line=li, n=n, tpl_voiced=round(tpl_voiced, 2), tpl_span=round(tpl_span, 2),
                           target=round(target, 2), raw_dur=round(len(x) / sr, 2),
                           got_span=round(float(got_span), 2), span_ratio=round(got_span / tpl_span, 3),
                           last_boost_out=round(float(lb), 2),
                           last_boost_goal=boost_of(n)))
        r = report[-1]
        print(f'行{li:02d} {n:>2}字 | 模板有声{r["tpl_voiced"]:.2f}s span{r["tpl_span"]:.2f}s | '
              f'目标{r["target"]:.2f}s 实出span{r["got_span"]:.2f}s = {r["span_ratio"]:.2f}x | '
              f'落板 {r["last_boost_out"]:.2f}(目标{ r["last_boost_goal"]:.2f})', flush=True)

    json.dump(report, open(f'{OUT}/grid_report.json', 'w'), ensure_ascii=False, indent=1)
    if mode != 'smoke':
        med_rms = float(np.median(rms_all))
        final = []
        for i, w in enumerate(pieces):
            final.append(w * (med_rms / max(rms_all[i], 1e-12)))
            if i < len(cond['line_gaps']):
                final.append(torch.zeros(1, int(max(cond['line_gaps'][i], 0.05) * sr)))
        out = torch.cat(final, dim=1)
        torchaudio.save(f'{OUT}/star_grid_full.wav', out, sr)
        print(f'\n全篇 {out.shape[1]/sr:.2f}s  (模板 71.72s)')


if __name__ == '__main__':
    main()
