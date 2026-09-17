# -*- coding: utf-8 -*-
"""[throwaway 判决预验件,勿入库] 网格变换工厂预探:自由谱底稿 × 模板板眼指纹变换 → 引擎服从性。

假设(专项研究 L1-L3):模板可提取板眼指纹 = 字拍tempo + 行末重拍(×1.5-1.7) + 行拍总量;
行内逐字微结构不强控(分布内自由谱保留)。本件验证引擎对变换后谱的服从:
  GRID = 自由谱(分布内底稿) → 行总量缩放到模板网格回归值 → 行末字抻长 ×1.6 → 重生成
量测:输出行span是否跟网格目标(E7式精确性)/行末落板是否保留/与所喂谱r。

用法:cd models/WordVoice-main && .venv/bin/python arb2_grid_probe.py
"""
import numpy as np
import torch
import torchaudio

import stage3_star_dialect as s3
import arb_experiments_v1 as a1

OUT = 'stage3_out/arb2'
LAST_BOOST = 1.6  # 行末重拍系数(L2: 各字数组行尾归一化1.49-1.67,取中位偏保守)


def grid_target(cond, n):
    """模板板眼网格:行span对字数的线性回归(星爷37行)。"""
    ns = np.array([hi - lo for lo, hi in cond['lines']], dtype=float)
    sp = np.array([sum(cond['dur_tok'][lo:hi]) for lo, hi in cond['lines']], dtype=float) / 25
    k, b = np.polyfit(ns, sp, 1)
    return k * n + b, k, b


def grid_transform(free_tok, t_span):
    """自由谱底稿 → 网格谱:行总量=t_span,行末字抻长,行内其余保留相对微结构。"""
    free = np.array(free_tok, dtype=float)
    n = len(free)
    last = LAST_BOOST * t_span * 25 / n  # 行末字目标tok
    rest_t = t_span * 25 - last
    scale = rest_t / max(free[:-1].sum(), 1e-6)
    out = np.concatenate([free[:-1] * scale, [last]])
    return [int(max(1, min(35, round(x)))) for x in out]


def main():
    import json
    import os
    os.makedirs(OUT, exist_ok=True)
    cond = json.load(open(s3.COND_JSON, encoding='utf-8'))
    reg = json.load(open('dialect_ref/registry.json'))
    aligner = s3.load_aligner()
    ref_cond = s3.build_ref_condition(aligner, reg)
    model = s3.load_model()
    med = a1.star_medians(cond)

    key, lines = a1.load_new_text()
    _, k, b = grid_target(cond, 7)
    print(f'模板网格回归: span ≈ {k:.3f}·字数 + {b:.3f}s (字拍={k*1000:.0f}ms/字)')

    report = []
    for i, ln in enumerate(lines):
        n = len(s3.normalize_chars(ln).split())
        free_tok, _ = a1.line_durs(aligner, f'{a1.ARB_OUT}/free_{key}_L{i}.wav', ln)  # 复用arb自由唱产物
        t_span = k * n + b
        dur = grid_transform(free_tok, t_span)
        bnd = [0] * (n - 1) + [2]
        wav = f'{OUT}/grid_{key}_L{i}.wav'
        torch.manual_seed(s3.SEED_BASE + 500 + i)
        gen_span = a1.gen_target(model, reg, ref_cond, ln, dur, bnd,
                                 med['tone'], med['eng'], med['f0'],
                                 s3.SEED_BASE + 500 + i, wav)
        got_tok, got_s = a1.line_durs(aligner, wav, ln)
        got = np.array(got_tok[:n], dtype=float)
        fed = np.array(dur, dtype=float)
        r = float(np.corrcoef(fed, got)[0, 1]) if n >= 3 else float('nan')
        span_ratio = got.sum() / fed.sum()
        last_boost_out = got[-1] / (got.sum() / n)
        row = {'line': i, 'n': n, 't_span': round(t_span, 2), 'fed_span': round(fed.sum() / 25, 2),
               'out_span': round(float(gen_span), 2), 'span_ratio': round(span_ratio, 2),
               'r': round(r, 3), 'last_boost_out': round(last_boost_out, 2)}
        report.append(row)
        print(f'  L{i} {n}字 网格目标{t_span:.2f}s → 实出{gen_span:.2f}s '
              f'谱贴合r={r:.2f} 落板比={last_boost_out:.2f}')
    json.dump(report, open(f'{OUT}/grid_report.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    rs = [x['r'] for x in report]
    print(f'[GRID] 谱贴合r中位={np.median(rs):.3f} 行总量比中位='
          f'{np.median([x["span_ratio"] for x in report]):.2f} '
          f'落板比中位={np.median([x["last_boost_out"] for x in report]):.2f}')
    print(f'听单: for f in {OUT}/grid_*.wav; do afplay $f; done')


if __name__ == '__main__':
    main()
