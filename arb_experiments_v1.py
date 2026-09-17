# -*- coding: utf-8 -*-
"""[throwaway 仲裁实验件,D3-A 裁决产物,勿入库] 三仲裁实验之①谱来源对拍+②参考节奏迁移。

实验① 任意文本谱服从性(红队 P0-1 仲裁):
  新文本=corpus_shulaibao_v2 v001(4行,非星爷模板、非24条训练集,先验证)
  四条件唯一变量=dur 谱来源(音色轴统一星爷中位填充,bnd 统一规则 行内b0/行末b2):
    a splice  = 星爷模板行按字数最近邻铺 dur(原方案 MVP 路线,预期分布外)
    b prior   = 星爷谱按行字数逐位中位统计铺 dur(统计先验,零依赖版"预测器")
    c freesing= 新文本全mask自由唱→MMSFA提谱取dur→重生成(自由谱工厂)
    d gt      = sb_01.wav(24条内,非星爷文本)MMSFA实测dur铺到sb_01文本(真值上限标定)
  量测:输出 MMSFA 提谱 vs 所喂 dur → r/中位偏差/总量比。

实验② 参考节奏迁移存活(红队备选架构仲裁):
  R2: prompt=星爷行5音频切片+星爷行5实测五维,target=v001行1 全mask → 引擎自由唱
  R1: 同 target,prompt=d_shandong_m(自然说话)=实验①c 中间产物,复用
  判定指标:字长变异系数CV(等拍性)/行span比vs星爷行5/与星爷行5谱的r(迁移方向)。

用法:cd models/WordVoice-main && .venv/bin/python arb_experiments_v1.py
"""
import json
import os
import re
import sys

import numpy as np
import torch
import torchaudio

import stage3_star_dialect as s3

CORPUS = 'corpus_shulaibao_v2.jsonl'
SB_DIR = '../WordVoice-5A-Pipeline/shulaibao'
SB_ANNO = os.path.join(SB_DIR, 'annotation/shulaibao.mfa.jsonl')
SB_AUDIO = os.path.join(SB_DIR, 'audio_files')
ARB_OUT = 'stage3_out/arb'
MASK_DUR, MASK_BND, MASK_TONE, MASK_ENG, MASK_F0 = 35, 5, 7, 20, 20


def load_new_text():
    """v001 四行 + 验证不在 24 条训练集文本内。"""
    v001 = json.loads(open(CORPUS, encoding='utf-8').readline())
    sb_texts = [json.loads(l)['text'] for l in open(SB_ANNO, encoding='utf-8')]
    assert v001['txt'] not in sb_texts, 'v001 竟在 24 条训练集内,换一条'
    lines = [ln for ln in re.split(r'[,，。;；!！?？]+', v001['txt']) if ln.strip()]
    return v001['key'], lines


def star_medians(cond):
    return {
        'tone': int(np.median(cond['tone_idx'])),
        'eng': int(np.median(cond['eng_q'])),
        'f0': int(np.median(cond['f0_q'])),
    }


def dur_splice(cond, n_chars):
    """a: 星爷字数最近邻行原样铺(截断/循环补)。"""
    best, best_d = None, 1e9
    for lo, hi in cond['lines']:
        d = abs((hi - lo) - n_chars)
        if d < best_d:
            best, best_d = (lo, hi), d
    lo, hi = best
    tpl = cond['dur_tok'][lo:hi]
    return [tpl[i % len(tpl)] for i in range(n_chars)]


def dur_prior(cond, n_chars):
    """b: 星爷同字数行的逐位中位;无同字数行则按位置分位线性插值。"""
    same = [cond['dur_tok'][lo:hi] for lo, hi in cond['lines'] if hi - lo == n_chars]
    if same:
        return [int(np.median([row[i] for row in same])) for i in range(n_chars)]
    all_d = np.array(cond['dur_tok'])
    q = [np.quantile(all_d, i / max(n_chars - 1, 1)) for i in range(n_chars)]
    return [max(1, int(round(x))) for x in q]


def line_durs(aligner, wav, text):
    """MMSFA 提单行谱 → dur_tok(官方口径 int(s*25+0.6))。"""
    align = aligner.infer(wav, s3.normalize_chars(text), 'zh')
    align = aligner.optimize(wav, align)
    out = []
    for x in align:
        s = int(x['start'] * 25 + 0.6)
        e = max(s + 1, int(x['end'] * 25 + 0.6))
        out.append(e - s)
    return out, [x['end'] - x['start'] for x in align]


def gen_target(model, reg, ref_cond, text, dur, bnd, tone_v, eng_v, f0_v, seed, out):
    """统一生成姿势:target 段给定 dur+bnd+中位音色轴。"""
    n = len(dur)
    torch.manual_seed(seed)
    cond7 = (
        ref_cond['words'] + s3.normalize_chars(text).split(),
        ref_cond['start_tok'],
        ref_cond['dur_tok'] + list(dur),
        ref_cond['bnd_idx'] + list(bnd),
        ref_cond['tone_idx'] + [tone_v] * n,
        ref_cond['eng_q'] + [eng_v] * n,
        ref_cond['f0_q'] + [f0_v] * n,
    )
    for j in model.wordvoice_inference(
            text, s3.C3 + reg[s3.REF_KEY]['transcript'], reg[s3.REF_KEY]['wav'],
            *cond7, stream=False):
        speech = j['tts_speech']
    torchaudio.save(out, speech, model.sample_rate)
    return speech.shape[1] / model.sample_rate


def gen_free(model, reg, ref_cond, text, seed, out):
    """全 mask 自由唱(实验①c 中间步 / 实验② R1)。"""
    n = len(s3.normalize_chars(text).split())
    torch.manual_seed(seed)
    cond7 = (
        ref_cond['words'] + s3.normalize_chars(text).split(),
        ref_cond['start_tok'],
        ref_cond['dur_tok'] + [MASK_DUR] * n,
        ref_cond['bnd_idx'] + [MASK_BND] * n,
        ref_cond['tone_idx'] + [MASK_TONE] * n,
        ref_cond['eng_q'] + [MASK_ENG] * n,
        ref_cond['f0_q'] + [MASK_F0] * n,
    )
    for j in model.wordvoice_inference(
            text, s3.C3 + reg[s3.REF_KEY]['transcript'], reg[s3.REF_KEY]['wav'],
            *cond7, stream=False):
        speech = j['tts_speech']
    torchaudio.save(out, speech, model.sample_rate)
    return speech.shape[1] / model.sample_rate


def fit_stats(aligner, wav, text, fed_dur, tag):
    """量一版输出对所喂谱的贴合。"""
    got_tok, got_s = line_durs(aligner, wav, text)
    n = min(len(got_tok), len(fed_dur))
    r = float(np.corrcoef(fed_dur[:n], got_tok[:n])[0, 1]) if n >= 3 else float('nan')
    mad = float(np.median(np.abs(np.array(got_tok[:n]) - np.array(fed_dur[:n])))) / 25
    ratio = sum(got_tok) / max(sum(fed_dur), 1)
    print(f'  {tag}: r={r:.3f} 字长中位偏差={mad*1000:.0f}ms 总量比={ratio:.2f}x')
    return {'tag': tag, 'r': r, 'mad_ms': mad * 1000, 'ratio': ratio}


def main():
    os.makedirs(ARB_OUT, exist_ok=True)
    cond = json.load(open(s3.COND_JSON, encoding='utf-8'))
    reg = json.load(open('dialect_ref/registry.json'))
    aligner = s3.load_aligner()
    print('提参考声条件 ...', flush=True)
    ref_cond = s3.build_ref_condition(aligner, reg)
    model = s3.load_model()
    med = star_medians(cond)

    key, lines = load_new_text()
    words = [s3.normalize_chars(ln).split() for ln in lines]
    print(f'实验① 新文本 {key}: {len(lines)} 行 字数={[len(w) for w in words]}')
    print(f'  文本: {lines}')

    # ---- ①c 第一步:全 mask 自由唱 4 行(同时当实验② R1 对照) ----
    free_durs = {}
    for i, ln in enumerate(lines):
        wav = f'{ARB_OUT}/free_{key}_L{i}.wav'
        d = gen_free(model, reg, ref_cond, ln, s3.SEED_BASE + 100 + i, wav)
        free_durs[i] = line_durs(aligner, wav, ln)[0]
        print(f'  [自由唱] L{i} dur={d:.2f}s 谱tok={free_durs[i]}')

    # ---- ① 四条件对拍 ----
    report = {'exp1': {}}
    for src, dur_fn in [
        ('a_splice', lambda i, n: dur_splice(cond, n)),
        ('b_prior', lambda i, n: dur_prior(cond, n)),
        ('c_freesing', lambda i, n: free_durs[i]),
    ]:
        stats = []
        for i, ln in enumerate(lines):
            n = len(words[i])
            dur = dur_fn(i, n)
            bnd = [0] * (n - 1) + [2]
            wav = f'{ARB_OUT}/e1_{src}_{key}_L{i}.wav'
            gen_target(model, reg, ref_cond, ln, dur, bnd, med['tone'], med['eng'], med['f0'],
                       s3.SEED_BASE + i, wav)
            stats.append(fit_stats(aligner, wav, ln, dur, f'L{i}'))
        rs = [s['r'] for s in stats if not np.isnan(s['r'])]
        print(f'[{src}] 汇总 r中位={np.median(rs):.3f}')
        report['exp1'][src] = {'rows': stats, 'r_med': float(np.median(rs))}

    # d 条件: sb_01 整条(24条姿势=整条训练分布)实测谱,非星爷文本真值标定
    sb1 = json.loads(open(SB_ANNO, encoding='utf-8').readline())
    sb_lines = [ln for ln in sb1['text'].replace('。', ',').split(',') if ln.strip()]
    gt_tok, _ = line_durs(aligner, os.path.join(SB_AUDIO, sb1['audio_path']), sb1['text'])
    gt_bnd = []
    for ln in sb_lines:
        m = len(s3.normalize_chars(ln).split())
        gt_bnd += [0] * (m - 1) + [2]
    wav = f'{ARB_OUT}/e1_d_gt_sb01.wav'
    gen_target(model, reg, ref_cond, sb1['text'], gt_tok, gt_bnd, med['tone'], med['eng'],
               med['f0'], s3.SEED_BASE + 200, wav)
    stats = [fit_stats(aligner, wav, sb1['text'], gt_tok, 'full')]
    rs = [s['r'] for s in stats if not np.isnan(s['r'])]
    print(f'[d_gt(非星爷文本+实测谱,整条)] 汇总 r中位={np.median(rs):.3f}')
    report['exp1']['d_gt'] = {'rows': stats, 'r_med': float(np.median(rs))}

    # ---- ② 参考节奏迁移 ----
    # 注意:bnd mask=5 在底层 wordvoice_llm 651 行偶发越界(word_idx-1 未替换即索引),
    # 规避= target 段 bnd 用行结构显式值(行末b2,产品本就要控此维),dur/tone/eng/f0 仍 mask。
    # R1/R2 同姿势,唯一差异=prompt 段(参考声 vs 星爷行5),故 R1 不复用①c 全mask产物。
    def gen_style_free(prompt_words, prompt_start, prompt_dur, prompt_bnd, prompt_tone,
                       prompt_eng, prompt_f0, prompt_text, prompt_wav, tgt, seed, out):
        nw = len(s3.normalize_chars(tgt).split())
        torch.manual_seed(seed)
        cond7 = (
            prompt_words + s3.normalize_chars(tgt).split(),
            prompt_start,
            prompt_dur + [MASK_DUR] * nw,
            prompt_bnd + [0] * (nw - 1) + [2],
            prompt_tone + [MASK_TONE] * nw,
            prompt_eng + [MASK_ENG] * nw,
            prompt_f0 + [MASK_F0] * nw,
        )
        for j in model.wordvoice_inference(
                tgt, s3.C3 + prompt_text, prompt_wav, *cond7, stream=False):
            speech = j['tts_speech']
        torchaudio.save(out, speech, model.sample_rate)
        return out

    tgt = lines[0]
    r1_wav = gen_style_free(
        ref_cond['words'], ref_cond['start_tok'], ref_cond['dur_tok'], ref_cond['bnd_idx'],
        ref_cond['tone_idx'], ref_cond['eng_q'], ref_cond['f0_q'],
        reg[s3.REF_KEY]['transcript'], reg[s3.REF_KEY]['wav'], tgt,
        s3.SEED_BASE + 400, f'{ARB_OUT}/e2_R1_natRef_styleFree_{key}_L0.wav')

    # R2: 星爷行5切片当prompt
    lo, hi = cond['lines'][5]
    star_wav, star_sr = torchaudio.load(cond['wav'])
    seg = star_wav[:, int((cond['starts'][lo] - 0.1) * star_sr):int((cond['ends'][hi - 1] + 0.1) * star_sr)]
    seg_path = f'{ARB_OUT}/star_line5_prompt.wav'
    torchaudio.save(seg_path, seg, star_sr)
    star_line_text = ''.join(cond['words'][lo:hi])
    prompt_cond = {
        'words': cond['words'][lo:hi],
        'start_tok': [int(s_ * 25 + 0.6) for s_ in cond['starts'][lo:hi]],
        'dur_tok': cond['dur_tok'][lo:hi], 'bnd_idx': cond['bnd_idx'][lo:hi],
        'tone_idx': cond['tone_idx'][lo:hi], 'eng_q': cond['eng_q'][lo:hi],
        'f0_q': cond['f0_q'][lo:hi],
    }
    r2_wav = gen_style_free(
        prompt_cond['words'], prompt_cond['start_tok'], prompt_cond['dur_tok'],
        prompt_cond['bnd_idx'], prompt_cond['tone_idx'], prompt_cond['eng_q'],
        prompt_cond['f0_q'], star_line_text, seg_path, tgt,
        s3.SEED_BASE + 300, f'{ARB_OUT}/e2_R2_starRef_styleFree_{key}_L0.wav')

    star_d = np.array(cond['dur_tok'][lo:hi]) / 25
    report['exp2'] = {}
    for tag, w in [('R1_自然参考自由唱', r1_wav), ('R2_星爷板眼参考自由唱', r2_wav)]:
        got_tok, got_s = line_durs(aligner, w, tgt)
        cv = float(np.std(got_s) / max(np.mean(got_s), 1e-6))
        m = min(len(got_s), len(star_d))
        r = float(np.corrcoef(star_d[:m], np.array(got_s[:m]))[0, 1]) if m >= 3 else float('nan')
        span = sum(got_s)
        print(f'[{tag}] CV={cv:.3f} 行span={span:.2f}s(星爷行5 span={star_d.sum():.2f}s) '
              f'与星爷谱r={r:.3f}')
        report['exp2'][tag] = {'cv': cv, 'span': span, 'r_vs_star': r}
    print(f'\n听单: afplay {r1_wav} && afplay {r2_wav} && afplay "{seg_path}"')
    json.dump(report, open(f'{ARB_OUT}/arb_report.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print(f'落盘 {ARB_OUT}/arb_report.json')


if __name__ == '__main__':
    main()
