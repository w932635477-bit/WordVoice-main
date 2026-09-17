# -*- coding: utf-8 -*-
"""阶段3全链:星爷模板五维条件 → epoch_2 山东话直出(2026-09-13 组装)。

路线(收敛单一路径,见 DialVox Studio/task_plan.md):
  五维 = MMSFA+extract_words_dsp 对星爷.wav 官方口径直提(与训练同尺,零换算误差)
  音色 = dialect_ref/d_shandong_m(男声,epoch_2 训练分布内参考声)
  target 段填星爷实测五维(官方显式控制路径,不 mask——gen_probe2 的 mask 仅作探针)
  分句 = 模板 37 行(推理内部 text_normalize(split=False) 不切句,整篇超 LLM 长度)

用法(在 models/WordVoice-main 下):
  .venv/bin/python stage3_star_dialect.py extract   # P1 五维提取+交叉验证 → stage3_out/star_cond.json
  .venv/bin/python stage3_star_dialect.py smoke 5   # P2 第5行冒烟(0起) → stage3_out/smoke_line5.wav
  .venv/bin/python stage3_star_dialect.py full      # P3 全篇37行+行间模板气口拼接
  .venv/bin/python stage3_star_dialect.py measure   # P4 成品板眼贴合量测(vs 星爷实测)
"""
import json
import os
import re
import sys
import time

import numpy as np
import torch
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')

from cosyvoice.cli.cosyvoice import WordVoice  # noqa: E402
from get_timestamp_mmsfa import MMSFA_Aligner  # noqa: E402
from get_dsp import extract_words_dsp  # noqa: E402
from zh_punc import chinese_text_normalization  # noqa: E402

# ---- 常量(照抄 gen_probe2 已验证姿势) ----
CKPT = 'step2_ckpts/epoch_2_whole.pt'
MODEL_DIR = 'checkpoints/Fun-CosyVoice3-0.5B'
FM_PATH = 'checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt'
YAML_PATH = 'config/wordvoice.yaml'
C3 = 'You are a helpful assistant.<|endofprompt|>'
REF_KEY = 'd_shandong_m'
SEED_BASE = 20260913
SR_OUT = None  # 模型采样率,加载后填

STAR_DIR = '/Users/weilei/DialVox Studio/星爷_副本2'
STAR_WAV = os.path.join(STAR_DIR, '星爷.wav')
STAR_TXT = os.path.join(STAR_DIR, '星爷.txt')
TPL_STD = os.path.join(STAR_DIR, 'tpl_std.json')
OUT_DIR = 'stage3_out'
COND_JSON = os.path.join(OUT_DIR, 'star_cond.json')

BOUNDARY_CLASS = ['b0', 'b1', 'b2', 'b3', 'b4']
TONE_CLASS = ['flat', 'rise', 'rrise', 'fall', 'ffall', 'peak', 'valley']


def normalize_chars(text):
    """官方中文预处理:规范化+标点转空格+字级切分。"""
    text, _ = chinese_text_normalization(text)
    text = re.sub(r'[^\w\s]|_', ' ', text)
    text = re.sub(r'([一-鿿])', r' \1 ', text)
    return re.sub(r'\s+', ' ', text).strip()


def q_eng(x):
    return max(min(int((x - 0.001) * 20), 20), 0)


def q_f0(x):
    return max(min(int((x + 0.999) * 10), 20), 0)


def load_aligner():
    return MMSFA_Aligner(model_path='checkpoints/mms_fa')


def extract_star_five():
    """P1:对星爷.wav 提官方口径五维 + 交叉验证 tpl_std + 行切分。"""
    os.makedirs(OUT_DIR, exist_ok=True)
    raw_lines = [ln.strip() for ln in open(STAR_TXT, encoding='utf-8') if ln.strip()]
    full_text = ''.join(raw_lines)
    star_words = normalize_chars(full_text).split()

    tpl = json.load(open(TPL_STD, encoding='utf-8'))
    tpl_texts = [w for w in normalize_chars(''.join(tpl['std']['texts'])).split()]
    print(f'星爷.txt 字数={len(star_words)}  tpl_std 字数={len(tpl_texts)}')
    if star_words != tpl_texts:
        bad = [i for i, (a, b) in enumerate(zip(star_words, tpl_texts)) if a != b]
        sys.exit(f'[FAIL] txt 与 tpl_std 文本不一致(首处 idx={bad[:3]}),停,人工核对')

    print('加载对齐器 mms_fa ...', flush=True)
    aligner = load_aligner()
    print(f'MMSFA 对齐 {os.path.basename(STAR_WAV)}(71.7s)...', flush=True)
    t0 = time.time()
    align = aligner.infer(STAR_WAV, normalize_chars(full_text), 'zh')
    align = aligner.optimize(STAR_WAV, align)
    words = [x['word'] for x in align]
    print(f'对齐完成 {time.time()-t0:.0f}s,字数={len(words)}')
    if words != star_words:
        bad = [i for i, (a, b) in enumerate(zip(words, star_words)) if a != b]
        sys.exit(f'[FAIL] 对齐字序与文本不一致(len={len(words)} vs {len(star_words)},首处 {bad[:3]})')

    f0_raw, eng_raw, tone_raw, bnd_raw = extract_words_dsp(STAR_WAV, align)

    starts, ends, dur_tok = [], [], []
    for x in align:
        s = int(x['start'] * 25 + 0.6)
        e = max(s + 1, int(x['end'] * 25 + 0.6))
        starts.append(x['start'])
        ends.append(x['end'])
        dur_tok.append(e - s)

    # 行切分:逐行 normalize 字数累进;行间气口 = 行首字 start - 上行末字 end
    lines, line_gaps = [], []
    acc = 0
    for ln in raw_lines:
        n = len(normalize_chars(ln).split())
        lines.append((acc, acc + n))
        if acc + n < len(words):
            line_gaps.append(round(starts[acc + n] - ends[acc + n - 1], 3))
        acc += n
    assert acc == len(words), f'行切分总字数 {acc} != 对齐字数 {len(words)}'

    cond = {
        'words': words,
        'starts': [round(s, 3) for s in starts],
        'ends': [round(e, 3) for e in ends],
        'dur_tok': dur_tok,
        'bnd_idx': [BOUNDARY_CLASS.index(b) if b in BOUNDARY_CLASS else 5 for b in bnd_raw],
        'tone_idx': [TONE_CLASS.index(t) if t in TONE_CLASS else 7 for t in tone_raw],
        'eng_q': [q_eng(x) for x in eng_raw],
        'f0_q': [q_f0(x) for x in f0_raw],
        'lines': lines,
        'line_gaps': line_gaps,
        'wav': STAR_WAV,
    }
    json.dump(cond, open(COND_JSON, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    # 交叉验证:门=端点闭合(±3%)+行数;字时长相关仅记录——两尺口径不同
    # (MMSFA=紧边界字间留空,MFA=连读摊入),引擎链的权威尺是 MMSFA(训练同尺)
    tpl_durs = np.array(tpl['std']['durs'])
    mms_durs = np.array(ends) - np.array(starts)
    r = float(np.corrcoef(tpl_durs, mms_durs)[0, 1])
    end_close = abs(ends[-1] - tpl['std']['total_s']) / tpl['std']['total_s']
    print(f'[交叉验证] 字时长相关(MFA尺 vs MMSFA尺,仅参考) r={r:.3f}')
    print(f'  有声长: MMSFA={mms_durs.sum():.1f}s(紧口径) tpl={tpl_durs.sum():.1f}s(连读口径)')
    print(f'  端点闭合: {ends[-1]:.1f}s vs tpl {tpl["std"]["total_s"]:.1f}s = {end_close*100:.1f}%')
    print(f'  行数={len(lines)}  行间气口中位={np.median(line_gaps):.3f}s')
    if end_close > 0.03:
        sys.exit(f'[FAIL] 端点闭合超 ±3%(实际 {end_close*100:.1f}%),对齐可疑,停')
    print(f'[PASS] 五维条件落盘 {COND_JSON}')


def build_line_condition(cond, ref_cond, lo, hi):
    """拼单行七元组:ref 段真实条件 + target 段星爷实测五维(不 mask)。"""
    word_list = ref_cond['words'] + cond['words'][lo:hi]
    start_list = ref_cond['start_tok']
    dur = ref_cond['dur_tok'] + cond['dur_tok'][lo:hi]
    bnd = ref_cond['bnd_idx'] + cond['bnd_idx'][lo:hi]
    tone = ref_cond['tone_idx'] + cond['tone_idx'][lo:hi]
    eng = ref_cond['eng_q'] + cond['eng_q'][lo:hi]
    f0 = ref_cond['f0_q'] + cond['f0_q'][lo:hi]
    return word_list, start_list, dur, bnd, tone, eng, f0


def build_ref_condition(aligner, reg):
    """参考声 d_shandong_m 的 prompt 段条件(gen_probe2 build_conditioning 原样)。"""
    align = aligner.infer(reg[REF_KEY]['wav'], normalize_chars(reg[REF_KEY]['transcript']), 'zh')
    align = aligner.optimize(reg[REF_KEY]['wav'], align)
    words = [x['word'] for x in align]
    f0_raw, eng_raw, tone_raw, bnd_raw = extract_words_dsp(reg[REF_KEY]['wav'], align)
    start_tok, dur_tok = [], []
    for x in align:
        s = int(x['start'] * 25 + 0.6)
        e = max(s + 1, int(x['end'] * 25 + 0.6))
        start_tok.append(s)
        dur_tok.append(e - s)
    return {
        'words': words, 'start_tok': start_tok, 'dur_tok': dur_tok,
        'bnd_idx': [BOUNDARY_CLASS.index(b) if b in BOUNDARY_CLASS else 5 for b in bnd_raw],
        'tone_idx': [TONE_CLASS.index(t) if t in TONE_CLASS else 7 for t in tone_raw],
        'eng_q': [q_eng(x) for x in eng_raw], 'f0_q': [q_f0(x) for x in f0_raw],
    }


def load_model():
    t0 = time.time()
    model = WordVoice(model_dir=MODEL_DIR, llm_path=CKPT, flow_path=FM_PATH,
                      hyper_yaml_path=YAML_PATH)
    print(f'引擎就绪 {time.time()-t0:.0f}s({os.path.basename(CKPT)})', flush=True)
    return model


def gen_one(model, reg, ref_cond, cond, li, tag):
    """生成第 li 行(0起):epoch_2 + 星爷五维 target + 男声方言参考。"""
    lo, hi = cond['lines'][li]
    text = ''.join(cond['words'][lo:hi])
    torch.manual_seed(SEED_BASE + li)
    cond7 = build_line_condition(cond, ref_cond, lo, hi)
    for j in model.wordvoice_inference(
            text, C3 + reg[REF_KEY]['transcript'], reg[REF_KEY]['wav'],
            *cond7, stream=False):
        speech = j['tts_speech']
    out = f'{OUT_DIR}/{tag}_line{li:02d}.wav'
    torchaudio.save(out, speech, model.sample_rate)
    dur = speech.shape[1] / model.sample_rate
    rms = speech.pow(2).mean().sqrt().item()
    ok = (0.3 < dur < 60) and (rms > 1e-4) and (not torch.isnan(speech).any().item())
    return out, ok, dur, rms


def cmd_smoke(li):
    """P2:单行冒烟。"""
    os.makedirs(OUT_DIR, exist_ok=True)
    cond = json.load(open(COND_JSON, encoding='utf-8'))
    reg = json.load(open('dialect_ref/registry.json'))
    aligner = load_aligner()
    print('提参考声条件 ...', flush=True)
    ref_cond = build_ref_condition(aligner, reg)
    model = load_model()
    lo, hi = cond['lines'][li]
    tpl_dur = sum(cond['dur_tok'][lo:hi]) / 25
    print(f'行{li} 文本="{"".join(cond["words"][lo:hi])}" 模板有声长 {tpl_dur:.1f}s')
    out, ok, dur, rms = gen_one(model, reg, ref_cond, cond, li, 'smoke')
    span = cond['ends'][hi - 1] - cond['starts'][lo]
    ratio = dur / max(span, 1e-6)
    print(f'{"ALIVE" if ok else "WARN"} dur={dur:.1f}s rms={rms:.4f} '
          f'时长比(裸/模板行span)={ratio:.2f}x -> {out}')
    print('健康参照系:0.7-1.0x 正常;>1.5x 拖长病(见 runbook 女声案例)')


def cmd_full():
    """P3:37 行全跑 + 行间垫模板气口 + 段间 RMS 归一拼接。"""
    os.makedirs(OUT_DIR, exist_ok=True)
    cond = json.load(open(COND_JSON, encoding='utf-8'))
    reg = json.load(open('dialect_ref/registry.json'))
    aligner = load_aligner()
    ref_cond = build_ref_condition(aligner, reg)
    model = load_model()

    sr = model.sample_rate
    pieces, rms_all = [], []
    for li in range(len(cond['lines'])):
        out, ok, dur, rms = gen_one(model, reg, ref_cond, cond, li, 'full')
        rms_all.append(rms)
        w, _ = torchaudio.load(out)
        pieces.append(w)
        print(f'行{li:02d} {"OK" if ok else "WARN"} dur={dur:.1f}s rms={rms:.4f}', flush=True)
        if not ok:
            print(f'[FAIL] 行{li} 活体不过,停(先人工听 {out})')
            sys.exit(1)

    med = float(np.median(rms_all))
    gap_wav = []
    for gi, g in enumerate(cond['line_gaps']):
        gap_wav.append(torch.zeros(1, int(max(g, 0.05) * sr)))
    final = []
    for i, w in enumerate(pieces):
        final.append(w * (med / max(rms_all[i], 1e-6)))  # 段间响度归一到中位
        if i < len(gap_wav):
            final.append(gap_wav[i])
    out = torch.cat(final, dim=1)
    path = f'{OUT_DIR}/star_dialect_full.wav'
    torchaudio.save(path, out, sr)
    print(f'全篇拼接 {out.shape[1]/sr:.1f}s(星爷原版 71.7s)-> {path}')


def cmd_measure():
    """P4:对成品跑同把 MMSFA 尺,量板眼贴合(字时长相关+行拍长偏差)。"""
    cond = json.load(open(COND_JSON, encoding='utf-8'))
    full_wav = f'{OUT_DIR}/star_dialect_full.wav'
    if not os.path.exists(full_wav):
        sys.exit(f'缺 {full_wav},先跑 full')
    aligner = load_aligner()
    text = ''.join(cond['words'])
    align = aligner.infer(full_wav, normalize_chars(text), 'zh')
    align = aligner.optimize(full_wav, align)
    words = [x['word'] for x in align]
    if len(words) != len(cond['words']):
        print(f'[WARN] 成品对齐 {len(words)} 字 vs 模板 {len(cond["words"])}(丢/并字,贴合口径粗化)')
    n = min(len(words), len(cond['words']))

    gen_durs = np.array([x['end'] - x['start'] for x in align[:n]])
    tpl_durs = np.array([(cond['ends'][i] - cond['starts'][i]) for i in range(n)])
    r = np.corrcoef(tpl_durs, gen_durs)[0, 1]
    mad = np.median(np.abs(gen_durs - tpl_durs))
    # 行拍长(板眼主口径):每行首末 span vs 模板同 span
    dev_rows = []
    for lo, hi in cond['lines']:
        if hi - 1 >= n:
            break
        span_g = align[hi - 1]['end'] - align[lo]['start']
        span_t = cond['ends'][hi - 1] - cond['starts'][lo]
        dev_rows.append(abs(span_g - span_t))
    print(f'[板眼贴合] 字时长相关 r={r:.3f}  字长中位绝对偏差={mad*1000:.0f}ms')
    print(f'  行拍长偏差:中位={np.median(dev_rows)*1000:.0f}ms  p90={np.percentile(dev_rows,90)*1000:.0f}ms')
    json.dump({'r': float(r), 'mad_ms': float(mad * 1000),
               'row_dev_ms': [float(d * 1000) for d in dev_rows]},
              open(f'{OUT_DIR}/beat_fit.json', 'w'), indent=1)
    print(f'落盘 {OUT_DIR}/beat_fit.json —— 人耳终审: afplay "{full_wav}"')


def cmd_resplice():
    """P3b:裁边重拼——每行 VAD 裁首尾静音,行间垫模板实测气口(不叠加引擎静音)。

    修 v1 散板根因:引擎每行自带首尾静音+拼接垫模板气口=双重垫(实测行间 1.80x
    膨胀,多 6.4s,占总长超标 83%);裁边后垫多少=听感多少。
    """
    cond = json.load(open(COND_JSON, encoding='utf-8'))
    pieces, rms_all = [], []
    for li in range(len(cond['lines'])):
        w, sr = torchaudio.load(f'{OUT_DIR}/full_line{li:02d}.wav')
        x = w[0]
        env = x.abs().numpy()
        th = env.max() * 10 ** (-40 / 20)
        idx = np.where(env > th)[0]
        pad = int(0.03 * sr)  # 30ms 呼吸垫
        s, e = max(idx[0] - pad, 0), min(idx[-1] + pad, len(x))
        trimmed = x[s:e]
        # 10ms 余弦淡入出防边界爆点
        r = int(0.01 * sr)
        ramp = torch.hann_window(2 * r)
        trimmed[:r] *= torch.tensor(ramp[:r])
        trimmed[-r:] *= torch.tensor(ramp[r:])
        pieces.append(trimmed)
        rms_all.append(trimmed.pow(2).mean().sqrt().item())
    med = float(np.median(rms_all))
    sr = 24000
    final = []
    for i, w in enumerate(pieces):
        final.append(w * (med / max(rms_all[i], 1e-6)))
        if i < len(cond['line_gaps']):
            g = max(cond['line_gaps'][i], 0.05)
            final.append(torch.zeros(1, int(g * sr)))
    out = torch.cat(final, dim=1)
    path = f'{OUT_DIR}/star_dialect_full_v2.wav'
    torchaudio.save(path, out, sr)
    print(f'v2 裁边重拼 {out.shape[1]/sr:.1f}s(v1 79.4s / 星爷原版 71.7s)-> {path}')


def main():
    if len(sys.argv) < 2 or sys.argv[1] == 'extract':
        extract_star_five()
    elif sys.argv[1] == 'smoke':
        cmd_smoke(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    elif sys.argv[1] == 'full':
        cmd_full()
    elif sys.argv[1] == 'measure':
        cmd_measure()
    else:
        print(__doc__)


if __name__ == '__main__':
    main()
