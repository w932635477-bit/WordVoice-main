# G3 主体:16 行句中气口回灌(migration-plan G3 预注册,配档跑前写死):
#   gap>=0.30s -> b4,else -> b2;一行多处同灌;def 基线 7 行复用 + 9 行新生成
#   判据:行内气口间隙差(ctrl-def)均值>=+100ms=行达标;>=12/16 行=活
# 运行:cd models/WordVoice-main && .venv/bin/python wv_g3b.py 2>&1 | tee wv_g3b_run.log
import json
import random
import shutil
import sys
from pathlib import Path

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')

import numpy as np
import torch

import wordvoice_infer as wi
from get_timestamp_mmsfa import MMSFA_Aligner
from cosyvoice.cli.cosyvoice import WordVoice

ROOT = Path('/Users/weilei/DialVox Studio')
OUT = ROOT / 'outputs'
TMP = Path('wv_tri_out')
TMP.mkdir(exist_ok=True)

PROMPT_TEXT = "哼还好我拼命的护住了脸，我英俊的相貌才得以保存。今晚要找机会向她来表白，看你个秋香对我动情不动情。"
PROMPT_SPEECH = str(ROOT / 'templates/星爷_12s参考_24k_mono.wav')

TPL = json.load(open(ROOT / 'templates/_intake/山东数来宝/tpl_std.json'))['std']
_bounds = [0]
for _ln in TPL['line_lens']:
    _bounds.append(_bounds[-1] + _ln)

# def 基线复用(J2/J3/J6/G1 既有无 ctrl 同行音频)
DEF_SRC = {0: 'j2_L00.wav', 4: 'j2_L04.wav', 6: 'j2_L06.wav', 16: 'j6_L16_def.wav',
           20: 'j6_L20_def.wav', 23: 'j3_L23_free.wav', 8: 'g1_def.wav'}


def line_text(r):
    return ''.join(TPL['texts'][_bounds[r]:_bounds[r + 1]])


def air_points(r):
    """[(气口前字索引, 档位)] 句中 gap>=0.05s,gap>=0.30->b4 else b2"""
    gaps = TPL['gaps'][_bounds[r]:_bounds[r + 1]]
    return [(i, 'b4' if g >= 0.30 else 'b2')
            for i, g in enumerate(gaps[:len(gaps) - 1]) if g >= 0.05]


def gen(name, r, control, seed):
    out = TMP / name
    if out.exists():
        print(f"[skip] {name}")
        return
    torch.manual_seed(seed)
    np.random.seed(seed)
    wi.eval(PROMPT_TEXT, PROMPT_SPEECH, line_text(r), control, str(out), 'zh')


def main():
    rows = [r for r in range(24) if air_points(r)]
    print(f"气口行: {rows}")
    wi.Aligner_Model = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    wi.wordvoice = WordVoice(
        model_dir='checkpoints/Fun-CosyVoice3-0.5B',
        llm_path='checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt',
        flow_path='checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt',
        hyper_yaml_path='config/wordvoice.yaml',
    )
    # 缺的 def(9 行)
    for r in rows:
        if r not in DEF_SRC:
            gen(f'g3_def_L{r:02d}.wav', r, {}, 4600 + r)
    # ctrl(16 行,一行多点同灌)
    for r in rows:
        ctrl = {i: g for i, g in air_points(r)}
        print(f"===== 行{r}: {ctrl} =====")
        gen(f'g3_ctrl_L{r:02d}.wav', r, {'bnd': ctrl}, 4700 + r)

    # ===== 裁决:行内气口间隙差均值 =====
    print('\n===== G3 裁决(MMS-FA 字间间隙,ctrl-def)=====')
    wins = 0
    for r in rows:
        text = line_text(r)
        pts = [i for i, _ in air_points(r)]
        try:
            wsrc = wi.Aligner_Model.infer(str(TMP / DEF_SRC[r]) if r in DEF_SRC
                                          else str(TMP / f'g3_def_L{r:02d}.wav'), ' '.join(text), 'zh')
            wctr = wi.Aligner_Model.infer(str(TMP / f'g3_ctrl_L{r:02d}.wav'), ' '.join(text), 'zh')
            assert ''.join(w['word'] for w in wsrc) == text
            assert ''.join(w['word'] for w in wctr) == text
        except AssertionError as ex:
            print(f'行{r}: 对齐失败({ex})')
            continue
        diffs = [((wctr[i + 1]['start'] - wctr[i]['end'])
                  - (wsrc[i + 1]['start'] - wsrc[i]['end'])) * 1000 for i in pts]
        ok = np.mean(diffs) >= 100
        wins += ok
        print(f"行{r:2d} 气口@{pts}: 差值{['%+.0fms' % d for d in diffs]} 均值{np.mean(diffs):+.0f}ms"
              f"{'  ✓' if ok else '  ✗'}")
    print(f'\n达标(均值>=+100ms) {wins}/{len(rows)} -> ' +
          ('活(>=12)' if wins >= 12 else '死(<=8)' if wins <= 8 else '弱活'))

    # ===== 盲听对拼装(ctrl vs def)=====
    random.seed(20260904)
    key = {}
    for k, r in enumerate(rows):
        src = TMP / DEF_SRC[r] if r in DEF_SRC else TMP / f'g3_def_L{r:02d}.wav'
        order = random.choice(['XY', 'YX'])
        fx, fy = OUT / f'wv_g3_blind_{k+1:02d}_X.wav', OUT / f'wv_g3_blind_{k+1:02d}_Y.wav'
        shutil.copy(TMP / f'g3_ctrl_L{r:02d}.wav' if order == 'XY' else src, fx)
        shutil.copy(src if order == 'XY' else TMP / f'g3_ctrl_L{r:02d}.wav', fy)
        key[f'pair_{k+1:02d}'] = {'row': r, 'X': 'ctrl' if order == 'XY' else 'def', 'order': order}
    json.dump(key, open(OUT / 'wv_g3_key.json', 'w'), ensure_ascii=False, indent=1)
    print(f"盲听交付: outputs/wv_g3_blind_01-16_X/Y.wav(32个), key=wv_g3_key.json 先不交付")


if __name__ == '__main__':
    main()
