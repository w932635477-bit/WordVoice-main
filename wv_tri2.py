# 补三测生成(2026-09-02 预注册,判据跑前写死于 docs/research/moss-interface-tooling-feasibility.md §五):
#   J4 重音(eng 单独):J1 前 8 句 × (eng=0.95 / eng=0.05),只拧目标词两字
#   J5a 音高(pit):同 8 句 × (pit=+0.8 / pit=-0.8)
#   J5b 调形(ton):同 8 句 × (ton=ffall / ton=rise) 极端对先行
#   J6 气口(bnd):山东数来宝行 0/4/6/16/20/23,各取最大句中气口前字单点 b4,vs 同行 default
#     default 复用:行0/4/6=J2 的 j2_LXX.wav,行23=j3_L23_free.wav;行16/20 新生成
#   机器主裁(音频层,不信自报规划值);盲听对拼一组写一组 key(答案先不交付)
#   断点续跑:tmp 生成文件已存在即跳过;盲听对+key 已存在即不重随机
# 运行:cd models/WordVoice-main && .venv/bin/python wv_tri2.py 2>&1 | tee wv_tri2_run.log
#   烟测:.venv/bin/python wv_tri2.py --smoke  (只生成 1 条 ton,验证唯一未实操的格式)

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

# --- J1 前 8 句(目标词句中唯一,索引已验)---
SENTS = [
    ("明天早上的火车会直接开往北京站", "北京"),    # @12
    ("这道数学题的答案其实非常简单", "非常"),      # @10
    ("图书馆里的学生都在安静地看书", "安静"),      # @9
    ("妈妈说晚饭吃饺子还要配点醋", "饺子"),        # @6
    ("公司通知大家下周一统一穿正装", "统一"),      # @9
    ("小区门口新开了一家早餐店", "早餐"),          # @9
    ("他每天坚持跑步已经整整三年了", "坚持"),      # @3
    ("这部电影的结尾让人非常感动", "结尾"),        # @5
]

# --- J6:6 行 × (行号, 最大句中气口前字索引);气口时长见 §五 ---
J6_ROWS = [(0, 2), (4, 2), (6, 2), (16, 4), (20, 2), (23, 5)]
J6_DEF_SRC = {0: 'j2_L00.wav', 4: 'j2_L04.wav', 6: 'j2_L06.wav', 23: 'j3_L23_free.wav'}

TPL = json.load(open(ROOT / 'templates/_intake/山东数来宝/tpl_std.json'))['std']
_bounds = [0]
for _ln in TPL['line_lens']:
    _bounds.append(_bounds[-1] + _ln)

def line_text(r):
    return ''.join(TPL['texts'][_bounds[r]:_bounds[r + 1]])


def gen(name, text, control, seed):
    out = TMP / name
    if out.exists():
        print(f"[skip] {name}")
        return str(out)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    wi.eval(PROMPT_TEXT, PROMPT_SPEECH, text, control, str(out), 'zh')
    return str(out)


def load_key(path):
    if path.exists():
        return json.load(open(path))
    return {}


def blind_pair(k, wav_a, wav_b, prefix, key_path, a_label):
    """X/Y 随机拼盲听对;拼完立即写 key(崩了也不丢身份)"""
    fx = OUT / f'{prefix}_blind_{k:02d}_X.wav'
    fy = OUT / f'{prefix}_blind_{k:02d}_Y.wav'
    if fx.exists() and fy.exists() and key_path.exists() and f'pair_{k:02d}' in load_key(key_path):
        return
    order = random.choice(['XY', 'YX'])
    shutil.copy(wav_a if order == 'XY' else wav_b, fx)
    shutil.copy(wav_b if order == 'XY' else wav_a, fy)
    key = load_key(key_path)
    key[f'pair_{k:02d}'] = {'X': a_label if order == 'XY' else 'other',
                            'order': order}
    json.dump(key, open(key_path, 'w'), ensure_ascii=False, indent=1)


def init_models():
    wi.Aligner_Model = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    wi.wordvoice = WordVoice(
        model_dir='checkpoints/Fun-CosyVoice3-0.5B',
        llm_path='checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt',
        flow_path='checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt',
        hyper_yaml_path='config/wordvoice.yaml',
    )


def main():
    smoke = '--smoke' in sys.argv
    init_models()

    if smoke:  # ton 是唯一没实操过的格式,先单条验证
        text, target = SENTS[0]
        idx = text.find(target)
        gen('j5b_01_ffall.wav', text, {'ton': {idx: 'ffall', idx + 1: 'ffall'}}, 3500)
        print('[smoke done] ton 格式验证通过')
        return

    # ===== J4 / J5a / J5b(每句两版,只拧目标词两字)=====
    for i, (text, target) in enumerate(SENTS):
        assert text.count(target) == 1 and all('一' <= c <= '鿿' for c in text)
        idx = text.find(target)
        print(f"\n===== 句{i+1}: 目标『{target}』@{idx} =====")
        gen(f'j4_{i+1:02d}_high.wav', text, {'eng': {idx: 0.95, idx + 1: 0.95}}, 3100 + i)
        gen(f'j4_{i+1:02d}_low.wav', text, {'eng': {idx: 0.05, idx + 1: 0.05}}, 3200 + i)
        gen(f'j5a_{i+1:02d}_hi.wav', text, {'pit': {idx: 0.8, idx + 1: 0.8}}, 3300 + i)
        gen(f'j5a_{i+1:02d}_lo.wav', text, {'pit': {idx: -0.8, idx + 1: -0.8}}, 3400 + i)
        gen(f'j5b_{i+1:02d}_ffall.wav', text, {'ton': {idx: 'ffall', idx + 1: 'ffall'}}, 3500 + i)
        gen(f'j5b_{i+1:02d}_rise.wav', text, {'ton': {idx: 'rise', idx + 1: 'rise'}}, 3600 + i)

    # ===== J6:ctrl 单点 b4 + 缺的 default =====
    for r in (16, 20):
        gen(f'j6_L{r:02d}_def.wav', line_text(r), {}, 3750 + r)
    for r, gidx in J6_ROWS:
        print(f"\n===== J6 行{r}: 气口前字@{gidx} =====")
        gen(f'j6_L{r:02d}_ctrl.wav', line_text(r), {'bnd': {gidx: 'b4'}}, 3700 + r)

    # ===== 盲听对拼装(拼一组写一组)=====
    random.seed(20260903)  # 盲听随机与生成 seed 解耦,重 seed 保证断点续跑不乱
    for i, (text, target) in enumerate(SENTS):
        blind_pair(i + 1, TMP / f'j4_{i+1:02d}_high.wav', TMP / f'j4_{i+1:02d}_low.wav',
                   'wv_j4', OUT / 'wv_j4_key.json', a_label='high')
        blind_pair(i + 1, TMP / f'j5a_{i+1:02d}_hi.wav', TMP / f'j5a_{i+1:02d}_lo.wav',
                   'wv_j5a', OUT / 'wv_j5a_key.json', a_label='hi')
        blind_pair(i + 1, TMP / f'j5b_{i+1:02d}_ffall.wav', TMP / f'j5b_{i+1:02d}_rise.wav',
                   'wv_j5b', OUT / 'wv_j5b_key.json', a_label='ffall')
    for k, (r, gidx) in enumerate(J6_ROWS):
        src = TMP / J6_DEF_SRC[r] if r in J6_DEF_SRC else TMP / f'j6_L{r:02d}_def.wav'
        blind_pair(k + 1, TMP / f'j6_L{r:02d}_ctrl.wav', src,
                   'wv_j6', OUT / 'wv_j6_key.json', a_label='ctrl')

    print("\n===== 汇总 =====")
    for p in ['wv_j4', 'wv_j5a', 'wv_j5b', 'wv_j6']:
        print(p, ':', len(list(OUT.glob(f'{p}_blind_*'))), '个盲听文件')
    print("key: wv_j4/j5a/j5b/j6_key.json(先不交付,答完对)")


if __name__ == '__main__':
    main()
