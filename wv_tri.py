# WordVoice 三测生成(2026-09-02 预注册,判据跑前写死于 docs/research/moss-interface-tooling-feasibility.md §二):
#   J1 控制有效性:10 句中性句 × (默认版 / 控制版),控制=目标词双字 dur=900ms + eng=0.9
#     盲听问「哪一版目标词更重/更长」,正确识别 >=7/10 = 控制活; <5/10 = 虚标判死
#   J2 音色:山东数来宝行 0-9 汉字 × 星爷 24k ref 自由克隆,vs MOSS #41 同行成品(e41_seg_XX)
#     盲听问「哪一版更像星爷」,WordVoice 得票 >=3/10 = 过线(诚实交代:MOSS 版=拼音方言,WordVoice 版=汉字普通话)
#   J3 快板域:板眼最强两行(行8 气口4 / 行23 CV=0.82) × (自由版 / 板眼回灌版 durs+gaps->dur+bnd)
#     耳裁「板眼律动存在(快板味) vs 朗诵腔」——J3 材料身份公开,绝对判断非二选一
#   随机化:每组 X/Y 随机(random.seed(20260902)),答案落 key json,先不交付
#   断点续跑:tmp 生成文件已存在即跳过;盲听对+key 已存在即不重随机
# 运行:cd models/WordVoice-main && .venv/bin/python wv_tri.py 2>&1 | tee wv_tri_run.log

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

# --- J1:10 句中性句(纯汉字无标点,目标词句中唯一)---
J1 = [
    ("明天早上的火车会直接开往北京站", "北京"),
    ("这道数学题的答案其实非常简单", "非常"),
    ("图书馆里的学生都在安静地看书", "安静"),
    ("妈妈说晚饭吃饺子还要配点醋", "饺子"),
    ("公司通知大家下周一统一穿正装", "统一"),
    ("小区门口新开了一家早餐店", "早餐"),
    ("他每天坚持跑步已经整整三年了", "坚持"),
    ("这部电影的结尾让人非常感动", "结尾"),
    ("周末我们打算去山上露营看星星", "露营"),
    ("老师让同学们把课文朗读一遍", "朗读"),
]

# --- J2:山东数来宝行 0-9 ---
TPL = json.load(open(ROOT / 'templates/_intake/山东数来宝/tpl_std.json'))['std']
_bounds = [0]
for _ln in TPL['line_lens']:
    _bounds.append(_bounds[-1] + _ln)

def line_text(r):
    return ''.join(TPL['texts'][_bounds[r]:_bounds[r + 1]])

J2_ROWS = list(range(10))

# --- J3:行 8(气口4)+ 行 23(CV 0.82) ---
J3_ROWS = [8, 23]

def gap_to_bnd(g):
    if g <= 0.001:
        return 'b0'
    if g <= 0.05:
        return 'b1'
    if g <= 0.18:
        return 'b2'
    if g <= 0.4:
        return 'b3'
    return 'b4'

def j3_control(r):
    durs = TPL['durs'][_bounds[r]:_bounds[r + 1]]
    gaps = TPL['gaps'][_bounds[r]:_bounds[r + 1]]
    return {
        'dur': {i: int(round(d * 1000)) for i, d in enumerate(durs)},
        'bnd': {i: gap_to_bnd(g) for i, g in enumerate(gaps)},
    }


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


def blind_pair(k, wav_a, wav_b, prefix, key_path, a_label):
    """X/Y 随机拼盲听对;拼完立即写 key(崩了也不丢身份)"""
    fx = OUT / f'{prefix}_blind_{k:02d}_X.wav'
    fk = OUT / f'{prefix}_blind_{k:02d}_Y.wav'
    if fx.exists() and fk.exists() and key_path.exists():
        return
    order = random.choice(['XY', 'YX'])
    shutil.copy(wav_a if order == 'XY' else wav_b, fx)
    shutil.copy(wav_b if order == 'XY' else wav_a, fk)
    key = load_key(key_path)
    key[f'pair_{k:02d}'] = {'X': a_label if order == 'XY' else 'other',
                            'order': order}
    json.dump(key, open(key_path, 'w'), ensure_ascii=False, indent=1)


def load_key(path):
    if path.exists():
        return json.load(open(path))
    return {}


def main():
    random.seed(20260902)

    # 初始化模型(全三测共享)
    wi.Aligner_Model = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    wi.wordvoice = WordVoice(
        model_dir='checkpoints/Fun-CosyVoice3-0.5B',
        llm_path='checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt',
        flow_path='checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt',
        hyper_yaml_path='config/wordvoice.yaml',
    )

    # ===== J1 =====
    for i, (text, target) in enumerate(J1):
        assert text.count(target) == 1, f"目标词不唯一: {text}"
        idx = text.find(target)
        assert all('一' <= c <= '鿿' for c in text), f"非纯汉字: {text}"
        print(f"\n===== J1 句{i+1}: 目标『{target}』@{idx} =====")
        gen(f'j1_{i+1:02d}_default.wav', text, {}, 2100 + i)
        gen(f'j1_{i+1:02d}_ctrl.wav', text,
            {'dur': {idx: 900, idx + 1: 900}, 'eng': {idx: 0.9, idx + 1: 0.9}},
            2200 + i)

    # ===== J2 =====
    for r in J2_ROWS:
        print(f"\n===== J2 行{r}: {line_text(r)} =====")
        gen(f'j2_L{r:02d}.wav', line_text(r), {}, 2300 + r)

    # ===== J3 =====
    for r in J3_ROWS:
        print(f"\n===== J3 行{r}: {line_text(r)} =====")
        free = gen(f'j3_L{r:02d}_free.wav', line_text(r), {}, 2500 + r)
        ctrl = gen(f'j3_L{r:02d}_ctrl.wav', line_text(r), j3_control(r), 2600 + r)
        # 交付名(公开身份,直接拷)
        shutil.copy(free, OUT / f'wv_j3_L{r:02d}_free.wav')
        shutil.copy(ctrl, OUT / f'wv_j3_L{r:02d}_ctrl.wav')

    # ===== 盲听对拼装(J1/J2;拼一组写一组,崩了不丢身份)=====
    for i, (text, target) in enumerate(J1):
        blind_pair(i + 1, TMP / f'j1_{i+1:02d}_ctrl.wav', TMP / f'j1_{i+1:02d}_default.wav',
                   'wv_j1', OUT / 'wv_j1_key.json', a_label='ctrl')
    for k, r in enumerate(J2_ROWS):
        blind_pair(k + 1, TMP / f'j2_L{r:02d}.wav', OUT / f'e41_seg_{r:02d}.wav',
                   'wv_j2', OUT / 'wv_j2_key.json', a_label='wordvoice')

    print("\n===== 汇总 =====")
    print("J1:", sorted(p.name for p in OUT.glob('wv_j1_blind_*')))
    print("J2:", sorted(p.name for p in OUT.glob('wv_j2_blind_*')))
    print("J3:", sorted(p.name for p in OUT.glob('wv_j3_*')))
    print("key: wv_j1_key.json / wv_j2_key.json(先不交付,答完对)")


if __name__ == '__main__':
    main()
