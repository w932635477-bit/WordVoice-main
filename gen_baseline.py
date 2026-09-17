# -*- coding: utf-8 -*-
"""0.0 方言基线快照生成(docs/design/dialect-baseline-instructions.md 清单落地)。

A 臂 16 条:llm.pt + inference_zero_shot(种子克隆,test_dialect5/test_seed_wordvoice 活路径)
B 臂 4 条:llm.rl.pt + inference_instruct2(增强文案,test_instruct_rl 活路径)
seed:每条前 torch.manual_seed(20260910 + i);第 01 条双跑比特自校验(P5)。
输出 outputs/dialect_baseline/bb_{i:02d}_{arm}_{dialect}.wav(不入库)。
"""
import sys
import os
import json
import time
import hashlib

import torch
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')

from cosyvoice.cli.cosyvoice import WordVoice  # noqa: E402

MODEL_DIR = 'checkpoints/Fun-CosyVoice3-0.5B'
C3 = 'You are a helpful assistant.<|endofprompt|>'
BASE_SEED = 20260910
OUT_DIR = '../../outputs/dialect_baseline'
B_REF = 'dialect_ref/zh_cn.wav'  # B 臂只提音色(婷婷)

REG = json.load(open('dialect_ref/registry.json'))


def seed_wav(key):
    return REG[key]['wav']


def seed_text(key):
    return REG[key]['transcript']


# (idx, arm, dialect, seed_key_or_None, tts_text, instruct_or_None)
ITEMS = [
    (1,  'clone', 'shandong', 'd_shandong_m', '竹板这么一打呀,别的咱不夸,夸一夸山东大葱顶呱呱。', None),
    (2,  'clone', 'shandong', 'd_shandong_f', '今天天气真正好,咱们一起把集赶,买了苹果再买梨,顺道逛逛书店去。', None),
    (3,  'clone', 'shandong', 'd_shandong_m', '俺们家今儿个炖了大锅菜,你搁这儿吃完了再走呗。', None),
    (4,  'clone', 'shandong', 'd_shandong_f', '你看这天儿,眼瞅着要下雨,赶紧把衣裳收家去。', None),
    (5,  'clone', 'shandong', 'd_shandong_m', '打南边来了个喇嘛,手里提拉着五斤鳎目,打北边来了个哑巴,腰里别着喇叭。', None),
    (6,  'clone', 'shandong', 'd_shandong_f', '说光阴,道光阴,光阴好比河中水,只能流去不流回。', None),
    (7,  'clone', 'shandong', 'd_shandong_m', '这事儿你放心,俺保证给你办得妥妥当当,误不了。', None),
    (8,  'clone', 'shandong', 'd_shandong_f', '吃葡萄不吐葡萄皮儿,不吃葡萄倒吐葡萄皮儿。', None),
    (9,  'clone', 'shandong', 'd_shandong_m', '闲言碎语不要讲,表一表好汉武二郎,那武松学拳到过少林寺,功夫练到八年上。', None),
    (10, 'clone', 'shandong', 'd_shandong_f', '恁这人咋这样呢,说好了八点,现在都九点半了。', None),
    (11, 'clone', 'shandong', 'd_shandong_m', '老张头提溜着鸟笼子,慢悠悠地溜达到胡同口,碰见老李头,俩人蹲墙根儿晒着太阳拉了半晌呱。', None),
    (12, 'clone', 'shandong', 'd_shandong_f', '春风吹,战鼓擂,如今世界上到底谁怕谁。', None),
    (13, 'clone', 'shandong', 'd_shandong_m', '白搭了,这趟买卖砸了,赔得干干净净,一分钱没落下。', None),
    (14, 'clone', 'yue',      'zh_hk',        '今天天气好好,我哋一齐去街市,买啲苹果同梨。', None),
    (15, 'clone', 'sichuan',  'd_sichuan_m',  '今天天气巴适得板,我们一起去菜市场,买点儿苹果跟梨儿。', None),
    (16, 'clone', 'dongbei',  'd_dongbei_m',  '今儿个天儿贼拉好,咱俩一块儿去菜市场,整点儿苹果和梨。', None),
    (17, 'instruct', 'shandong', None, '俺们家今儿个炖了大锅菜,你搁这儿吃完了再走呗。', '请用地道的山东话表达,口音要浓。<|endofprompt|>'),
    (18, 'instruct', 'shandong', None, '竹板这么一打呀,别的咱不夸,夸一夸山东大葱顶呱呱。', '请用地道的山东话表达,口音要浓。<|endofprompt|>'),
    (19, 'instruct', 'sichuan',  None, '今天天气巴适得板,我们一起去菜市场,买点儿苹果跟梨儿。', '请用地道的四川话表达,口音要浓。<|endofprompt|>'),
    (20, 'instruct', 'yue',      None, '今天天气好好,我哋一齐去街市,买啲苹果同梨。', '请用广东话表达。<|endofprompt|>'),
]


def md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def gen_one(model, item, out_path):
    idx, arm, dialect, seed_key, tts_text, instruct = item
    torch.manual_seed(BASE_SEED + idx)
    t0 = time.time()
    if arm == 'clone':
        prompt_text = C3 + seed_text(seed_key)
        for j in model.inference_zero_shot(tts_text, prompt_text, seed_wav(seed_key), text_frontend=False):
            speech = j['tts_speech']
    else:
        for j in model.inference_instruct2(tts_text, instruct, B_REF):
            speech = j['tts_speech']
    torchaudio.save(out_path, speech, model.sample_rate)
    dur = speech.shape[1] / model.sample_rate
    print(f"[{idx:02d}|{arm}|{dialect}] {dur:.1f}s -> {out_path}  耗时{time.time()-t0:.1f}s", flush=True)
    return dur


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    report = []

    # ---- A 臂:llm.pt 种子克隆 ----
    print("加载 A 臂模型 llm.pt ...", flush=True)
    t0 = time.time()
    model = WordVoice(model_dir=MODEL_DIR)
    print(f"A 臂加载完毕 {time.time()-t0:.1f}s", flush=True)

    # 自校验(P5):第 01 条同 seed 双跑,比特一致才算 seed 固定成立
    a_items = [it for it in ITEMS if it[1] == 'clone']
    chk1, chk2 = f'{OUT_DIR}/_selfcheck_1.wav', f'{OUT_DIR}/_selfcheck_2.wav'
    gen_one(model, a_items[0], chk1)
    gen_one(model, a_items[0], chk2)
    same = md5(chk1) == md5(chk2)
    print(f"[selfcheck] seed 双跑比特一致={same}", flush=True)
    report.append(f'selfcheck_bitidentical={same}')

    for it in a_items:
        idx, arm, dialect = it[0], it[1], it[2]
        out = f'{OUT_DIR}/bb_{idx:02d}_{arm}_{dialect}.wav'
        try:
            d = gen_one(model, it, out)
            report.append(f'{idx:02d} {arm} {dialect} OK {d:.1f}s')
        except Exception as e:
            report.append(f'{idx:02d} {arm} {dialect} FAIL {type(e).__name__}: {e}')
            print(f"[{idx:02d}] FAIL {e}", flush=True)

    del model

    # ---- B 臂:llm.rl.pt 增强 instruct ----
    print("加载 B 臂模型 llm.rl.pt ...", flush=True)
    t0 = time.time()
    model = WordVoice(model_dir=MODEL_DIR, llm_path=f'{MODEL_DIR}/llm.rl.pt')
    print(f"B 臂加载完毕 {time.time()-t0:.1f}s", flush=True)

    for it in [x for x in ITEMS if x[1] == 'instruct']:
        idx, arm, dialect = it[0], it[1], it[2]
        out = f'{OUT_DIR}/bb_{idx:02d}_{arm}_{dialect}.wav'
        try:
            d = gen_one(model, it, out)
            report.append(f'{idx:02d} {arm} {dialect} OK {d:.1f}s')
        except Exception as e:
            report.append(f'{idx:02d} {arm} {dialect} FAIL {type(e).__name__}: {e}')
            print(f"[{idx:02d}] FAIL {e}", flush=True)

    print("\n===== 生成报告 =====", flush=True)
    for line in report:
        print(line, flush=True)
    n_ok = sum(1 for l in report if ' OK ' in l)
    print(f"完成 {n_ok}/20", flush=True)


if __name__ == '__main__':
    main()
