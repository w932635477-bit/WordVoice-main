# -*- coding: utf-8 -*-
"""批量生成方言种子:官方 README 11 个显式方言 × 男女声,llm.rl.pt instruct 指令通道。

已验证:RL_sichuan/RL_cantonese 判听为真方言(2026-09-07 用户裁决)。
山东话已知滑回普通话,照常生成,注册表标注占位。
输出 dialect_ref/d_{code}_{f|m}.wav + 更新 registry.json。
"""
import sys
import os
import json
import time
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')

from cosyvoice.cli.cosyvoice import WordVoice

MODEL_DIR = 'checkpoints/Fun-CosyVoice3-0.5B'
SEED_TEXT = '今天天气真好，我们一起去菜市场，买了苹果和梨，还顺便逛了逛书店。'

DIALECTS = [
    ('yue',      '广东话'),
    ('minnan',   '闽南话'),
    ('sichuan',  '四川话'),
    ('dongbei',  '东北话'),
    ('shaanxi',  '陕西话'),
    ('jin',      '山西话'),
    ('shanghai', '上海话'),
    ('tianjin',  '天津话'),
    ('shandong', '山东话'),
    ('ningxia',  '宁夏话'),
    ('gansu',    '甘肃话'),
]
GENDERS = [('f', 'dialect_ref/zh_cn.wav'), ('m', 'dialect_ref/male_ref.wav')]
SLIDE_BACK = {'shandong'}  # 判听滑回普通话的方言,注册表标注占位


def main():
    print("加载 llm.rl.pt(RL版,方言指令通道)...")
    t0 = time.time()
    model = WordVoice(model_dir=MODEL_DIR, llm_path=f'{MODEL_DIR}/llm.rl.pt')
    print(f"加载完毕 {time.time()-t0:.1f}s")

    for code, name in DIALECTS:
        for g, ref in GENDERS:
            out = f'dialect_ref/d_{code}_{g}.wav'
            if os.path.exists(out):
                print(f"[skip] {out} 已存在")
                continue
            t2 = time.time()
            for j in model.inference_instruct2(SEED_TEXT, f'用{name}说这句话<|endofprompt|>', ref):
                speech = j['tts_speech']
            torchaudio.save(out, speech, model.sample_rate)
            print(f"[{code}_{g}] {speech.shape[1]/model.sample_rate:.1f}s -> {out}  耗时{time.time()-t2:.1f}s")

    # 更新注册表
    with open('dialect_ref/registry.json') as f:
        reg = json.load(f)
    for code, name in DIALECTS:
        for g, _ in GENDERS:
            gname = '女声' if g == 'f' else '男声'
            entry = {
                'label': f'{name}({gname})',
                'wav': f'dialect_ref/d_{code}_{g}.wav',
                'transcript': SEED_TEXT,
            }
            if code in SLIDE_BACK:
                entry['note'] = '本地判听滑回普通话,占位——待真人录音替换'
            reg[f'd_{code}_{g}'] = entry
    with open('dialect_ref/registry.json', 'w') as f:
        json.dump(reg, f, ensure_ascii=False, indent=2)
    print(f"注册表已更新: {len(reg)} 条(含 _doc)")


if __name__ == '__main__':
    main()
