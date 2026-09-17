# -*- coding: utf-8 -*-
"""P2 回读校验(云上跑):训后 ckpt load 回来,对比初始化 llm.pt 参数确实变了。

D3-β 白存盘防线:全零差异=存储链 bug,留现场排查,别关机。
"""
import glob
import os
import sys

import torch

BASE = 'checkpoints/Fun-CosyVoice3-0.5B/llm.pt'
EXP_DIR = 'train_results/exp/wordvoice_llm'

cands = sorted(glob.glob(f'{EXP_DIR}/**/*.pt', recursive=True), key=os.path.getmtime)
if not cands:
    print(f'未找到训后 ckpt,目录内容:')
    for root, dirs, files in os.walk(EXP_DIR):
        for f in files:
            print(' ', os.path.join(root, f))
    sys.exit(1)
ckpt_path = cands[-1]
print(f'对比: {ckpt_path} (最新) vs {BASE}')

base_sd = torch.load(BASE, map_location='cpu')
new_sd = torch.load(ckpt_path, map_location='cpu')

# torchrun 保存的 ckpt 可能包一层 'module'/optimizer state,提取纯模型权重
def model_state(sd):
    if isinstance(sd, dict) and 'module' in sd:
        return sd['module']
    if isinstance(sd, dict) and 'model' in sd:
        return sd['model']
    return sd

base_ms, new_ms = model_state(base_sd), model_state(new_sd)
print(f'初始化参数数: {len(base_ms)}, 训后参数数: {len(new_ms)}')

common = [k for k in base_ms if k in new_ms and torch.is_tensor(base_ms[k])]
print(f'可对比张量数: {len(common)}')
assert common, '没有可对比的公共参数键,检查 ckpt 结构'

n_changed = 0
max_diff = 0.0
for k in common:
    d = (new_ms[k].float() - base_ms[k].float()).abs().max().item()
    max_diff = max(max_diff, d)
    if d > 0:
        n_changed += 1

print(f'有变化的参数: {n_changed}/{len(common)}, 最大绝对差: {max_diff:.6e}')
if n_changed == 0:
    print('FAIL: 全零差异=参数从未更新或存盘存错(D3-β 白存盘),留现场排查!')
    sys.exit(2)
print('PASS: 参数确实变了,存储链健康')
