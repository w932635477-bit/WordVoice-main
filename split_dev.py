# -*- coding: utf-8 -*-
"""t5: dev 51.4h 切分——固定种子抽 2000 句进 cv 槽,其余进 train 槽(设计文档阶段1,零改代码只造数据)。

槽位对应 run_wordvoice.sh stage0 的 {split}.jsonl 消费格式:
  dev_cv2k.jsonl  -> cv/heldout 槽(塞 dev 位)
  train_main.jsonl -> 训练槽(塞 train-0 位)
P5 自校验:行数守恒 + utt 无交无漏 + 两槽时长统计。
"""
import json
import random

SRC = 'datasets/wordvoice-5a-zh/dev.jsonl'
OUT_CV = 'datasets/wordvoice-5a-zh/dev_cv2k.jsonl'
OUT_TRAIN = 'datasets/wordvoice-5a-zh/train_main.jsonl'
SEED = 20260910
N_CV = 2000

rows = [json.loads(l) for l in open(SRC, encoding='utf-8')]
utts_src = [r['utt'] for r in rows]
random.seed(SEED)
shuffled = rows[:]
random.shuffle(shuffled)
cv, train = shuffled[:N_CV], shuffled[N_CV:]

with open(OUT_CV, 'w', encoding='utf-8') as f:
    for r in cv:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
with open(OUT_TRAIN, 'w', encoding='utf-8') as f:
    for r in train:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

# ---- P5 自校验 ----
cv_utts = {r['utt'] for r in cv}
train_utts = {r['utt'] for r in train}
src_set = set(utts_src)
assert len(rows) == len(cv) + len(train), '行数不守恒'
assert len(cv_utts) == N_CV and len(train_utts) == len(train), 'utt 有重复'
assert cv_utts & train_utts == set(), '两槽有交集'
assert cv_utts | train_utts == src_set, '有句子丢失'

h = lambda rs: sum(r['duration'] for r in rs) / 3600
print(f'源 dev.jsonl: {len(rows)} 句 {h(rows):.2f}h')
print(f'cv 槽 dev_cv2k.jsonl:   {len(cv)} 句 {h(cv):.2f}h')
print(f'train 槽 train_main.jsonl: {len(train)} 句 {h(train):.2f}h')
print('自校验全过:行数守恒/无交/无漏/无重复')
