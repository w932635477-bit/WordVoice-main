# -*- coding: utf-8 -*-
"""保真度评分:funasr Paraformer-zh 转写 fidelity/*.wav,与目标文本算编辑距离字准率。
用法(5A venv):python probe_score.py <wav_dir>"""
import json
import os
import subprocess
import sys
import tempfile

TARGET = '武松打虎真好汉'


def lev(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, 1):
            prev, dp[j] = dp[j], min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != cb))
    return dp[-1]


def main(wav_dir: str) -> None:
    from funasr import AutoModel
    m = AutoModel(model='paraformer-zh', vad_model='fsmn-vad',
                  disable_update=True, cpu_threads=4)
    rows = []
    for fn in sorted(os.listdir(wav_dir)):
        if not fn.endswith('.wav'):
            continue
        r = m.generate(input=os.path.join(wav_dir, fn), batch_size_s=300)
        txt = ''.join(x['text'] for x in r).replace(' ', '')
        acc = 1 - lev(txt, TARGET) / max(len(TARGET), len(txt))
        rows.append((fn[:-4], txt, acc))
        print(f'{fn[:-4]:22s} 准确率{acc:5.0%}  转写: {txt}', flush=True)
    print('\n按条件聚合(平均字准率):')
    agg = {}
    for name, _, acc in rows:
        agg.setdefault(name.rsplit('_s', 1)[0], []).append(acc)
    for k, v in sorted(agg.items()):
        print(f'  {k:18s} {sum(v)/len(v):5.0%}  ({len(v)}段)')


if __name__ == '__main__':
    main(sys.argv[1])
