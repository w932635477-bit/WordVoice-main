# -*- coding: utf-8 -*-
"""星爷模版整段板眼反推(2026-09-14):真人快书每字绝对时长分布 → 语料源方向收敛依据。
方法=star_full_prosody.pt 的 syl_dur_prop(时长占比,提取链已过 tpl_std 四项检查)× wav 总长;
总和精确闭合 71723ms。勿用"单行文本×整段wav"的 MMSFA 独立对齐——错位,每字虚高 10 倍。"""
import sys

import numpy as np
import soundfile as sf
import torch

FREE_MS = 600   # 免训区上界(探针实证免训练可用)


def main() -> None:
    base = '/Users/weilei/DialVox Studio/星爷_副本2/'
    total = sf.info(base + '星爷.wav').duration * 1000
    d = torch.load(base + 'star_full_prosody.pt', map_location='cpu', weights_only=False)
    ms = np.array(d['syl_dur_prop']) * total
    assert abs(ms.sum() - total) / total < 0.01, '占比反推未闭合'
    print(f'总长{total:.0f}ms n={len(ms)}字 整槽拍速≈{total/len(ms):.0f}ms/字 '
          f'({60000/(total/len(ms)):.0f}BPM)')
    print(f'发音分布 p50={np.percentile(ms,50):.0f} p90={np.percentile(ms,90):.0f} '
          f'p99={np.percentile(ms,99):.0f} max={ms.max():.0f}ms')
    for th in (400, 600, 1000, 1400):
        print(f'  >{th}ms: {100*(ms>th).mean():.1f}% ({(ms>th).sum()}字)')
    top = np.sort(ms)[-9:]
    print(f'重拖腔字(>600ms 共{(ms>600).sum()}个)时长: {" ".join(f"{x:.0f}" for x in top)}')


if __name__ == '__main__':
    main()
