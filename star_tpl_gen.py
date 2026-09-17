# -*- coding: utf-8 -*-
"""星爷真模板直灌判别实验(2026-09-17):tpl_std.json 真板眼→WordVoice dur/bnd 命令。
同源判别的 WordVoice 侧:DiffSinger C3(同 tpl 直灌)已判飘=语料形态天花板;
本件测 WordVoice 执行层能否吃真板眼(零样本引擎,无语料形态问题,卡点仅 seed 随机性)。
单变量:只换骨架(banyan 规则件→tpl 真值),引擎/参考声/文本/seed 全同 star_full_gen。
输出 probe_out/banyan_tpl/unit_XX.wav;判据预注册:人耳听板眼对不对(用户裁决),
仪器仅初筛(命令 vs 实测时长执行比,对照 exp13 的 0.87)。
"""
import json
import os
import sys

import torch
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')
import wordvoice_infer as wi  # noqa: E402
from cosyvoice.cli.cosyvoice import WordVoice  # noqa: E402
from get_timestamp_mmsfa import MMSFA_Aligner  # noqa: E402

BASE = '/Users/weilei/DialVox Studio/星爷_副本2/'
PTEXT = '今儿个天气真好，咱去菜市场，买苹果跟梨，再顺便逛逛书店。'
PWAV = 'dialect_ref/d_shandong_m.wav'
OUT = 'probe_out/banyan_tpl'
N_UNITS = 4            # 前四单元(与当年 unit_00-03 同范围可直比)
GAP_MS = 250           # 联间板落静音(同 star_full_gen)
TOKEN_MS = 40          # 引擎 dur token 格(banyan_gen 对齐)
MAX_DUR_MS = 1000      # 生成器硬顶(1200 档探针崩溃 36%)
BND_EDGES = [25, 50, 180, 400]  # b0/b1/b2/b3/b4 边界 ms(b0=连读不给)

TPL = json.load(open(BASE + 'tpl_std.json'))['std']


def q(ms: float) -> int:
    """量化 40ms token 格并夹硬顶(同 banyan_gen._q)。"""
    return max(TOKEN_MS, min(int(round(ms / TOKEN_MS)) * TOKEN_MS, MAX_DUR_MS))


def bnd_of(gap_ms: float) -> str | None:
    """气口分档;b0(连读)返回 None 不给命令。"""
    for lvl, edge in enumerate(BND_EDGES):
        if gap_ms <= edge:
            return None if lvl == 0 else f'b{lvl}'
    return 'b4'


def rows_from_tpl() -> list:
    """tpl 真值逐行产 control_dict。dur=字唱段真值量化;bnd=字后气口真值分档,
    行末字 bnd=跨行真气口(下一行 onset-本行 end;末行=联间拼接静音,不给)。"""
    CS = [0] + [sum(TPL['line_lens'][:i + 1]) for i in range(len(TPL['line_lens']))]
    texts, onsets, ends, durs = TPL['texts'], TPL['onsets'], TPL['ends'], TPL['durs']
    gaps = TPL['gaps']
    out = []
    for k, n in enumerate(TPL['line_lens']):
        lo = CS[k]
        dur, bnd = {}, {}
        for j in range(n):
            dur[j] = q(durs[lo + j] * 1000)
            if j < n - 1:
                b = bnd_of(gaps[lo + j] * 1000)
                if b:
                    bnd[j] = b
        if k < len(CS) - 2:  # 行末跨行气口(末行=拼接静音不给)
            b = bnd_of((onsets[CS[k + 1]] - ends[CS[k + 1] - 1]) * 1000)
            if b:
                bnd[n - 1] = b
        chars = ''.join(texts[lo:lo + n])
        out.append({'text': chars, 'n': n, 'control_dict': {'dur': dur, 'bnd': bnd},
                    'expect_ms': sum(dur.values())})
    return out


def merge_unit(rows: list) -> dict:
    """两行合一单元(同 star_full_gen)。"""
    text = ''.join(r['text'] for r in rows)
    dur, bnd = {}, {}
    off = 0
    for r in rows:
        for j, v in r['control_dict']['dur'].items():
            dur[off + j] = v
        for j, v in r['control_dict']['bnd'].items():
            bnd[off + j] = v
        off += r['n']
    return {'text': text, 'control_dict': {'dur': dur, 'bnd': bnd},
            'n': off, 'expect_ms': sum(dur.values())}


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    wi.Aligner_Model = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    wi.wordvoice = WordVoice(model_dir='checkpoints/Fun-CosyVoice3-0.5B',
                             llm_path='step2_ckpts/epoch_2_whole.pt',
                             flow_path='checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt',
                             hyper_yaml_path='config/wordvoice.yaml')
    print('MODEL_READY', flush=True)

    lines = [''.join(c for c in ln.strip() if '一' <= c <= '鿿')
             for ln in open(BASE + '星爷.txt', encoding='utf-8')]
    lines = [t for t in lines if t]
    rows = rows_from_tpl()
    for i, r in enumerate(rows):
        assert r['text'] == lines[i], (i, r['text'], lines[i])  # tpl 与原文对齐校验
    units = [merge_unit(rows[i:i + 2]) for i in range(0, N_UNITS * 2, 2)]
    print(f'{len(rows)}行 tpl,取前{N_UNITS}单元 命令总长'
          f'{sum(u["expect_ms"] for u in units)}ms', flush=True)

    for k, u in enumerate(units):
        torch.manual_seed(1)
        wav = f'{OUT}/unit_{k:02d}.wav'
        wi.eval(PTEXT, PWAV, u['text'], u['control_dict'], wav, 'zh')
        info = torchaudio.info(wav)
        real = info.num_frames / info.sample_rate * 1000
        print(f'[{k + 1:02d}/{len(units)}] {u["n"]}字 命令{u["expect_ms"]}ms '
              f'实测{real:.0f}ms ({real / u["expect_ms"]:.0%})', flush=True)
    print('TPL_GEN_DONE', flush=True)


if __name__ == '__main__':
    main()
