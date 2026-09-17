# -*- coding: utf-8 -*-
"""⑬标签克隆三组生成(2026-09-14):a=dur/bnd直映 b=五通道 c=纯参考声对照。
每组3seed取中位,speed=1.0(eval默认),纯汉字文本,配方铁律=d_shandong_m+epoch_2。
联间250ms静音拼接与⑫同构。--smoke 只跑 a/s1/单元0。"""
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
CMD = 'probe_out/dur探针/fp13_commands.json'
OUT = 'probe_out/dur探针/fp13_units'
GAP_MS = 250
SEEDS = (1, 2, 3)


def load_lines() -> list:
    lines = []
    for ln in open(BASE + '星爷.txt', encoding='utf-8'):
        t = ''.join(c for c in ln.strip() if '一' <= c <= '鿿')
        if t:
            lines.append(t)
    return lines


def main(smoke: bool = False) -> None:
    os.makedirs(OUT, exist_ok=True)
    cmd = json.load(open(CMD, encoding='utf-8'))
    for grp in ('a', 'b'):  # JSON 把 int 键转成了 str,复原
        for u in cmd[grp]:
            for key in u:
                u[key] = {int(i): v for i, v in u[key].items()}
    lines = load_lines()
    texts = [''.join(lines[i:i + 2]) for i in range(0, len(lines), 2)]
    assert len(texts) == cmd['meta']['n_units'], '单元数不一致'
    plan = [('a', cmd['a']), ('b', cmd['b']), ('c', [dict() for _ in texts])]
    if smoke:
        plan = [plan[0][:1] + ([plan[0][1][0]],)]  # 仅 a 组单元0
        seeds = (1,)
    else:
        seeds = SEEDS

    wi.Aligner_Model = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    wi.wordvoice = WordVoice(model_dir='checkpoints/Fun-CosyVoice3-0.5B',
                             llm_path='step2_ckpts/epoch_2_whole.pt',
                             flow_path='checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt',
                             hyper_yaml_path='config/wordvoice.yaml')
    print('MODEL_READY', flush=True)

    for grp, cds in plan:
        for seed in seeds:
            fin = f'probe_out/dur探针/⑬{grp}_seed{seed}.wav'
            if not smoke and os.path.exists(fin):
                print(f'SKIP {grp} s{seed} 已有整段 {fin}', flush=True)
                continue
            idxs = [0] if smoke else range(len(texts))
            wavs, exp_tot, real_tot = [], 0, 0
            for k in idxs:
                torch.manual_seed(seed)
                wav = f'{OUT}/{grp}_{k:02d}_s{seed}.wav'
                exp = sum(cds[k]['dur'].values()) if 'dur' in cds[k] else None
                wi.eval(PTEXT, PWAV, texts[k], cds[k], wav, 'zh')
                real = torchaudio.info(wav).num_frames / torchaudio.info(wav).sample_rate * 1000
                wavs.append(wav)
                if exp:
                    exp_tot += exp
                    real_tot += real
                print(f'UNIT {grp} s{seed} [{k + 1:02d}/{len(texts)}] {len(texts[k])}字 '
                      f'命令{exp}ms 实测{real:.0f}ms ({real / exp:.0%})' if exp else
                      f'UNIT {grp} s{seed} [{k + 1:02d}/{len(texts)}] {len(texts[k])}字 '
                      f'无命令 实测{real:.0f}ms', flush=True)
            if smoke:
                print('SMOKE_DONE', flush=True)
                return
            # 拼接(联间静音250ms,⑫同构)
            gap = torch.zeros(1, int(GAP_MS / 1000 * 24000))
            parts = []
            for j, w in enumerate(wavs):
                parts.append(torchaudio.load(w)[0])
                if j < len(wavs) - 1:
                    parts.append(gap)
            full = torch.cat(parts, dim=1)
            out = f'probe_out/dur探针/⑬{grp}_seed{seed}.wav'
            torchaudio.save(out, full, 24000)
            pct = f' ({real_tot / exp_tot:.0%})' if exp_tot else ''
            print(f'GROUP {grp} s{seed} 整段{full.shape[1] / 24000:.1f}s '
                  f'命令总{exp_tot}ms 实测总{real_tot}ms{pct} → {out}', flush=True)
    print('RUN13_DONE', flush=True)


if __name__ == '__main__':
    main(smoke='--smoke' in sys.argv)
