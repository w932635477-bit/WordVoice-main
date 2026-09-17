# -*- coding: utf-8 -*-
"""星爷整段连排生成(2026-09-14):板式代数 240BPM(星爷实测拍速)→19 气口单元(两行一联,
联内行间气口由 bnd 标签生成,联间板落 500ms 静音)→拼接整段。配方铁律:方言参考声+epoch_2。"""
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
from banyan_gen import generate  # noqa: E402

BASE = '/Users/weilei/DialVox Studio/星爷_副本2/'
PTEXT = '今儿个天气真好，咱去菜市场，买苹果跟梨，再顺便逛逛书店。'
PWAV = 'dialect_ref/d_shandong_m.wav'
OUT = 'probe_out/banyan'
GAP_MS = 250      # 联间板落静音
BPM = 300         # 星爷实测整槽拍速


def load_lines() -> list:
    lines = []
    for ln in open(BASE + '星爷.txt', encoding='utf-8'):
        t = ''.join(c for c in ln.strip() if '一' <= c <= '鿿')
        if t:
            lines.append(t)
    return lines


def merge_unit(rows: list) -> dict:
    """两行合一单元:第二行 dur/bnd 键+n1 偏移;文本直连(行间气口走 bnd 标签)。"""
    text = ''.join(r['text'] for r in rows)
    dur, bnd = {}, {}
    off = 0
    for r in rows:
        for j, v in r['control_dict']['dur'].items():
            dur[off + j] = v
        for j, v in r['control_dict']['bnd'].items():
            bnd[off + j] = v
        off += r['n']
    expect = sum(dur.values())
    return {'text': text, 'control_dict': {'dur': dur, 'bnd': bnd}, 'n': off, 'expect_ms': expect}


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    wi.Aligner_Model = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    wi.wordvoice = WordVoice(model_dir='checkpoints/Fun-CosyVoice3-0.5B',
                             llm_path='step2_ckpts/epoch_2_whole.pt',
                             flow_path='checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt',
                             hyper_yaml_path='config/wordvoice.yaml')
    print('MODEL_READY', flush=True)

    lines = load_lines()
    rows = generate(lines, bpm=BPM)
    units = [merge_unit(rows[i:i + 2]) for i in range(0, len(rows), 2)]
    print(f'{len(lines)}行→{len(units)}单元 命令总长{sum(u["expect_ms"] for u in units)}ms '
          f'+联间静音{(len(units)-1)*GAP_MS}ms', flush=True)

    wavs = []
    for k, u in enumerate(units):
        torch.manual_seed(1)
        wav = f'{OUT}/unit_{k:02d}.wav'
        wi.eval(PTEXT, PWAV, u['text'], u['control_dict'], wav, 'zh')
        info = torchaudio.info(wav)
        real = info.num_frames / info.sample_rate * 1000
        wavs.append(wav)
        print(f'[{k+1:02d}/{len(units)}] {u["n"]}字 命令{u["expect_ms"]}ms 实测{real:.0f}ms '
              f'({real/u["expect_ms"]:.0%})', flush=True)

    # 拼接:单元直连 + 联间 GAP_MS 静音
    gap = torch.zeros(1, int(GAP_MS / 1000 * 24000))
    parts = []
    for k, w in enumerate(wavs):
        a, sr = torchaudio.load(w)
        parts.append(a)
        if k < len(wavs) - 1:
            parts.append(gap)
    full = torch.cat(parts, dim=1)
    out = f'{OUT}/star_full_校准300bpm.wav'
    torchaudio.save(out, full, 24000)
    print(f'整段 {full.shape[1]/24000:.1f}s → {out}', flush=True)
    print('STAR_GEN_DONE', flush=True)


if __name__ == '__main__':
    main()
