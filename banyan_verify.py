# -*- coding: utf-8 -*-
"""板眼标签生成器验证 harness(2026-09-14):生成→MMSFA反对齐→实测每字时长 vs 命令。
验收(计划 docs/plans/banyan-label-generator-2026-09-14.md):
1. 客观:非拖字实测/命令偏差≤15%(MAPE);拖腔字实测量级核对
2. 人耳:另打包。对照行=无dur命令,测引擎自然基线。
配方铁律:方言参考声 d_shandong_m + epoch_2。"""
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

PTEXT = '今儿个天气真好，咱去菜市场，买苹果跟梨，再顺便逛逛书店。'
PWAV = 'dialect_ref/d_shandong_m.wav'
OUT = 'probe_out/banyan'

LINES = ['闲言碎语不要讲', '表一表好汉武二郎', '那武松学拳到过少林寺']


def per_char_ms(wav_path: str, text: str, aligner) -> list:
    words = ' '.join([c for c in text if '一' <= c <= '鿿'])
    aw = aligner.infer(wav_path, words, 'zh')
    return [(x['end'] - x['start']) * 1000 for x in aw]


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    aligner = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    wi.Aligner_Model = aligner
    wi.wordvoice = WordVoice(model_dir='checkpoints/Fun-CosyVoice3-0.5B',
                             llm_path='step2_ckpts/epoch_2_whole.pt',
                             flow_path='checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt',
                             hyper_yaml_path='config/wordvoice.yaml')
    print('MODEL_READY', flush=True)

    rows = generate(LINES, bpm=180)

    # 对照行:无 dur 命令(引擎自然基线)
    torch.manual_seed(1)
    wi.eval(PTEXT, PWAV, LINES[0], {}, f'{OUT}/ctl_无命令对照.wav', 'zh')
    base = per_char_ms(f'{OUT}/ctl_无命令对照.wav', LINES[0], aligner)
    print(f'\n[对照] 无命令 每字均值 {sum(base)/len(base):.0f}ms (n={len(base)})', flush=True)

    for i, r in enumerate(rows):
        torch.manual_seed(1)
        wav = f'{OUT}/line{i+1}_{r["text"][:6]}.wav'
        wi.eval(PTEXT, PWAV, r['text'], r['control_dict'], wav, 'zh')
        info = torchaudio.info(wav)
        total_ms = info.num_frames / info.sample_rate * 1000
        act = per_char_ms(wav, r['text'], aligner)
        cmd = r['control_dict']['dur']
        n = min(len(act), r['n'])
        drag = r['n'] - 1
        body = [(act[j], cmd[j]) for j in range(n) if j != drag]
        mape = sum(abs(a - c) / c for a, c in body) / len(body)
        print(f'\n[{i+1}] {r["text"]} ({"韵" if r["is_rhyme"] else "仄"}收, 命令总和{r["expect_ms"]}ms)', flush=True)
        print(f'    实测总长{total_ms:.0f}ms | 每字: ' +
              ' '.join(f'{act[j]:.0f}' for j in range(n)) + ' (ms)', flush=True)
        print(f'    非拖字MAPE {mape:.0%} | 拖腔字 命令{cmd[drag]}ms 实测{act[drag]:.0f}ms '
              f'({act[drag]/cmd[drag]:.0%})', flush=True)
    print('BANYAN_VERIFY_DONE', flush=True)


if __name__ == '__main__':
    main()
