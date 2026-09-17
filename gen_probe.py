# -*- coding: utf-8 -*-
"""训中能力探针(云上 CPU 跑):拿 epoch ckpt 生成 4 句山东克隆,人耳听方言洗没洗。

设计依据 docs/design/autodl-smoke-firsttrain-runbook.md「训中验证」段:
- 强制 CPU(掐 CUDA 在 import torch 之前),绝不与训练抢显存
- 4 句 = 0.0 基线 bb_01/03/04/09 同句/同种子/同 seed → 探针音频可直接对照基线听(门②协议的训中子集)
- 机器活体检查(时长/RMS/削波/NaN)只判「生成没崩」;方言正宗与否 = 人耳终审(P7)
- 首跑自验安排在冒烟段(smoke ckpt 上手动跑一次),首训时零首跑风险
用法: python gen_probe.py [ckpt路径]   # 缺省=最新 epoch_*_whole.pt
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''  # 必须在 import torch 前:探针永远 CPU

import glob
import json
import sys
import time

import torch
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
from cosyvoice.cli.cosyvoice import WordVoice  # noqa: E402

MODEL_DIR = 'checkpoints/Fun-CosyVoice3-0.5B'
C3 = 'You are a helpful assistant.<|endofprompt|>'
BASE_SEED = 20260910  # 与 dialect-baseline-instructions.md 一致
OUT_DIR = 'probe_out'
REPORT = 'probe_report.txt'

REG = json.load(open('dialect_ref/registry.json'))

# (bb_id, seed_key, tts_text) —— 与 0.0 基线清单完全一致,别改句
ITEMS = [
    (1, 'd_shandong_m', '竹板这么一打呀,别的咱不夸,夸一夸山东大葱顶呱呱。'),
    (3, 'd_shandong_m', '俺们家今儿个炖了大锅菜,你搁这儿吃完了再走呗。'),
    (4, 'd_shandong_f', '你看这天儿,眼瞅着要下雨,赶紧把衣裳收家去。'),
    (9, 'd_shandong_m', '闲言碎语不要讲,表一表好汉武二郎,那武松学拳到过少林寺,功夫练到八年上。'),
]


def latest_ckpt():
    cands = sorted(glob.glob('train_results/exp/wordvoice_llm/epoch_*_whole.pt'),
                   key=os.path.getmtime)
    return cands[-1] if cands else None


def alive_check(speech, sr):
    """机器活体检查:只判「生成没崩」,不判音质/方言(那是人耳的事)。"""
    dur = speech.shape[1] / sr
    rms = speech.pow(2).mean().sqrt().item()
    peak = speech.abs().max().item()
    ok = (0.3 < dur < 60) and (rms > 1e-4) and (peak < 0.999) \
        and (not torch.isnan(speech).any().item())
    return ok, dur, rms, peak


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else latest_ckpt()
    if not ckpt or not os.path.exists(ckpt):
        print('未找到 epoch ckpt(先让训练跑完一个 epoch)')
        sys.exit(1)
    tag = os.path.basename(ckpt).replace('.pt', '')
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f'加载 {ckpt}(CPU,约 1-2 分钟)...', flush=True)
    t0 = time.time()
    model = WordVoice(model_dir=MODEL_DIR, llm_path=ckpt)
    print(f'加载完毕 {time.time()-t0:.0f}s', flush=True)

    lines = [f'==== {time.strftime("%H:%M:%S")} {tag} ====']
    n_ok = 0
    for bb_id, key, text in ITEMS:
        out = f'{OUT_DIR}/{tag}_bb_{bb_id:02d}.wav'
        try:
            torch.manual_seed(BASE_SEED + bb_id)
            t1 = time.time()
            for j in model.inference_zero_shot(
                    text, C3 + REG[key]['transcript'], REG[key]['wav'],
                    text_frontend=False):
                speech = j['tts_speech']
            torchaudio.save(out, speech, model.sample_rate)
            ok, dur, rms, peak = alive_check(speech, model.sample_rate)
            n_ok += ok
            lines.append(f'bb_{bb_id:02d} {"ALIVE" if ok else "WARN"} '
                         f'dur={dur:.1f}s rms={rms:.4f} peak={peak:.3f} '
                         f'({time.time()-t1:.0f}s) -> {out}')
        except Exception as e:
            lines.append(f'bb_{bb_id:02d} FAIL {type(e).__name__}: {e}')
        print(lines[-1], flush=True)

    verdict = 'ALIVE' if n_ok == len(ITEMS) else 'WARN(人来看 probe_report.txt)'
    lines.append(f'本批判:{verdict} —— 人耳下一步:JupyterLab 打开 {OUT_DIR}/ '
                 f'对照 outputs/dialect_baseline/ 基线听:山东味还在吗/还成话吗')
    with open(REPORT, 'a') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines[-2:]), flush=True)


if __name__ == '__main__':
    main()
