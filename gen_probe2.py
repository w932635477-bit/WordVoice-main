# -*- coding: utf-8 -*-
"""训后能力探针 v2(字级条件路径):修复 v1 静音根因后的正确探测方式。

v1 教训(9-11):inference_zero_shot 是原生 CV3 LLM 的路径;微调后的 WordVoice
带 31 个字级头(duration/boundary/tone/energy predictor + embedding),训练时
49h 全喂真实字级条件,零样本路径的条件输入对它是分布外 → LLM 立即 EOS 静音。
分水岭实验证实:纯底座走零样本路径正常出声,rms 0.087。

v2 = 官方 wordvoice_infer.py 的推理芯(对齐器提字级条件 + wordvoice_inference)
    + gen_probe.py 的探针壳(同 4 句/同种子/活体检查/报告)。
用法: python gen_probe2.py [ckpt路径]   # 缺省=最新 epoch_*_whole.pt
前置: checkpoints/mms_fa(对齐器)、checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt
"""
import glob
import json
import os
import re
import sys
import time

import torch
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')
from cosyvoice.cli.cosyvoice import WordVoice  # noqa: E402
from get_timestamp_mmsfa import MMSFA_Aligner  # noqa: E402
from get_dsp import extract_words_dsp  # noqa: E402
from zh_punc import chinese_text_normalization  # noqa: E402

MODEL_DIR = 'checkpoints/Fun-CosyVoice3-0.5B'
FM_PATH = 'checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt'
YAML_PATH = 'config/wordvoice.yaml'
C3 = 'You are a helpful assistant.<|endofprompt|>'
BASE_SEED = 20260910  # 与 v1/基线一致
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

boundary_class = ['b0', 'b1', 'b2', 'b3', 'b4']
tone_class = ['flat', 'rise', 'rrise', 'fall', 'ffall', 'peak', 'valley']


def normalize_text(text):
    """官方 wordvoice_infer.py 的中文预处理:规范化 + 标点转空格 + 字级切分。"""
    text, _ = chinese_text_normalization(text)
    text = re.sub(r"[^\w\s]|_", ' ', text)
    text = re.sub(r'([一-鿿])', r' \1 ', text)
    return re.sub(r'\s+', ' ', text).strip()


def build_conditioning(prompt_speech, prompt_text, tts_text):
    """官方 eval() 第 2-3 段:对齐器提 prompt 字级特征,target 段填 mask。"""
    prompt_words = normalize_text(prompt_text)
    tts_words = normalize_text(tts_text)

    align = ALIGNER.infer(prompt_speech, prompt_words, 'zh')
    align = ALIGNER.optimize(prompt_speech, align)

    word_list = [x['word'] for x in align]
    start_list = [x['start'] for x in align]
    end_list = [x['end'] for x in align]
    f0_list, eng_list, tone_list, bnd_list = extract_words_dsp(prompt_speech, align)

    start_token_list = []
    dur_list = []
    for i in range(len(word_list)):
        s = int(start_list[i] * 25 + 0.6)
        e = max(s + 1, int(end_list[i] * 25 + 0.6))
        start_token_list.append(s)
        dur_list.append(e - s)

    word_list = word_list + tts_words.split()
    target_len = len(word_list)
    bnd_list = [boundary_class.index(i) if i in boundary_class else len(boundary_class)
                for i in bnd_list]
    tone_list = [tone_class.index(i) if i in tone_class else len(tone_class)
                 for i in tone_list]
    # target 段 mask:dur=35(默认上限) eng/f0=1.1 bnd=5 tone=7 → 模型自适应预测
    dur_list = dur_list + [35] * (target_len - len(dur_list))
    eng_list = eng_list + [1.1] * (target_len - len(eng_list))
    f0_list = f0_list + [1.1] * (target_len - len(f0_list))
    bnd_list = bnd_list + [len(boundary_class)] * (target_len - len(bnd_list))
    tone_list = tone_list + [len(tone_class)] * (target_len - len(tone_list))
    # 官方量化:eng [0,1]→20 档;f0 [-1,1]→20 档
    eng_list = [max(min(int((x - 0.001) * 20), 20), 0) for x in eng_list]
    f0_list = [max(min(int((x + 0.999) * 10), 20), 0) for x in f0_list]
    return word_list, start_token_list, dur_list, bnd_list, tone_list, eng_list, f0_list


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
        print('未找到 epoch ckpt')
        sys.exit(1)
    tag = os.path.basename(ckpt).replace('.pt', '') + '_v2'
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f'加载对齐器 mms_fa...', flush=True)
    t0 = time.time()
    global ALIGNER
    ALIGNER = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    print(f'加载 {ckpt}(flow={FM_PATH})...', flush=True)
    model = WordVoice(model_dir=MODEL_DIR, llm_path=ckpt, flow_path=FM_PATH,
                      hyper_yaml_path=YAML_PATH)
    print(f'模型就绪 {time.time()-t0:.0f}s', flush=True)

    lines = [f'==== {time.strftime("%H:%M:%S")} {tag}(字级条件路径) ====']
    n_ok = 0
    for bb_id, key, text in ITEMS:
        out = f'{OUT_DIR}/{tag}_bb_{bb_id:02d}.wav'
        try:
            torch.manual_seed(BASE_SEED + bb_id)
            t1 = time.time()
            cond = build_conditioning(REG[key]['wav'], REG[key]['transcript'], text)
            for j in model.wordvoice_inference(
                    text, C3 + REG[key]['transcript'], REG[key]['wav'],
                    *cond, stream=False):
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
    lines.append(f'本批判:{verdict} —— 人耳:对照 outputs/dialect_baseline/ 基线听')
    with open(REPORT, 'a') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines[-2:]), flush=True)


if __name__ == '__main__':
    main()
