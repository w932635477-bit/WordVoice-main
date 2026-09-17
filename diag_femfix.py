# -*- coding: utf-8 -*-
"""女声参考修复验证(investigate 第三轮):用户人耳已判 ep2 bb_04 坏/官方成品好(同机同 seed)。
矩阵:2 ckpt(官方成品/试点 ep2)× N 参考(bb_04 文本,seed=20260914 与今日三臂一致)。
判读:E6/dvxfem 参考下 ep2 恢复健康(时长 4-5s 级+人耳)→ 参考侧修复成立,换参考即根治;
换任何参考 ep2 都坏 → ckpt 侧损伤,升全量设计需重审。
用法: .venv/bin/python diag_femfix.py   # dvxfem 参考存在则自动加测
"""
import os
import sys
import time

import torch
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')
import gen_probe2 as G  # noqa: E402
from get_timestamp_mmsfa import MMSFA_Aligner  # noqa: E402
from cosyvoice.cli.cosyvoice import WordVoice  # noqa: E402

BB4 = '你看这天儿,眼瞅着要下雨,赶紧把衣裳收家去。'
SEED = 20260914  # = BASE_SEED + 4,与今日三臂同签
OUT = 'probe_out'

REFS = [
    ('poison_dshf', G.REG['d_shandong_f']['wav'], G.REG['d_shandong_f']['transcript']),
    ('E6_realfem', 'datasets/wordvoice-5a-zh/dev/emilia_zh_0005246487.mp3',
     '更多精彩,打开优酷,每周三抢先看七集。'),
]
# dvxfem 新参考(合成后过健康门才计入)
if os.path.exists('dialect_ref/d_shandong_f2.wav'):
    REFS.append(('dvxfem_f2', 'dialect_ref/d_shandong_f2.wav',
                 '夜来俺上街赶了一趟集,买了一兜子苹果,还捎了俩周村烧饼。'
                 '今儿个天儿不错,俺把被子拿出来晒了晒,晌午头再包顿饺子吃。'))

CKPTS = [
    ('official', 'checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt'),
    ('pilot_ep2', 'step2_pilot/train_results/exp/wordvoice_llm/epoch_2_whole.pt'),
]

if __name__ == '__main__':
    G.ALIGNER = MMSFA_Aligner(model_path='checkpoints/mms_fa')  # 注入坑:import 不触发 global 赋值
    for ck_tag, ckpt in CKPTS:
        print(f'---- load {ck_tag} ----', flush=True)
        t0 = time.time()
        model = WordVoice(model_dir=G.MODEL_DIR, llm_path=ckpt, flow_path=G.FM_PATH,
                          hyper_yaml_path=G.YAML_PATH)
        print(f'就绪 {time.time()-t0:.0f}s', flush=True)
        for r_tag, wav, tr in REFS:
            try:
                torch.manual_seed(SEED)
                t1 = time.time()
                cond = G.build_conditioning(wav, tr, BB4)
                for j in model.wordvoice_inference(BB4, G.C3 + tr, wav, *cond, stream=False):
                    speech = j['tts_speech']
                out = f'{OUT}/femfix_{ck_tag}_{r_tag}_bb04.wav'
                torchaudio.save(out, speech, model.sample_rate)
                ok, dur, rms, peak = G.alive_check(speech, model.sample_rate)
                print(f'{ck_tag:10s} {r_tag:12s} dur={dur:5.1f}s rms={rms:.4f} '
                      f'peak={peak:.3f} ({time.time()-t1:.0f}s) -> {out}', flush=True)
            except Exception as e:
                print(f'{ck_tag:10s} {r_tag:12s} FAIL {type(e).__name__}: {e}', flush=True)
        del model
