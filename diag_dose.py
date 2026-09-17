# -*- coding: utf-8 -*-
"""剂量扫描:试点 ep0/ep1/ep2 × dvxfem 浓山东女声参考(9-12 版 d_shandong_f)。
已知:官方=对,ep2=错(用户人耳)。补 ep0/ep1 判趋势——
ep0 即崩=语料配比系统性损伤;ep0 好递进坏=剂量趋势,升全量必须改语料配比。
顺带 d_shandong_f2(自然语速淡山东)各档对照。机器指标仅供趋势,人耳终审。
"""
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
SEED = 20260914
F2 = ('dialect_ref/d_shandong_f2.wav',
      '夜来俺上街赶了一趟集,买了一兜子苹果,还捎了俩周村烧饼。'
      '今儿个天儿不错,俺把被子拿出来晒了晒,晌午头再包顿饺子吃。')
REFS = [('dshf_912', G.REG['d_shandong_f']['wav'], G.REG['d_shandong_f']['transcript']),
        ('f2_natural', *F2)]
CKPTS = [(f'pilot_ep{i}',
          f'step2_pilot/train_results/exp/wordvoice_llm/epoch_{i}_whole.pt') for i in (0, 1)]

if __name__ == '__main__':
    G.ALIGNER = MMSFA_Aligner(model_path='checkpoints/mms_fa')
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
                out = f'probe_out/dose_{ck_tag}_{r_tag}_bb04.wav'
                torchaudio.save(out, speech, model.sample_rate)
                ok, dur, rms, peak = G.alive_check(speech, model.sample_rate)
                print(f'{ck_tag:10s} {r_tag:12s} dur={dur:5.1f}s rms={rms:.4f} '
                      f'peak={peak:.3f} ({time.time()-t1:.0f}s) -> {out}', flush=True)
            except Exception as e:
                print(f'{ck_tag:10s} {r_tag:12s} FAIL {type(e).__name__}: {e}', flush=True)
        del model
