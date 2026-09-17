# -*- coding: utf-8 -*-
"""参考健康门(runbook §6.11 修法② 落地):新方言参考入 registry 前过门。
判据(9-11 定案,9-12 校准修订):官方成品跑 known-good 文本——**时长比<2×(锚=同文本健康男声参考)为唯一机器 FAIL 项**;
peak≥0.99 降级 WARN——官方成品健康输出常触 0.990(bb_14 人耳 A 固有/gate4 eng19 设计性响亮/健康锚换 seed 即 1.03),
非 ep12 时代的毒 signature,交人耳听削波。机器过门后人耳终审。
官方锚(9-12 论文对照定案):§2.1 训练=LEMAS 真人 4.7k h、§4.1 评测参考=测试句前 30% 真人音频、demo 参考即真人 5.65s——
官方证据链全真人,合成参考属官方未测路径(官方文档零条款),入册前必须过本门。
用法: .venv/bin/python ref_healthgate.py <新参考.wav> '<逐字转写(方言字照写)>'
流程:本脚本 PASS → afplay probe_out/healthgate_test.wav 人耳 → 用户确认 → 更新 registry.json 对应条目 → 重跑 local_gate2.py --female
"""
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')
import gen_probe2 as G  # noqa: E402
from get_timestamp_mmsfa import MMSFA_Aligner  # noqa: E402
from cosyvoice.cli.cosyvoice import WordVoice  # noqa: E402

KNOWN_GOOD = '竹板这么一打呀,别的咱不夸,夸一夸山东大葱顶呱呱。'  # bb_01,官方成品已验句
ANCHOR_KEY = 'd_shandong_m'  # 健康参考锚(dvxmale 系)
SEED = 20260912
MAX_RATIO = 2.0   # §6.11 判据:时长比上限
MAX_PEAK = 0.99   # §6.11 判据:峰值上限


def gen(text, ref, model):
    """ref: registry key(str)或 (wav, transcript) 元组——新参考未入 registry,走元组。"""
    wav, tr = (G.REG[ref]['wav'], G.REG[ref]['transcript']) if isinstance(ref, str) else ref
    torch.manual_seed(SEED)
    cond = G.build_conditioning(wav, tr, text)
    for j in model.wordvoice_inference(text, G.C3 + tr, wav, *cond, stream=False):
        speech = j['tts_speech']
    return speech


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('用法: python ref_healthgate.py <新参考.wav> <逐字转写>')
    new_wav, new_tr = sys.argv[1], sys.argv[2]

    d, sr = sf.read(new_wav)
    dur = len(d) / sr
    rms = float(np.sqrt((d ** 2).mean()))
    peak = float(abs(d).max()) if d.ndim == 1 else float(np.abs(d).max())
    warn = '' if 4 <= dur <= 12 else '(警告:官方建议 5-10s,#816)'
    print(f'新参考: {new_wav} sr={sr} dur={dur:.2f}s rms={rms:.4f} peak={peak:.3f} {warn}', flush=True)

    G.ALIGNER = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    model = WordVoice(model_dir=G.MODEL_DIR,
                      llm_path='checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt',
                      flow_path=G.FM_PATH, hyper_yaml_path=G.YAML_PATH)

    anchor = gen(KNOWN_GOOD, ANCHOR_KEY, model)
    torchaudio.save('probe_out/healthgate_anchor.wav', anchor, model.sample_rate)
    test = gen(KNOWN_GOOD, (new_wav, new_tr), model)
    torchaudio.save('probe_out/healthgate_test.wav', test, model.sample_rate)

    a_ok, a_dur, _, _ = G.alive_check(anchor, model.sample_rate)
    t_ok, t_dur, _, t_peak = G.alive_check(test, model.sample_rate)
    ratio = t_dur / a_dur
    verdict = 'PASS' if (ratio < MAX_RATIO and t_ok) else 'FAIL'
    peak_warn = ' | WARN peak 贴线(官方成品常见,人耳重点听削波)' if t_peak >= MAX_PEAK else ''
    print(f'锚(健康男声) {a_dur:.1f}s vs 新参考 {t_dur:.1f}s = {ratio:.1f}× | peak={t_peak:.3f} alive={t_ok}{peak_warn}',
          flush=True)
    print(f'健康门: {verdict}(机器判据=时长比<{MAX_RATIO} 且 alive;peak 仅 WARN)', flush=True)
    if verdict == 'PASS':
        print('下一步: afplay probe_out/healthgate_test.wav 人耳判(山东味/女声/音质)→'
              '过了更新 registry.json 对应条目(wav/transcript/note 去 api 段),重跑 local_gate2.py <ckpt> --female')
