# -*- coding: utf-8 -*-
"""bb_04 修复验证 E6:训练集真人女声参考(替代 API 合成 d_shandong_f)跑 bb_04 文本。
正常 → 定罪 API 合成音色 OOD(修复=参考真人化);也坏 → 女声性别本身难(官方 #1133 已知)。
用法: python diag_fix2.py [ckpt]
"""
import json
import sys

import torch
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')
from cosyvoice.cli.cosyvoice import WordVoice  # noqa: E402
from get_timestamp_mmsfa import MMSFA_Aligner  # noqa: E402

sys.path.insert(0, '.')
import gen_probe2 as G  # noqa: E402

DEV_JSONL = 'datasets/wordvoice-5a-zh/dev_cv2k.jsonl'
AUDIO_ROOT = 'datasets/wordvoice-5a-zh/'


def pick_female(n=2):
    """按 f0 中位数降序挑干净的女声参考(4-8s、无填充词)。"""
    cands = []
    with open(DEV_JSONL) as f:
        for line in f:
            d = json.loads(line)
            if not 4.0 <= d['duration'] <= 8.0:
                continue
            if any(w in d['text'] for w in ['呃', '嗯', '额']):
                continue
            med = sorted(d['f0'])[len(d['f0']) // 2]
            cands.append((med, d))
    cands.sort(key=lambda x: -x[0])
    return cands[:n]


if __name__ == '__main__':
    ckpt = sys.argv[1] if len(sys.argv) > 1 else 'train_results/exp/wordvoice_llm/epoch_12_whole.pt'
    G.ALIGNER = MMSFA_Aligner(model_path='checkpoints/mms_fa')

    print(f'== 加载 {ckpt} ==', flush=True)
    model = WordVoice(model_dir=G.MODEL_DIR, llm_path=ckpt,
                      flow_path=G.FM_PATH, hyper_yaml_path=G.YAML_PATH)

    for med, d in pick_female():
        ref = AUDIO_ROOT + d['audio_path']  # 与 gen_probe2 一律传路径(内部自行 load)
        tag = f'E6_{d["utt"]}_f0med{med:.2f}'
        print(f'== {tag} 参考: {d["text"]}(f0中位 {med:.2f}, {d["duration"]}s) ==', flush=True)
        torch.manual_seed(20260910 + 4)
        cond = G.build_conditioning(ref, d['text'], G.ITEMS[2][2])
        for j in model.wordvoice_inference(
                G.ITEMS[2][2], G.C3 + d['text'], ref,
                *cond, stream=False):
            out_speech = j['tts_speech']
        out = f'probe_out/diag_{tag}.wav'
        torchaudio.save(out, out_speech, model.sample_rate)
        ok, dur, rms, peak = G.alive_check(out_speech, model.sample_rate)
        print(f'  [{tag}] {"ALIVE" if ok else "WARN"} dur={dur:.1f}s rms={rms:.4f} peak={peak:.3f} -> {out}', flush=True)
    print('DONE')
