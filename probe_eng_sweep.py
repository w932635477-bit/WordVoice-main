# -*- coding: utf-8 -*-
"""叉③ 档位扫描:eng token 1..20 逐档测标记字能量分离,找官方成品最大分离档。
背景:gate1 的 ENG_HI=20 是 ep12 校准档,官方成品档位未校准(门④ 组合档 eng17 有强响应迹象)。
用法: python probe_eng_sweep.py [ckpt]
"""
import math
import statistics
import sys

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')
import gen_probe2 as G  # noqa: E402
from get_timestamp_mmsfa import MMSFA_Aligner  # noqa: E402
import local_gate1 as G1  # noqa: E402
from cosyvoice.cli.cosyvoice import WordVoice  # noqa: E402

if __name__ == '__main__':
    ckpt = sys.argv[1] if len(sys.argv) > 1 else 'checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt'
    G.ALIGNER = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    model = WordVoice(model_dir=G.MODEL_DIR, llm_path=ckpt,
                      flow_path=G.FM_PATH, hyper_yaml_path=G.YAML_PATH)
    bb_id, key, text = G.ITEMS[0]  # bb_01,与 gate1 同句同 seed
    tts_words = G.normalize_text(text).split()
    idx = {w: i for i, w in enumerate(tts_words)}
    eng_marks = (idx['大'], idx['葱'])

    print(f'{"token":>5} {"标记rms":>8} {"非标记rms":>9} {"dB":>6}')
    best = (None, -99.0)
    for t in range(1, 21):
        G1.ENG_HI = t  # gen 在调用时读模块全局,monkeypatch 生效
        marked, _ = G1.gen(text, key, model, mark_eng=eng_marks)
        rows = G1.per_word(marked, model.sample_rate, tts_words, G.ALIGNER)
        norm = [rows[i][1] for i in range(len(tts_words)) if i not in eng_marks]
        mark = [rows[i][1] for i in eng_marks]
        ratio = statistics.mean(mark) / (statistics.mean(norm) + 1e-9)
        db = 20 * math.log10(ratio + 1e-9)
        print(f'{t:>5} {statistics.mean(mark):>8.4f} {statistics.mean(norm):>9.4f} {db:>+6.1f}', flush=True)
        if db > best[1]:
            best = (t, db)
    print(f'\n最大分离档: eng={best[0]}({best[1]:+.1f}dB)——>=3dB 即门① 在该档 PASS,把 gate1 的 ENG_HI 改到该档重跑')
