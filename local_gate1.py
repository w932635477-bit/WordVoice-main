# -*- coding: utf-8 -*-
"""0.4 机制探针 + 门①(本地版):五维标记注入 vs bare,逐字实测分离。
标记设计:bb_01 句「大葱」两字 eng=ENG_HI(高能量),「顶」字 dur=10 帧(400ms 拖长)。
判据:门① 标记字 vs 非标记字能量差 ≥3dB(rms 比 ≥1.41×);0.4 标记字时长实测分离(明差)。
用法: python local_gate1.py [ckpt]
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

ENG_HI = 19   # 官方成品最大分离档(9-12 probe_eng_sweep:1..19 单调走强,17/18/19=+9.1/+7.6/+10.0dB,20 断崖-4.3=分布外;旧值 20 是 ep12 校准档)
DUR_LONG = 10  # 帧 = 400ms


def gen(text, key, model, mark_eng=(), mark_dur=()):
    """mark_eng/mark_dur: tts 字列表里的下标元组。返回生成音频与 tts 词列表。"""
    torch.manual_seed(20260910 + 4)
    word_list, start_list, dur_list, bnd_list, tone_list, eng_list, f0_list = \
        G.build_conditioning(G.REG[key]['wav'], G.REG[key]['transcript'], text)
    n_prompt = len(start_list)
    for i in mark_eng:
        eng_list[n_prompt + i] = ENG_HI
    for i in mark_dur:
        dur_list[n_prompt + i] = DUR_LONG
    for j in model.wordvoice_inference(
            text, G.C3 + G.REG[key]['transcript'], G.REG[key]['wav'],
            word_list, start_list, dur_list, bnd_list, tone_list, eng_list, f0_list, stream=False):
        speech = j['tts_speech']
    return speech, word_list[n_prompt:]


def per_word(speech, sr, tts_words, aligner, tmp='probe_out/_tmp_gate1.wav'):
    """生成音频对齐回文本,返回每字 (dur_s, rms)。MMSFA 只吃路径不吃 tensor。"""
    torchaudio.save(tmp, speech, sr)
    align = aligner.infer(tmp, ' '.join(tts_words), 'zh')
    align = aligner.optimize(tmp, align)
    out = []
    for a in align:
        seg = speech[0, int(a['start'] * sr):int(a['end'] * sr)]  # (1,N) 需先取 channel 0
        out.append((a['end'] - a['start'], float(seg.pow(2).mean().sqrt()) if len(seg) else 0.0))
    return out


if __name__ == '__main__':
    ckpt = sys.argv[1] if len(sys.argv) > 1 else 'checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt'
    G.ALIGNER = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    aligner = G.ALIGNER
    model = WordVoice(model_dir=G.MODEL_DIR, llm_path=ckpt,
                      flow_path=G.FM_PATH, hyper_yaml_path=G.YAML_PATH)

    bb_id, key, text = G.ITEMS[0]  # bb_01 数来宝句
    tts_words = G.normalize_text(text).split()
    idx = {w: i for i, w in enumerate(tts_words)}
    # 「大葱」=高能量标记,「顶」=拖长标记(此句各唯一,直接定位)
    eng_marks = (idx['大'], idx['葱'])
    dur_marks = (idx['顶'],)

    print(f'== bare(bb_{bb_id:02d}) ==', flush=True)
    bare, _ = gen(text, key, model)
    torchaudio.save('probe_out/gate1_bare.wav', bare, model.sample_rate)
    print(f'== marked(大葱eng={ENG_HI}, 顶dur=10) ==', flush=True)
    marked, _ = gen(text, key, model, mark_eng=eng_marks, mark_dur=dur_marks)
    torchaudio.save('probe_out/gate1_marked.wav', marked, model.sample_rate)

    print('== 对齐回测 ==', flush=True)
    rows_bare = per_word(bare, model.sample_rate, tts_words, aligner)
    rows_mark = per_word(marked, model.sample_rate, tts_words, aligner)
    print(f'{"字":>4} {"bare时长":>8} {"mark时长":>8} {"bare_rms":>9} {"mark_rms":>9} {"能量dB":>7}')
    for i, w in enumerate(tts_words):
        db = 20 * (torch.log10(torch.tensor(rows_mark[i][1] + 1e-9)) - torch.log10(torch.tensor(rows_bare[i][1] + 1e-9)))
        tag = ' ←eng' if i in eng_marks else (' ←dur' if i in dur_marks else '')
        print(f'{w:>4} {rows_bare[i][0]:>7.2f}s {rows_mark[i][0]:>7.2f}s {rows_bare[i][1]:>9.4f} {rows_mark[i][1]:>9.4f} {float(db):>+6.1f}{tag}')

    import statistics
    norm = [rows_mark[i][1] for i in range(len(tts_words)) if i not in eng_marks]
    mark = [rows_mark[i][1] for i in eng_marks]
    ratio = statistics.mean(mark) / (statistics.mean(norm) + 1e-9)
    db_gain = 20 * __import__('math').log10(ratio + 1e-9)
    print(f'\n门①: 标记字(大葱)均rms {statistics.mean(mark):.4f} vs 非标记 {statistics.mean(norm):.4f} '
          f'= 比值 {ratio:.2f}x({db_gain:+.1f}dB)——{"PASS ≥3dB" if db_gain >= 3 else "FAIL <3dB"}')
    d_bare, d_mark = rows_bare[idx["顶"]][0], rows_mark[idx["顶"]][0]
    print(f'0.4: 顶字时长 bare {d_bare:.2f}s → marked {d_mark:.2f}s(注入 0.40s)——{"分离成立" if abs(d_mark - d_bare) > 0.1 else "无分离"}')
