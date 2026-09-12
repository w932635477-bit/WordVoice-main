# -*- coding: utf-8 -*-
"""门④(本地版):山东话指令+五维标记组合 6 条。
机制按 0.4 实证结论注入:eng 单字强响应 / dur 全局节奏 / f0 弱响应(微调)。
判据:人耳——山东味不掉+标记效果可听出;机器——标记字 rms/时长给出实测值。
用法: python local_gate4.py [ckpt]
"""
import sys

import torch
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')
import gen_probe2 as G  # noqa: E402
from get_timestamp_mmsfa import MMSFA_Aligner  # noqa: E402
from cosyvoice.cli.cosyvoice import WordVoice  # noqa: E402

# (bb_id, tag, 字标记{字:eng/f0}, dur_global) —— 全部 d_shandong_m 男声参考(女声参考已定案分布外)
CASES = [
    (1, 'eng重音19_顶', {'顶': {'eng': 19}}, None),
    (1, 'eng19叠f0_顶', {'顶': {'eng': 19, 'f0': 18}}, None),
    (3, 'eng轻读_呗', {'呗': {'eng': 1}}, None),
    (9, 'f0高_郎', {'郎': {'f0': 18}}, None),
    (3, 'dur全局拖长10帧', {}, 10),
    (9, '组合_郎eng17+f0高18+dur15', {'郎': {'eng': 17, 'f0': 18}}, 15),
]


def gen(bb_id, word_marks, dur_global, model):
    """word_marks: {字: {'eng'/'f0': token}};dur_global: 全 target 段统一 dur 帧。"""
    key, text = 'd_shandong_m', {b: t for b, k, t in G.ITEMS}[bb_id]
    torch.manual_seed(G.BASE_SEED + bb_id)
    word_list, start_list, dur_list, bnd_list, tone_list, eng_list, f0_list = \
        G.build_conditioning(G.REG[key]['wav'], G.REG[key]['transcript'], text)
    n_prompt = len(start_list)
    tgt = word_list[n_prompt:]
    for i, w in enumerate(tgt):  # 同字多处全注入(此清单各标记字唯一,防御性写法)
        if w in word_marks:
            if 'eng' in word_marks[w]:
                eng_list[n_prompt + i] = word_marks[w]['eng']
            if 'f0' in word_marks[w]:
                f0_list[n_prompt + i] = word_marks[w]['f0']
    if dur_global:
        dur_list = dur_list[:n_prompt] + [dur_global] * len(tgt)
    for j in model.wordvoice_inference(
            text, G.C3 + G.REG[key]['transcript'], G.REG[key]['wav'],
            word_list, start_list, dur_list, bnd_list, tone_list, eng_list, f0_list, stream=False):
        speech = j['tts_speech']
    return speech, tgt


if __name__ == '__main__':
    ckpt = sys.argv[1] if len(sys.argv) > 1 else 'checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt'
    ck = ckpt.split('/')[-1].replace('_whole.pt', '')  # step2 多 ckpt 并跑时防同名覆盖(gate3 同款);
    # 注意不能用 tag 命名——CASES 循环变量 tag 会遮蔽它(out 行取到的是 case 标签)
    G.ALIGNER = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    model = WordVoice(model_dir=G.MODEL_DIR, llm_path=ckpt,
                      flow_path=G.FM_PATH, hyper_yaml_path=G.YAML_PATH)

    for bb_id, tag, marks, dur_g in CASES:
        speech, tgt = gen(bb_id, marks, dur_g, model)
        out = f'probe_out/gate4_{ck}_bb{bb_id:02d}_{tag}.wav'
        torchaudio.save(out, speech, model.sample_rate)
        ok, dur_s, rms, peak = G.alive_check(speech, model.sample_rate)
        line = f'[{tag}] bb_{bb_id:02d} dur={dur_s:.1f}s rms={rms:.4f} peak={peak:.3f} -> {out}'
        if marks:  # 标记字实测
            tmp = f'probe_out/_tmp_gate4.wav'
            torchaudio.save(tmp, speech, model.sample_rate)
            align = G.ALIGNER.optimize(tmp, G.ALIGNER.infer(tmp, ' '.join(tgt), 'zh'))
            for a in align:
                if a['word'] in marks:
                    seg = speech[0, int(a['start'] * model.sample_rate):int(a['end'] * model.sample_rate)]
                    line += f' | {a["word"]}={a["end"]-a["start"]:.2f}s rms={float(seg.pow(2).mean().sqrt()):.4f}'
        print(line, flush=True)
    print('DONE——人耳判:山东味保持 + 标记效果(重音/轻读/拖长/组合)可听出')
