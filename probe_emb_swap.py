# -*- coding: utf-8 -*-
"""判别实验4(E):embedding 交换——口音住址裁决(2026-09-13)。

speech_token/feat 从星爷段提(韵律流), spk embedding 从方言参考提(音色口音?)。
3 行 monkey-patch,不改库源码。

裁决线(跑前立定):
  slope>=0.9 且人耳方言味浓 -> 口音主要住 embedding,解耦成立,SaaS 双通道管线
  slope>=0.9 但方言味仍弱   -> 口音住 speech_token,接口内终局失败,转 A(真人快板参考)/B(二期)
  slope<0.9                 -> embedding 反而影响韵律(意外),记录
"""
import json
import sys

import torch
import torchaudio

sys.path.append('.')
from probe_ref_star import ref_cond_from, slope_of  # noqa: E402
from stage3_star_dialect import (  # noqa: E402
    C3, OUT_DIR, REF_KEY, SEED_BASE, build_line_condition, load_aligner,
    load_model)

TGT_LI = 5


def main():
    cond = json.load(open(f'{OUT_DIR}/star_cond.json', encoding='utf-8'))
    reg = json.load(open('dialect_ref/registry.json'))
    aligner = load_aligner()

    star_seg = f'{OUT_DIR}/star_ref_seg.wav'  # 行1-4段(判别实验2同款,韵律已证 slope=1.00)
    star_txt = ''.join(open('/Users/weilei/DialVox Studio/星爷_副本2/星爷.txt', encoding='utf-8').read().split('\n')[1:5]).strip()
    dial_wav = reg[REF_KEY]['wav']

    print(f'星爷段(speech_token/feat 来源)={star_seg}')
    print(f'方言段(spk embedding 来源)={dial_wav}')

    model = load_model()
    # monkey-patch: spk embedding 永远从方言参考提
    orig_spk = model.frontend._extract_spk_embedding
    model.frontend._extract_spk_embedding = lambda wav: orig_spk(dial_wav)

    ref_cond = ref_cond_from(aligner, star_seg, star_txt)
    cond7 = build_line_condition(cond, ref_cond, *cond['lines'][TGT_LI])
    torch.manual_seed(SEED_BASE + TGT_LI)
    for j in model.wordvoice_inference(
            ''.join(cond['words'][cond['lines'][TGT_LI][0]:cond['lines'][TGT_LI][1]]),
            C3 + star_txt, star_seg, *cond7, stream=False):
        speech = j['tts_speech']
    exp = f'{OUT_DIR}/probe_embswap_line{TGT_LI:02d}.wav'
    torchaudio.save(exp, speech, model.sample_rate)
    print(f'生成 {speech.shape[1]/model.sample_rate:.1f}s -> {exp}')

    print('[emb_swap] 斜率:')
    s = slope_of(aligner, exp, cond, TGT_LI)
    if s >= 0.9:
        print(f'slope={s:.2f} 韵律保持 -> 等人耳判方言味(口音住址最终裁决)')
    else:
        print(f'slope={s:.2f} 韵律也丢(embedding 参与韵律?)记录,转 A/B 路')
    print(f'人耳: afplay "{exp}"')


if __name__ == '__main__':
    main()
