# -*- coding: utf-8 -*-
"""门③(本地版):底座零伤——同条件裸生成,官方 WordVoice-base vs 训后 ep12,
普通话 8 句字级 WER 对比(口径对齐 CV3-Eval/utils/run_wer.py:paraformer 转写,
去标点+繁转简(zhconv 缺则跳)+字级 join+jiwer)。
判据:训后 WER 不显著高于底座(绝对差 <5 个百分点)。
用法: python local_gate3.py
"""
import string
import sys
import time

import torch
import torchaudio
from jiwer import process_words
from zhon.hanzi import punctuation as zh_punc

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')
import gen_probe2 as G  # noqa: E402
from get_timestamp_mmsfa import MMSFA_Aligner  # noqa: E402
from cosyvoice.cli.cosyvoice import WordVoice  # noqa: E402

OFFICIAL = 'checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt'
CKPT = sys.argv[1] if len(sys.argv) > 1 else OFFICIAL
TAG = CKPT.split('/')[-1].replace('_whole.pt', '')  # step2 多 ckpt 并跑时防同名覆盖
TEXTS = [  # 数字用阿拉伯形式=whisper 转写口径(TTS 前端会正常读「8点」),避免字数假错
    '今天天气不错,我们去公园散步吧。',
    '明天早上8点,我们在地铁站集合。',
    '这道菜的做法很简单,先把鸡蛋打散,再加入牛奶。',
    '他今天买了一斤苹果和两斤橘子,一共花了15块钱。',
    '请把窗户打开,房间里有点闷。',
    '我最喜欢的季节是秋天,不冷也不热。',
    '会议改到下周三下午3点了,请大家互相转告。',
    '这台机器操作方便,老人小孩都能很快学会。',
]
PUNC = zh_punc + string.punctuation


def gen_bare(text, model, seed):
    """裸生成:全 mask 条件(build_conditioning 默认),零人工标记。"""
    torch.manual_seed(seed)
    cond = G.build_conditioning(G.REG['zh_cn']['wav'], G.REG['zh_cn']['transcript'], text)
    for j in model.wordvoice_inference(
            text, G.C3 + G.REG['zh_cn']['transcript'], G.REG['zh_cn']['wav'],
            *cond, stream=False):
        speech = j['tts_speech']
    return speech


def wer_of(hypo, truth):
    """CV3-Eval 口径:去标点,字级 join,jiwer。"""
    for x in PUNC:
        if x != "'":
            hypo = hypo.replace(x, '')
            truth = truth.replace(x, '')
    try:
        import zhconv
        hypo = zhconv.convert(hypo, 'zh-cn')
    except ImportError:
        pass
    truth = ' '.join(truth)
    hypo = ' '.join(hypo)
    return process_words(truth, hypo).wer * 100  # jiwer 4.x:compute_measures 已移除


if __name__ == '__main__':
    G.ALIGNER = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    import whisper
    asr = whisper.load_model('small')  # funasr 1.4.15 本 venv 残缺,换 whisper(缓存齐,A/B 同口径)

    summary = {}
    for tag, llm in [('official', OFFICIAL), (TAG, CKPT)]:
        model = WordVoice(model_dir=G.MODEL_DIR, llm_path=llm,
                          flow_path=G.FM_PATH, hyper_yaml_path=G.YAML_PATH)
        wers, rows = [], []
        for i, text in enumerate(TEXTS):
            t0 = time.time()
            speech = gen_bare(text, model, G.BASE_SEED + 100 + i)
            wav = f'probe_out/gate3_{tag}_{i:02d}.wav'
            torchaudio.save(wav, speech, model.sample_rate)
            hypo = asr.transcribe(wav, language='zh')['text'].strip()
            w = wer_of(hypo, text)
            wers.append(w)
            ok, dur_s, rms, peak = G.alive_check(speech, model.sample_rate)
            rows.append(f'  [{tag} {i:02d}] wer={w:5.1f}% dur={dur_s:.1f}s rms={rms:.4f} '
                        f'({time.time()-t0:.0f}s) hypo="{hypo}"')
            print(rows[-1], flush=True)
        mean = sum(wers) / len(wers)
        summary[tag] = (mean, wers)
        print(f'== {tag} 均WER {mean:.1f}% ==', flush=True)
        del model

    diff = summary[TAG][0] - summary['official'][0]
    print(f'\n门③: official {summary["official"][0]:.1f}% vs {TAG} {summary[TAG][0]:.1f}% '
          f'(差 {diff:+.1f}pp)——{"PASS 零伤" if diff < 5 else "FAIL 退化"}')
