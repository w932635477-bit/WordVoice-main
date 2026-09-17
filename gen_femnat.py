# -*- coding: utf-8 -*-
"""女声语料修正件(9-12 剂量定案 → 升全量修正①):50 条自然语速浓山东话女声(dvxfem)。
定位:slb 女声臂现 100 条全快板节奏,模型只学会「dvxfem+浓山东+快板」;
本批补「dvxfem+浓山东+自然语速」入训练分布,修 bb_04 类浓女声参考被微调打崩的问题。
指令=自然聊天(非快板),与 d_shandong_f(9-12 版)同口径「口音要浓」。
输出: ../WordVoice-5A-Pipeline/shulaibao_fem_nat/{audio_files/fn_XX.wav, json_files/shulaibao_fem_nat.jsonl}
用法: .venv/bin/python gen_femnat.py   # 幂等,已存在即 skip
"""
import json
import os
import sys
import wave

from dotenv import load_dotenv
import dashscope
from dashscope.audio.tts_v2 import SpeechSynthesizer, AudioFormat

sys.path.insert(0, '.')
from gen_seeds_api import fix_wav_header  # noqa: E402  # check_wav 是参考音频口径(4-12s),语料短句不适用

load_dotenv()
dashscope.api_key = os.environ['DASHSCOPE_API_KEY']

MODEL = 'cosyvoice-v3-flash'
VOICE = 'cosyvoice-v3-flash-dvxfem-76c2777b383e44f88edbf1fc6b4588e5'
INSTRUCTION = '请用地道的山东话表达，口音要浓，就像平时拉呱聊天一样自然，不要快板节奏。'
OUT_ROOT = '../WordVoice-5A-Pipeline/shulaibao_fem_nat'

# 50 条自然语速日常句:场景多样(做饭/赶集/天气/农活/唠家常),长短句混合,山东味词汇照写
CORPUS = [
    '夜来个天气真好，俺把家里的被子都拿出来晒了晒。',
    '今儿晌午俺烙煎饼，再弄盘大葱蘸酱，咱就凑合一顿。',
    '恁这孩子，咋才来啊，俺等了恁半天了。',
    '这苹果是烟台的，脆甜脆甜的，恁尝一个杠好。',
    '俺后晌得上趟集，恁晚上想吃啥，俺给恁捎回来。',
    '天凉了，恁赶紧把那件厚袄穿上，别冻着。',
    '俺家老头子就好这一口葱蘸酱，说煎饼卷着吃杠赛来。',
    '恁吃了么？没吃来俺家，面条子都下好了。',
    '今年的棒子长得杠好，一个个棒槌子老大老大的。',
    '这两天降温，恁多穿点衣裳，别硬撑着。',
    '东头老张家儿媳妇生了个大胖小子，七斤多重呢。',
    '麦子收完了得赶紧种棒子，一天都耽误不得。',
    '济南那趵突泉，水咕嘟咕嘟往上冒，看着就得劲。',
    '恁得空来俺家拉呱拉呱，俺一个人在家怪闷得慌。',
    '这盆咸汤是俺自己炖的，比外头卖的好喝多了。',
    '烟台苹果莱阳梨，还有潍坊萝卜，俺山东啥水果都有。',
    '孩子这回考试考得杠好，在班里往前进了好几个名次。',
    '一场秋雨一场寒，眼瞅着就要入冬了。',
    '俺说恁啊，成天闷在家里，不如出去遛达遛达。',
    '这褂子是俺赶集买的，几十块钱，质量杠瓷实。',
    '恁上班早点家来，饭俺给恁温在锅里。',
    '俺家菜园子的黄瓜豆角都下来了，想吃就去摘。',
    '这人啊，一过五十，眼睛就不如先前了。',
    '恁妗子身子骨杠硬朗，天天早上还去菜园子挑水呢。',
    '今儿蒸一锅饽饽，恁拿几个回去给孩子尝尝。',
    '这公交车咋这么慢，等了半天还不来，急人。',
    '夜来下雪了，早起一开门白茫茫一片，真好看。',
    '小孩这个毛病不能惯着，得给他掰过来。',
    '这些鸡蛋是俺家老母鸡下的，蛋黄红红的，补身子。',
    '都后晌了，恁叔咋还不家来吃饭，上哪去了。',
    '俺说恁啊，外卖那玩意少吃，不干净，不如咱自己做的。',
    '泰山的山路难走，可上头的风景真不孬，值当。',
    '这豆浆是俺自家磨的，磨出来香喷喷的，带点甜味。',
    '恁把这些花生拿家去，自家种的，炒炒吃杠香。',
    '下了几天雨，今儿总算晴了，日头出来暖洋洋的。',
    '娘，恁歇着，这些碗俺来刷，恁忙活一晌午了。',
    '这集真大，俺转了半晌还没转到头呢。',
    '俺们山东的煎饼，放半个月都坏不了。',
    '那小孩真机灵，嘴又甜，见人就喊，谁见了都喜欢。',
    '秋收忙完了，等过了年，开春再忙春种。',
    '这两天俺腰有点酸，大概是割麦子累着了。',
    '这天说下雨不下雨，说晴天不晴天，别扭死人了。',
    '恁光管忙恁的活，俺这边啥都好，不用恁挂心。',
    '这大秋梨，炖个冰糖梨水喝，止咳还清肺。',
    '俺们全家都是大饭量，一顿饭一摞煎饼不够吃。',
    '村里现在都兴发微信，来来回回方便着呢。',
    '俺说今年的年货还是上集上买，热闹，有年味。',
    '早清一起，院子里的鸡就叫起来了，此起彼伏的。',
    '恁爹那个脾气就是那样，恁别往心里去，他是刀子嘴。',
    '等恁放了假，带上全家上海边玩玩，青岛的沙滩真不孬。',
]


def synth(key: str, text: str) -> str:
    wav_dir = f'{OUT_ROOT}/audio_files'
    out = f'{wav_dir}/fn_{key}.wav'
    if os.path.exists(out):
        return out
    s = SpeechSynthesizer(model=MODEL, voice=VOICE, instruction=INSTRUCTION,
                          format=AudioFormat.WAV_24000HZ_MONO_16BIT)
    audio = s.call(text)
    if audio is None:
        raise RuntimeError(f'fn_{key} 合成失败')
    with open(out, 'wb') as f:
        f.write(audio)
    fix_wav_header(out)
    with wave.open(out) as w:
        dur = w.getnframes() / w.getframerate()
    assert 2 < dur < 20, f'fn_{key} 时长异常 {dur:.1f}s'
    print(f'[ok] fn_{key} {dur:.1f}s', flush=True)
    return out


if __name__ == '__main__':
    audio_dir = f'{OUT_ROOT}/audio_files'
    json_dir = f'{OUT_ROOT}/json_files'
    os.makedirs(audio_dir, exist_ok=True)
    os.makedirs(json_dir, exist_ok=True)
    lines = []
    for i, text in enumerate(CORPUS, 1):
        synth(f'{i:02d}', text)
        lines.append(json.dumps({'key': f'fn_{i:02d}', 'audio': f'fn_{i:02d}.wav', 'txt': text},
                                ensure_ascii=False))
    with open(f'{json_dir}/shulaibao_fem_nat.jsonl', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    durs = []
    for line in lines:
        d = json.loads(line)['audio']
        with wave.open(f'{audio_dir}/{d}') as w:
            durs.append(w.getnframes() / w.getframerate())
    print(f'[ok] jsonl 落盘 {len(lines)} 条 -> {json_dir}/shulaibao_fem_nat.jsonl', flush=True)
    print(f'总时长 {sum(durs)/60:.1f}min | 单条 {min(durs):.1f}-{max(durs):.1f}s 均值 '
          f'{sum(durs)/len(durs):.1f}s', flush=True)
