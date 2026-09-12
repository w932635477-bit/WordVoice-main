# -*- coding: utf-8 -*-
"""阶段2 第一动作:自造山东话数来宝语料(训练文档 §阶段2,2026-09-12 go)。
语料=七字句为主、合辙押韵的数来宝短段(风格锚=星爷_副本2/星爷.txt 说唱词 + bb_01 竹板句);
音频=百炼复刻音色(dvxmale/dvxfem,方言成色已验 registry 9-07/9-12)+ 山东+快板节奏指令。
单一事实源=本脚本 CORPUS 表:生成 wav 同时落 5A-Pipeline 输入 jsonl(shulaibao.jsonl)。
输出: ../WordVoice-5A-Pipeline/shulaibao/{audio_files/*.wav, json_files/shulaibao.jsonl}
用法: .venv/bin/python gen_shulaibao.py   (幂等,已存在即 skip)
"""
import json
import os
import sys
import wave

from dotenv import load_dotenv
import dashscope
from dashscope.audio.tts_v2 import SpeechSynthesizer, AudioFormat

sys.path.insert(0, '.')
from gen_seeds_api import fix_wav_header, check_wav  # noqa: E402

load_dotenv()
dashscope.api_key = os.environ['DASHSCOPE_API_KEY']

MODEL = 'cosyvoice-v3-flash'
INSTRUCTION = '请用地道的山东话表达，口音要浓，节奏要快，像说数来宝快板一样干脆利落。'
VOICES = {'m': 'cosyvoice-v3-flash-dvxmale-cfbee2459c7b4bdaab1553bf747e7314',
          'f': 'cosyvoice-v3-flash-dvxfem-76c2777b383e44f88edbf1fc6b4588e5'}
OUT_ROOT = '../WordVoice-5A-Pipeline/shulaibao'

# (序号, 声部, 文本)——数来宝短段,偶句押韵,山东味词汇:俺/恁/杠赛来/得劲/夜来/晌午
CORPUS = [
    ('01', 'm', '竹板一打震天响，夸夸俺的家乡棒，山东好汉排成行，个顶个的都是杠。'),
    ('02', 'f', '煎饼卷葱杠赛来，俺一顿能吃好几张，恁要问了为啥香，山东滋味肚里装。'),
    ('03', 'm', '趵突泉里水汪汪，大明湖畔柳丝长，千佛山上游人忙，济南风光美名扬。'),
    ('04', 'f', '东岳泰山入云端，十八盘上人不断，登顶看个日出现，那个滋味赛神仙。'),
    ('05', 'm', '潍坊萝卜脆又甜，烟台苹果大又圆，莱阳梨儿水分添，山东瓜果吃不完。'),
    ('06', 'f', '夜来晌午俺赶集，集上人多挤啊挤，买了萝卜买了梨，捎带周村烧饼皮。'),
    ('07', 'm', '恁要来俺山东逛，先把煎饼尝一尝，再喝一碗羊汤汤，浑身暖和心舒畅。'),
    ('08', 'f', '山东汉子个子高，性格直爽脾气好，办事从来不打飘，说一中一说到就到。'),
    ('09', 'm', '晌午头里吃啥饭？大葱饺子就蒜瓣，蘸上一碟好醋酸，吃了个肚儿滚瓜圆。'),
    ('10', 'f', '青岛啤酒名气大，端起酒杯别害怕，一口下去冒酒花，那个滋味顶呱呱。'),
    ('11', 'm', '打竹板，走上前，说说山东庄稼汉，春种秋收不偷懒，粮仓堆得冒了尖。'),
    ('12', 'f', '蒲松龄，写聊斋，淄博烧烤火起来，小饼卷葱蘸酱菜，南来北往客人爱。'),
    ('13', 'm', '景阳冈上武二郎，赤手空拳打虎忙，好汉名声传四方，俺们山东美名扬。'),
    ('14', 'f', '周村烧饼薄又脆，上面芝麻一溜缀，掰一块来放嘴内，嘎嘣一声真干脆。'),
    ('15', 'm', '微山湖上静悄悄，湖水映着晚霞烧，渔船悠悠水上漂，鱼虾满仓乐陶陶。'),
    ('16', 'f', '俺爹俺娘住乡下，院子里种着丝瓜花，老两口身体杠硬朗，天天乐得笑哈哈。'),
    ('17', 'm', '正月十五闹花灯，元宵煮得热腾腾，一家老小出门庭，看灯看到大天明。'),
    ('18', 'f', '二月二，龙抬头，家家户户炒豆豆，你一把来我一把，吃得嘴角流香油。'),
    ('19', 'm', '麦子熟了遍地黄，镰刀磨得亮堂堂，割麦子来打麦场，今年又是好粮仓。'),
    ('20', 'f', '冬天到了雪花飘，白菜萝卜窖里藏，煎饼大葱就热汤，日子过得赛蜜糖。'),
    ('21', 'm', '东家大婶西家哥，凑到一起啦个呱，东拉西扯一晌午，越拉越觉得得劲儿。'),
    ('22', 'f', '小妮子，小小子，放了学来不淘气，帮着爹娘干零活，人人夸个好孩子。'),
    ('23', 'm', '说山东，道山东，山东出了个大孔圣，仁义礼智传天下，文化根基扎得正。'),
    ('24', 'f', '竹板一收锣鼓响，俺的话儿说不完，恁要来到俺山东，管保恁来了不想还。'),
]


def synth(key: str, voice: str, text: str) -> str:
    wav_dir = f'{OUT_ROOT}/audio_files'
    out = f'{wav_dir}/sb_{key}.wav'
    if os.path.exists(out):
        print(f'[skip] {out}', flush=True)
        return out
    s = SpeechSynthesizer(model=MODEL, voice=voice, instruction=INSTRUCTION,
                          format=AudioFormat.WAV_24000HZ_MONO_16BIT)
    audio = s.call(text)
    if audio is None:
        raise RuntimeError(f'{key} 合成失败')
    with open(out, 'wb') as f:
        f.write(audio)
    fix_wav_header(out)
    check_wav(out)
    with wave.open(out) as w:
        dur = w.getnframes() / w.getframerate()
    print(f'[ok] sb_{key} {dur:.1f}s', flush=True)
    return out


if __name__ == '__main__':
    audio_dir = f'{OUT_ROOT}/audio_files'
    json_dir = f'{OUT_ROOT}/json_files'
    os.makedirs(audio_dir, exist_ok=True)
    os.makedirs(json_dir, exist_ok=True)
    lines = []
    for key, gender, text in CORPUS:
        synth(key, VOICES[gender], text)
        lines.append(json.dumps({'key': f'sb_{key}', 'audio': f'sb_{key}.wav', 'txt': text},
                                ensure_ascii=False))
    with open(f'{json_dir}/shulaibao.jsonl', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'[ok] jsonl 落盘 {len(lines)} 条 -> {json_dir}/shulaibao.jsonl', flush=True)
