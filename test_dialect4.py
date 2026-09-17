# -*- coding: utf-8 -*-
"""能力边界刺探(粤语零样本克隆)。

验证四个假设:
  E1 稳健性:换 3 句不同普通话文本,粤语克隆是否稳定(排除单句巧合)
  E2 参考时长边界:4.9s / 3.5s / 1.9s 参考音频,从哪档开始退化
  E3 长文本漂移:120 字长文一次生成,口音是否从头保持到尾
输出 out_dialect4/,判听维度见文件名。
"""
import sys
import os
import time
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')

from cosyvoice.cli.cosyvoice import WordVoice

C3 = 'You are a helpful assistant.<|endofprompt|>'
REF_FULL = ('dialect_ref/cantonese.wav', f'{C3}今天天气好好，我哋一齐去街市，买啲苹果同梨。')
REF_3S = ('dialect_ref/cant_3s.wav', f'{C3}今天天气好好，我哋去街市买菜。')
REF_1S = ('dialect_ref/cant_1s.wav', f'{C3}你好，我系善怡。')

TXT_SHORT = "你去哪儿啊？我跟你一块儿去。"
TXT_FORMAL = "根据最新的市场调研报告，消费者的购买习惯正在发生显著变化。"
TXT_NUM = "他明天早上八点半在济南火车站等我们，一共十五个人。"
TXT_LONG = ("话说那年秋天，村里来了个说书的先生，就在老槐树底下摆了张桌子。"
            "天还没黑，家家户户就端着饭碗出来了，里三层外三层围了个水泄不通。"
            "先生一拍醒木，满场顿时鸦雀无声，只听见秋风刮着树叶沙沙地响。"
            "他从杨家将讲到岳飞传，一直说到月亮爬上了东墙，人们还舍不得散去。")

TESTS = [
    # E1 稳健性:同一 4.9s 粤语参考,换 3 句新普通话文本
    ('E1a_short_4.9sref',   TXT_SHORT,  REF_FULL),
    ('E1b_formal_4.9sref',  TXT_FORMAL, REF_FULL),
    ('E1c_numbers_4.9sref', TXT_NUM,    REF_FULL),
    # E2 参考时长:同一句文本(E1c),参考从长到短
    ('E2_3.5sref', TXT_NUM, REF_3S),
    ('E2_1.9sref', TXT_NUM, REF_1S),
    # E3 长文本口音漂移
    ('E3_long_120chars_4.9sref', TXT_LONG, REF_FULL),
]

OUT_DIR = 'out_dialect4'


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("加载底座模型...")
    t0 = time.time()
    model = WordVoice(model_dir='checkpoints/Fun-CosyVoice3-0.5B')
    print(f"模型加载完毕,耗时 {time.time() - t0:.1f}s")

    for name, tts_text, (ref_wav, prompt_text) in TESTS:
        t2 = time.time()
        for j in model.inference_zero_shot(tts_text, prompt_text, ref_wav, text_frontend=False):
            tts_speech = j['tts_speech']
        out = f'{OUT_DIR}/{name}.wav'
        torchaudio.save(out, tts_speech, model.sample_rate)
        dur = tts_speech.shape[1] / model.sample_rate
        print(f"[{name}] 产出 {dur:.1f}s -> {out}  耗时 {time.time() - t2:.1f}s")

    print("全部完成。")


if __name__ == '__main__':
    main()
