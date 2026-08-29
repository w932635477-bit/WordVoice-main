# 实验 #19(2026-08-29):全篇管线化第一步——组 2-11 A0 生成(行 8-37,每 3 行一组)
# 预注册(跑前写死,trustworthy-experiments 框架):
#   背景: B1 三连冠终局定型,#19 管线化=B1 路线上全篇 71s 十几行评板眼贴脸度
#   分组: 组1=行5-7 复用 exp16_A0(与已验证产物零漂移,不重生成);组2-11=行8-37 每 3 行一组(与已验证 3 行连串形态同构)
#   生成条件: 同 exp16——prompt=前4行文本+12s 参考,control={} 零注入,seed=2026+k(可复现,组间异序列)
#   本脚本只生成不塑形(塑形=exp19_shape.py,moss-mlx-venv 环境);塑形盲听 OEC 见 shape 头注释
#   Twyman: 某组生成崩(漏字/多字/明显劣化)→ 该组 DTW 会拉歪,先疑生成质量非塑形逻辑
# 运行:cd models/WordVoice-main && .venv/bin/python ../exp19_gen.py
import sys

sys.path.append("CosyVoice/third_party/Matcha-TTS")
sys.path.append("CosyVoice")
sys.path.append("xxh_tools")

import torch

import wordvoice_infer as wi
from get_timestamp_mmsfa import MMSFA_Aligner
from cosyvoice.cli.cosyvoice import WordVoice

# 行 8-37(templates/星爷.txt,与 tpl_std line_lens 顺序一致),每 3 行一组连串(去标点直连)
GROUPS = [
    "谁知那唐伯虎他蛮横不留情勾结官府目无天占我大屋夺我田",
    "我爷爷跟他来翻脸惨被他一棍来打扁我奶奶骂他欺善民",
    "反被他捉进了唐府强奸了一百遍一百遍最后他悬梁自尽一个人奸",
    "他还将我父子逐出了家园流落到江边我为求养老爹",
    "只有独自行乞在庙前谁知那唐伯虎他实在太阴险知道此情形",
    "竟派人来暗算把我父子狂殴在市前小人身壮健",
    "残命得留存可怜老父他魂归天此恨更难填",
    "为求葬老爹唯有卖身为奴自作贱一面勤赚钱",
    "那一面读书篇发誓把功名显手刃仇人意志坚",
    "从此唐衍诗集伴身边我铭记此仇不共戴天",
]
OUT_DIR = "/Users/weilei/DialVox Studio/outputs"

print(f"共 {len(GROUPS)} 组(组2-11,行8-37);组1=行5-7 复用 exp16_A0")
wi.Aligner_Model = MMSFA_Aligner(model_path="checkpoints/mms_fa")
wi.wordvoice = WordVoice(
    model_dir="checkpoints/Fun-CosyVoice3-0.5B",
    llm_path="checkpoints/WordVoice-base-0.5B/wordvoice_llm_zh.pt",
    flow_path="checkpoints/WordVoice-base-0.5B/wordvoice_fm.pt",
    hyper_yaml_path="config/wordvoice.yaml",
)

prompt_text = "哼还好我拼命的护住了脸，我英俊的相貌才得以保存。今晚要找机会向她来表白，看你个秋香对我动情不动情。"
prompt_speech = "/Users/weilei/DialVox Studio/templates/星爷_12s参考_24k_mono.wav"

for k, text in enumerate(GROUPS):
    torch.manual_seed(2026 + k)
    out = f"{OUT_DIR}/exp19_A0_g{k + 2}.wav"
    wi.eval(prompt_text, prompt_speech, text, {}, out, "zh")
    print(f"组{k + 2} 生成完毕 → {out}")
print("全部组生成完毕")
