# 实验 #11 根因排查(2026-08-29):MMS-FA 实测音频逐字时长 vs 注入值
# 用户耳朵裁决:C 气口/拖长/快慢全不对,最后一个字被压缩没了;日志 generated_control_dict 却声称落地
# 嫌疑:LLM 规划层(dur_list)与实际音频(flow matching 产物)脱节 —— 本脚本量实际音频
# 三份音频:原版段(应还原 tpl json,对齐器可信度锚)/ C 回灌 / A 自由

import json
import sys
sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')

from get_timestamp_mmsfa import MMSFA_Aligner

TEXT = "禀夫人小人本住在苏州的城边家中有屋又有田生活乐无边"
WORDS = ' '.join(list(TEXT))

aligner = MMSFA_Aligner(model_path='checkpoints/mms_fa')


def measure(path):
    res = aligner.infer(path, WORDS, 'zh')
    res = aligner.optimize(path, res)
    durs, gaps = [], []
    for i, r in enumerate(res):
        durs.append(round(r['end'] - r['start'], 3))
        gaps.append(round(res[i + 1]['start'] - r['end'], 3) if i + 1 < len(res) else None)
    return durs, gaps


tpl = json.load(open('/Users/weilei/DialVox Studio/templates/星爷_tpl_std.json'))['std']
INJ_DUR = [int(round(d * 1000)) for d in tpl['durs'][45:70]]   # 注入的毫秒
INJ_GAP = tpl['gaps'][45:70]                                   # 注入的原始 gap(秒)

CASES = [
    ('原版段(锚)', '/Users/weilei/DialVox Studio/outputs/星爷_原版_第5-7行.wav', False),
    ('C 回灌', 'exp11_C.wav', True),
    ('A 自由', 'exp10_v2_A.wav', False),
]

for name, path, with_inj in CASES:
    durs, gaps = measure(path)
    print(f"\n===== {name} ({path}) =====")
    print("字  实测dur   实测gap   原版dur   原版gap" + ("   注入dur_ms" if with_inj else ""))
    for i, ch in enumerate(TEXT):
        g = f"{gaps[i]:.2f}" if gaps[i] is not None else " 末尾"
        line = f"{i:2d} {ch}  {durs[i]:.3f}s   {g}s   {tpl['durs'][45 + i]:.2f}s   {tpl['gaps'][45 + i]:.2f}s"
        if with_inj:
            line += f"   {INJ_DUR[i]}"
        print(line)
    voiced = sum(d for d in durs)
    print(f"语音总和={voiced:.2f}s  末字dur={durs[-1]:.3f}s")
