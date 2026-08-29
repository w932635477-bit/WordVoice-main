# 实验 #12 尺子偏差表:人工切(波形图读数,三尺真值)vs MMS-FA 全量 vs MMS-FA 切段
# 人工切依据 outputs/exp12_包络图.png(10ms 帧 RMS 包络,0.1s 刻度),读数精度约 ±20ms
# 输出:三尺逐字对照 + 锚点偏差 + templates/星爷_第5-7行_人工切.json

import json

TEXT = "禀夫人小人本住在苏州的城边家中有屋又有田生活乐无边"
OFFSET = 12.44

# 人工切(包络图逐字起止,秒;24 边含衰减尾音到 8.35,8.35-8.50 为气息不计数)
MANUAL = [
    (0.02, 0.23), (0.33, 0.44), (0.52, 0.76), (1.17, 1.38), (1.46, 1.60),
    (1.62, 1.75), (1.77, 1.90), (2.02, 2.24), (2.30, 2.46), (2.62, 2.95),
    (3.15, 3.26), (3.28, 3.50), (3.56, 4.12), (4.20, 4.38), (4.51, 4.77),
    (4.85, 5.04), (5.14, 5.30), (5.46, 5.65), (5.77, 5.97), (6.04, 6.45),
    (6.70, 6.97), (7.03, 7.20), (7.37, 7.54), (7.66, 7.82), (7.96, 8.35),
]

tpl = json.load(open('/Users/weilei/DialVox Studio/templates/星爷_tpl_std.json'))['std']
full = [(tpl['onsets'][45 + i] - OFFSET, tpl['ends'][45 + i] - OFFSET) for i in range(25)]
red = json.load(open('/Users/weilei/DialVox Studio/outputs/exp12_切段对齐.json'))
seg = [(r['start'], r['end']) for r in red]


def durs_gaps(spans):
    durs = [round(e - s, 3) for s, e in spans]
    gaps = [round(spans[i + 1][0] - spans[i][1], 3) if i + 1 < len(spans) else None
            for i in range(len(spans))]
    return durs, gaps


md, mg = durs_gaps(MANUAL)
fd, fg = durs_gaps(full)
sd, sg = durs_gaps(seg)

# 锚点(答案已知):三处行末拖长 + 两处大停顿 + 行末字后 gap
ANCHORS = [
    ('人2后停顿', 'gap', 2), ('州9拖长', 'dur', 9), ('州9后停顿', 'gap', 9),
    ('边12拖长(行5末)', 'dur', 12), ('田19拖长(行6末)', 'dur', 19), ('田19后停顿', 'gap', 19),
    ('边24拖长(行7末)', 'dur', 24), ('边24后停顿', 'gap', 24),
]
M = {'dur': md, 'gap': mg}
F = {'dur': fd, 'gap': fg}
S = {'dur': sd, 'gap': sg}

print('=== 逐字对照(dur 秒) ===')
print('字    人工   全量   切段  | gap人工 全量  切段')
for i, ch in enumerate(TEXT):
    g = lambda v: f'{v:.2f}' if v is not None else ' 末'
    print(f'{i:2d} {ch}  {md[i]:.2f}  {fd[i]:.2f}  {sd[i]:.2f} | {g(mg[i])}  {g(fg[i])}  {g(sg[i])}')

print('\n=== 锚点偏差表(基准=人工切;偏差%=(尺-人工)/人工) ===')
ok_full = ok_red = 0
for name, kind, i in ANCHORS:
    mv, fv, sv = M[kind][i], F[kind][i], S[kind][i]
    if mv is None:
        continue
    pf = (fv - mv) / mv * 100
    ps = (sv - mv) / mv * 100
    jf = abs(pf) < 20
    js = abs(ps) < 20
    ok_full += jf
    ok_red += js
    print(f'{name:14s} 人工={mv:.2f}s 全量={fv:.2f}({pf:+.0f}%{"✓" if jf else "✗"}) 切段={sv:.2f}({ps:+.0f}%{"✓" if js else "✗"})')
print(f'\n锚点 ±20% 通过率: 全量 {ok_full}/{len(ANCHORS)}  切段 {ok_red}/{len(ANCHORS)}')

out = {
    'text': TEXT,
    'source': '星爷.wav 12.44-20.73s(第5-7行,25字)',
    'method': 'exp12 包络图(10ms RMS)人工切,2026-08-29;精度±20ms;尾音衰减段计入字内,纯气息不计',
    'chars': [{'char': TEXT[i], 'start': MANUAL[i][0], 'end': MANUAL[i][1],
               'dur': md[i], 'gap_next': mg[i]} for i in range(25)],
    'anchors': {'行末拖长': [12, 19, 24], '大停顿位': ['人2后 0.41s 硬静音', '州9后 0.20s', '田19后 0.25s']},
}
json.dump(out, open('/Users/weilei/DialVox Studio/templates/星爷_第5-7行_人工切.json', 'w'),
          ensure_ascii=False, indent=1)
print('\n人工切 json 已写入 templates/星爷_第5-7行_人工切.json')
