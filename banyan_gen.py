# -*- coding: utf-8 -*-
"""板眼标签生成器 v1(2026-09-14):流水板(有板无眼1/4)规则件,文本+板式+BPM→字级 dur/bnd。
依据 docs/research/prosody-label-generator-landscape-2026-09-14.md 裁定:
- 字级粒度(板式记谱精度),字内微节奏不写(留给引擎,RMSSinger粒度匹配原则)
- bnd=字后气口时长等级(b0连续/b1≤50ms/b2≤180ms/b3≤400ms/b4>400ms),板落气口通道
- dur 量化到 40ms token 格(与 wordvoice_infer.py int(val/40) 对齐,命令即精确值)
- 硬顶 1000ms(1200ms 档探针崩溃36%,长dur真空上界)
输出同时产 control_dict 与内联标签串(=CONTROL_TAG_PATTERN 训练输入格式,训练接口对齐)。
"""
import math

TOKEN_MS = 40          # 1 token = 40ms(25 token/s)
MAX_DUR_MS = 1000      # 生成器硬顶(引擎 clamp 上限1360=34档,1200已探针崩溃)

BANSHI = {
    'liushui': {       # 流水板/快板:有板无眼,每字一拍
        'per_char_beats': 1.0,
        'upper_end_beats': 1.0,   # 上句仄收不拖
        'rhyme_end_beats': 2.0,   # 下句韵脚拖腔2拍
        'upper_end_bnd': 'b2',    # 上句末小气口
        'rhyme_end_bnd': 'b3',    # 韵脚后板落气口
    },
}


def _q(ms: float) -> int:
    """量化到 40ms token 格并夹硬顶。"""
    return max(TOKEN_MS, min(int(round(ms / TOKEN_MS)) * TOKEN_MS, MAX_DUR_MS))


def generate(lines: list, banshi: str = 'liushui', bpm: int = 180) -> list:
    """按板式代数产每行标签。lines=已分句文本;couplet 联句:偶数行(0起)上句,奇数行下句韵脚。
    返回 [{text, control_dict, tags, expect_ms, n}],expect_ms=sum(dur)。"""
    rule = BANSHI[banshi]
    beat_ms = 60000.0 / bpm
    out = []
    for i, line in enumerate(lines):
        chars = [c for c in line if '一' <= c <= '鿿']
        n = len(chars)
        is_rhyme = (i % 2 == 1)  # couplet:下句押韵
        dur, bnd = {}, {}
        for j in range(n):
            dur[j] = _q(beat_ms * rule['per_char_beats'])
        dur[n - 1] = _q(beat_ms * (rule['rhyme_end_beats'] if is_rhyme else rule['upper_end_beats']))
        bnd[n - 1] = rule['rhyme_end_bnd'] if is_rhyme else rule['upper_end_bnd']
        tags = ''
        for j, c in enumerate(chars):
            tags += c
            if j in dur:
                tags += f'[dur:{dur[j]}]'
            if j in bnd:
                tags += f'[bnd:{bnd[j]}]'
        out.append({'text': ''.join(chars), 'n': n, 'is_rhyme': is_rhyme,
                    'control_dict': {'dur': dur, 'bnd': bnd},
                    'tags': tags, 'expect_ms': sum(dur.values())})
    return out


if __name__ == '__main__':
    demo = ['闲言碎语不要讲', '表一表好汉武二郎', '那武松学拳到过少林寺']
    for r in generate(demo):
        flag = '韵' if r['is_rhyme'] else '仄'
        print(f"{r['text']}({r['n']}字,{flag}收) 预期{r['expect_ms']}ms")
        print(f"  标签: {r['tags']}")
        assert r['control_dict']['dur'][r['n'] - 1] <= MAX_DUR_MS
        assert all(v % TOKEN_MS == 0 for v in r['control_dict']['dur'].values())
    print('SELF_CHECK_OK')
