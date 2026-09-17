# G1 机器裁决(预注册:migration-plan G1 段,跑前写死):
#   MMS-FA 对齐(字数 assert),目标字(字2/字4)区间 end-start;
#   判据:合并 14 点斯皮尔曼 ρ≥0.8=可校准 -> 分段线性换算表(目标ms->指令ms)写 outputs/wv_g1_calib.json
#   副记录:非目标 5 字总时长连带漂移(vs default 基线)
# 运行:cd models/WordVoice-main && .venv/bin/python wv_g1v.py
import json
import sys
from pathlib import Path

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')

from get_timestamp_mmsfa import MMSFA_Aligner

TMP = Path('wv_tri_out')
OUT = Path('/Users/weilei/DialVox Studio/outputs')

TEXT = '新生儿没有牙'
TARGETS = [2, 4]
ANCHORS = [200, 400, 600, 800, 1000, 1200, 1400]

ALIGNER = MMSFA_Aligner(model_path='checkpoints/mms_fa')


def _ranks(xs):
    """平均秩(并列取平均),spearman=对秩做 pearson"""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = sum((x - ma) ** 2 for x in ra) ** 0.5
    db = sum((y - mb) ** 2 for y in rb) ** 0.5
    return num / (da * db) if da * db else float('nan')


def measure(path, ci):
    """(目标字时长ms, 非目标5字总时长ms)"""
    words = ALIGNER.infer(str(path), ' '.join(TEXT), 'zh')
    assert ''.join(w['word'] for w in words) == TEXT, \
        f"{Path(path).name} 对齐字数不符: {[w['word'] for w in words]}"
    dur = (words[ci]['end'] - words[ci]['start']) * 1000
    rest = sum((w['end'] - w['start']) for i, w in enumerate(words) if i != ci) * 1000
    return dur, rest


def main():
    def_dur = {ci: measure(TMP / 'g1_def.wav', ci) for ci in TARGETS}
    print(f"default 基线: 「儿」={def_dur[2][0]:.0f}ms 「有」={def_dur[4][0]:.0f}ms "
          f"(模板 260/190ms);非目标5字总时长 儿位={def_dur[2][1]:.0f} 有位={def_dur[4][1]:.0f}ms")

    rows = []
    for ci in TARGETS:
        print(f"\n===== 字{ci}『{TEXT[ci]}』=====")
        for ms in ANCHORS:
            try:
                dur, rest = measure(TMP / f'g1_c{ci}_a{ms}.wav', ci)
            except (AssertionError, FileNotFoundError) as ex:
                print(f"指令{ms}ms: 失败({ex})")
                rows.append({'ci': ci, 'cmd': ms, 'dur': None, 'rest': None})
                continue
            drift = rest - def_dur[ci][1]
            rows.append({'ci': ci, 'cmd': ms, 'dur': round(dur, 1), 'rest': round(rest, 1)})
            print(f"指令{ms:>5}ms -> 实付{dur:6.0f}ms  兑现率{dur/ms:4.0%}  "
                  f"非目标5字连带{drift:+.0f}ms")

    valid = [r for r in rows if r['dur'] is not None]
    pts_all = [(r['cmd'], r['dur']) for r in valid]
    rho_all = spearman([p[0] for p in pts_all], [p[1] for p in pts_all])
    rho_ci = {ci: spearman([r['cmd'] for r in valid if r['ci'] == ci],
                           [r['dur'] for r in valid if r['ci'] == ci])
              for ci in TARGETS if sum(1 for r in valid if r['ci'] == ci) >= 3}
    print(f"\n斯皮尔曼 ρ(合并{len(pts_all)}点)={rho_all:.3f}  "
          + '  '.join(f"字{ci}ρ={v:.3f}" for ci, v in rho_ci.items()))

    verdict = ('活(ρ≥0.8,可校准)' if rho_all >= 0.8 else
               '死(ρ<0.6,dur只能粗调)' if rho_all < 0.6 else '弱(0.6≤ρ<0.8)')
    print(f"判定: {verdict}")

    if rho_all >= 0.8:  # 预放大换算表:目标ms->指令ms,分段线性(以合并曲线为准)
        pts = sorted(pts_all)
        calib = {'text': TEXT, 'targets': TARGETS, 'rho': round(rho_all, 3),
                 'rho_per_char': {str(k): round(v, 3) for k, v in rho_ci.items()},
                 'points': pts, 'default_ms': {str(ci): round(def_dur[ci][0], 1) for ci in TARGETS},
                 'rows': rows,
                 'note': '用法: desired_ms 经 points 分段线性反解得 cmd_ms,即 G2 预放大'}
        json.dump(calib, open(OUT / 'wv_g1_calib.json', 'w'), ensure_ascii=False, indent=1)
        print(f"换算表已写: outputs/wv_g1_calib.json")


if __name__ == '__main__':
    main()
