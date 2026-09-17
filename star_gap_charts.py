# -*- coding: utf-8 -*-
"""板眼差距审计图表(2026-09-14):读 gap_audit/metrics.json → 8 张 PNG。
配色:蓝#2a78d6=原版,橙#eb6834=生成(dataviz 校验过的相邻对)。"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

C = {'orig': '#2a78d6', 'gen': '#eb6834'}
LBL = {'orig': '星爷原版(71.7s)', 'gen': '生成版300BPM(78.8s)'}
GRID = dict(color='#d9d9d9', lw=0.5)
plt.rcParams.update({
    'font.sans-serif': ['PingFang SC', 'Hiragino Sans GB', 'Arial Unicode MS'],
    'axes.unicode_minus': False, 'figure.facecolor': 'white',
    'axes.edgecolor': '#bfbfbf', 'axes.linewidth': 0.8, 'font.size': 10,
})
D = json.load(open('probe_out/dur探针/gap_audit/metrics.json'))
RAW, MET = D['raw'], D['metrics']
OUT = 'probe_out/dur探针/gap_audit'


def st_of(hz):
    return 12.0 * np.log2(np.asarray(hz, dtype=float) / 55.0)


def chars_of(k):
    return RAW[k]['chars']


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f'{OUT}/{name}', dpi=150)
    plt.close(fig)
    print(name)


# ---------- 01 F0 全段轨迹 ----------
fig, axes = plt.subplots(2, 1, figsize=(13, 6))
for ax, k in zip(axes, ['orig', 'gen']):
    f0 = np.array([v if v else np.nan for v in RAW[k]['f0']])
    t = np.arange(len(f0)) * RAW[k]['hop_s']
    ax.plot(t, st_of(f0), color=C[k], lw=0.8, alpha=0.8)
    # 行边界
    for ln in RAW[k]['lines'][1:]:
        if ln['s']:
            ax.axvline(ln['s'], color='#cccccc', lw=0.5, zorder=0)
    ax.set_ylabel('F0(半音,55Hz基准)')
    ax.set_title(LBL[k], loc='left', fontsize=11, color='#404040')
    ax.grid(**GRID)
    ax.set_ylim(0, 42)
axes[1].set_xlabel('时间(秒,各轨独立时轴)')
axes[0].set_title('音高轨迹:原版整体高约18半音且行内走势上扬 vs 生成低平', loc='left', fontsize=12)
save(fig, '01_f0_timeline.png')

# ---------- 02 能量全段 ----------
fig, axes = plt.subplots(2, 1, figsize=(13, 6))
for ax, k in zip(axes, ['orig', 'gen']):
    db = np.array(RAW[k]['db_rel'])
    t = np.arange(len(db)) * RAW[k]['hop_s']
    ax.fill_between(t, -60, db, color=C[k], alpha=0.55, lw=0)
    for ln in RAW[k]['lines'][1:]:
        if ln['s']:
            ax.axvline(ln['s'], color='#cccccc', lw=0.5, zorder=0)
    ax.set_ylim(-60, 2)
    ax.set_ylabel('RMS(dB,峰归零)')
    ax.set_title(LBL[k], loc='left', fontsize=11, color='#404040')
    ax.grid(**GRID)
axes[1].set_xlabel('时间(秒)')
axes[0].set_title('能量包络:原版起伏连续(动态28dB) vs 生成字间频繁塌陷(静音占20.8%)', loc='left', fontsize=12)
save(fig, '02_energy_timeline.png')

# ---------- 03 字时长分布 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
bins = np.arange(40, 1050, 30)
for k in ['orig', 'gen']:
    d = [c['d'] * 1000 for c in chars_of(k)]
    axes[0].hist(d, bins=bins, histtype='step', lw=2, color=C[k], label=LBL[k])
    xs = np.sort(d)
    axes[1].plot(xs, np.arange(1, len(xs) + 1) / len(xs), lw=2, color=C[k], label=LBL[k])
axes[0].set_xlabel('每字时长(ms)')
axes[0].set_ylabel('字数')
axes[0].set_title('字时长分布(直方图)', loc='left', fontsize=11)
axes[0].axvline(600, color='#999', lw=0.8, ls='--')
axes[0].text(615, axes[0].get_ylim()[1] * 0.9, '拖腔线600ms', fontsize=9, color='#666')
for m, k in [(MET['orig'], 'orig'), (MET['gen'], 'gen')]:
    axes[0].axvline(m['char_dur_ms']['median'], color=C[k], lw=1, ls=':')
axes[1].set_xlabel('每字时长(ms,排序)')
axes[1].set_ylabel('累计占比')
axes[1].set_title('ECDF:长字尾部分布(拖腔供给)', loc='left', fontsize=11)
axes[1].axvline(600, color='#999', lw=0.8, ls='--')
for ax in axes:
    ax.legend(frameon=False, fontsize=9)
    ax.grid(**GRID)
save(fig, '03_char_duration.png')

# ---------- 04 IOI 节奏 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for k in ['orig', 'gen']:
    iois, idx = [], 0
    for ln in RAW[k]['lines']:
        seg = chars_of(k)[idx:idx + ln['n']]
        idx += ln['n']
        iois += [(seg[i + 1]['s'] - seg[i]['s']) * 1000 for i in range(len(seg) - 1)]
    axes[0].plot(np.arange(len(iois)), iois, lw=1, color=C[k], label=LBL[k], alpha=0.85)
    axes[1].hist(iois, bins=np.arange(80, 900, 25), histtype='step', lw=2, color=C[k], label=LBL[k])
axes[0].axhline(200, color='#999', lw=0.8, ls='--')
axes[0].text(2, 208, '200ms字槽', fontsize=9, color='#666')
axes[0].set_xlabel('字序号(同文本同索引)')
axes[0].set_ylabel('相邻字起点间隔 IOI(ms)')
mo, mg = MET['orig']['ioi_ms'], MET['gen']['ioi_ms']
axes[0].set_title(f"IOI序列:原版CV {mo['cv']:.2f}起伏大 vs 生成CV {mg['cv']:.2f}匀速", loc='left', fontsize=11)
axes[1].set_xlabel('IOI(ms)')
axes[1].set_ylabel('次数')
axes[1].set_title('IOI分布', loc='left', fontsize=11)
for ax in axes:
    ax.legend(frameon=False, fontsize=9)
    ax.grid(**GRID)
save(fig, '04_ioi_rhythm.png')

# ---------- 05 气口 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
labels = ['b0<50ms\n(连读)', 'b1 50-180\n(小气口)', 'b2 180-400\n(板落)', 'b3 >400\n(大气口)']
x = np.arange(4)
for i, k in enumerate(['orig', 'gen']):
    bk = MET[k]['breath']['buckets']
    vals = [bk['b0<50ms'], bk['b1_50_180'], bk['b2_180_400'], bk['b3_400+']]
    axes[0].bar(x + (i - 0.5) * 0.36, vals, 0.34, color=C[k], label=LBL[k])
    for xx, v in zip(x + (i - 0.5) * 0.36, vals):
        axes[0].text(xx, v + 3, str(v), ha='center', fontsize=9, color='#404040')
axes[0].set_xticks(x, labels, fontsize=9)
axes[0].set_ylabel('次数(共289个字间隙)')
axes[0].set_title('气口分级(banyan b0-b3口径)', loc='left', fontsize=11)
axes[0].legend(frameon=False, fontsize=9)
axes[0].grid(axis='y', **GRID)
for k in ['orig', 'gen']:
    ends = [ln['end_gap'] * 1000 for ln in RAW[k]['lines'][:-1] if ln['end_gap'] is not None]
    axes[1].plot(np.arange(1, len(ends) + 1), ends, 'o-', ms=4, lw=1.4, color=C[k], label=LBL[k])
axes[1].set_xlabel('行号(1-36行尾间隙)')
axes[1].set_ylabel('行尾气口(ms)')
axes[1].set_title(f"行尾气口:原版均值 {MET['orig']['breath']['line_end_gap_ms_mean']:.0f}ms vs 生成 {MET['gen']['breath']['line_end_gap_ms_mean']:.0f}ms",
                  loc='left', fontsize=11)
axes[1].legend(frameon=False, fontsize=9)
axes[1].grid(**GRID)
save(fig, '05_breath.png')

# ---------- 06 行内平均轮廓 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
P = 11
for k in ['orig', 'gen']:
    fcs, ecs, idx = [], [], 0
    for ln in RAW[k]['lines']:
        seg = chars_of(k)[idx:idx + ln['n']]
        idx += ln['n']
        if len(seg) < 4:
            continue
        sv = np.array([st_of(c['f0_med']) if c['f0_med'] else np.nan for c in seg])
        dv = np.array([c['db'] for c in seg])
        pos = np.linspace(0, 1, len(seg))
        fcs.append(np.interp(np.linspace(0, 1, P), pos, sv - np.nanmean(sv)))
        ecs.append(np.interp(np.linspace(0, 1, P), pos, dv - dv.mean()))
    fcs, ecs = np.array(fcs), np.array(ecs)
    for ax, arr, unit in [(axes[0], fcs, '半音'), (axes[1], ecs, 'dB')]:
        m = np.nanmean(arr, axis=0)
        s = np.nanstd(arr, axis=0)
        xx = np.linspace(0, 1, P) * 100
        ax.plot(xx, m, lw=2, color=C[k], label=LBL[k])
        ax.fill_between(xx, m - s, m + s, color=C[k], alpha=0.15, lw=0)
axes[0].set_ylabel('相对行内均值的F0(半音)')
axes[0].set_title('行内平均音高轮廓(±1std):原版整体走势上扬(+3.6st/行) vs 生成下垂(-1.5st/行)', loc='left', fontsize=11)
axes[1].set_ylabel('相对行内均值的能量(dB)')
axes[1].set_title('行内平均能量轮廓:原版渐进加压 vs 生成前重后衰', loc='left', fontsize=11)
for ax in axes:
    ax.set_xlabel('行内位置(%)')
    ax.legend(frameon=False, fontsize=9)
    ax.grid(**GRID)
    ax.axhline(0, color='#bfbfbf', lw=0.8)
save(fig, '06_line_contour.png')

# ---------- 07 音高动力学 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for k in ['orig', 'gen']:
    jumps, idx = [], 0
    for ln in RAW[k]['lines']:
        seg = chars_of(k)[idx:idx + ln['n']]
        idx += ln['n']
        sv = [st_of(c['f0_med']) for c in seg if c['f0_med']]
        jumps += [abs(b - a) for a, b in zip(sv[:-1], sv[1:])]
    axes[0].hist(jumps, bins=np.arange(0, 18, 0.75), histtype='step', lw=2, color=C[k], label=LBL[k])
    # 每行 declination 斜率
    sl, idx = [], 0
    allst = np.array([st_of(c['f0_med']) for c in chars_of(k) if c['f0_med']])
    base = allst.mean()
    for ln in RAW[k]['lines']:
        seg = chars_of(k)[idx:idx + ln['n']]
        idx += ln['n']
        pts = [(i / (len(seg) - 1), st_of(c['f0_med']) - base) for i, c in enumerate(seg) if c['f0_med']]
        if len(pts) >= 3:
            xx, yy = zip(*pts)
            sl.append(np.polyfit(xx, yy, 1)[0])
    axes[1].plot(np.arange(1, len(sl) + 1), sl, 'o-', ms=4, lw=1.2, color=C[k], label=LBL[k])
axes[0].set_xlabel('相邻字F0跳变(半音)')
axes[0].set_ylabel('次数')
mo, mg = MET['orig']['f0'], MET['gen']['f0']
axes[0].set_title(f"相邻字音程:原版均值 {mo['adj_jump_st_mean']:.1f}st vs 生成 {mg['adj_jump_st_mean']:.1f}st(p90 {mo['adj_jump_st_p90']:.0f} vs {mg['adj_jump_st_p90']:.0f})",
                  loc='left', fontsize=10.5)
axes[1].axhline(0, color='#bfbfbf', lw=0.8)
axes[1].set_xlabel('行号')
axes[1].set_ylabel('行内F0走势斜率(半音/行)')
axes[1].set_title(f"句调方向:原版平均 {mo['declination_st_per_line']:+.1f}st 上扬 vs 生成 {mg['declination_st_per_line']:+.1f}st 下垂",
                  loc='left', fontsize=11)
for ax in axes:
    ax.legend(frameon=False, fontsize=9)
    ax.grid(**GRID)
save(fig, '07_pitch_dynamics.png')

# ---------- 08 差距总表 ----------
rows = [
    ('语速 字/秒', MET['gen']['chars_per_s'] / MET['orig']['chars_per_s']),
    ('字时长中位 ms', MET['gen']['char_dur_ms']['median'] / MET['orig']['char_dur_ms']['median']),
    ('IOI变异CV(越小越匀)', MET['gen']['ioi_ms']['cv'] / MET['orig']['ioi_ms']['cv']),
    ('板对齐偏差ms(越小越齐)', MET['gen']['ioi_ms']['grid_dev_ms'] / MET['orig']['ioi_ms']['grid_dev_ms']),
    ('PVI 时长成对变异', MET['gen']['ioi_ms']['pvi'] / MET['orig']['ioi_ms']['pvi']),
    ('行时长CV(表达性伸缩)', MET['gen']['line_dur_cv'] / MET['orig']['line_dur_cv']),
    ('静音占比', MET['gen']['breath']['sil_ratio'] / MET['orig']['breath']['sil_ratio']),
    ('行尾气口ms', MET['gen']['breath']['line_end_gap_ms_mean'] / MET['orig']['breath']['line_end_gap_ms_mean']),
    ('b3大气口次数', MET['gen']['breath']['buckets']['b3_400+'] / max(MET['orig']['breath']['buckets']['b3_400+'], 1)),
    ('F0中位Hz(音区)', 107.4 / 316.0),
    ('字级音高std st', 3.89 / 4.43),
    ('相邻跳变st', MET['gen']['f0']['adj_jump_st_mean'] / MET['orig']['f0']['adj_jump_st_mean']),
    ('句调斜率st(方向相反)', -1.54 / 3.57),
    ('能量动态dB', MET['gen']['energy']['dyn_db'] / MET['orig']['energy']['dyn_db']),
    ('字级能量std dB', 7.05 / 4.60),
    ('频谱重心Hz(亮度)', MET['gen']['timbre']['centroid_hz'] / MET['orig']['timbre']['centroid_hz']),
]
fig, ax = plt.subplots(figsize=(10, 7))
names = [r[0] for r in rows][::-1]
vals = [r[1] for r in rows][::-1]
colors = [C['gen'] if v > 1.15 or v < 0.87 else '#8c8c8c' for v in vals]
ax.barh(names, vals, color=colors, height=0.62)
for i, v in enumerate(vals):
    if v >= 0:
        ax.text(v + 0.06, i, f'{v:.2f}×', va='center', ha='left', fontsize=9, color='#404040')
    else:
        ax.text(v - 0.06, i, f'{v:.2f}×', va='center', ha='right', fontsize=9, color='#404040')
ax.axvline(1.0, color='#404040', lw=1)
ax.axvline(0, color='#404040', lw=0.8)
ax.set_xlabel('生成/原版 比值(1=持平;偏色=超±15%;负值=方向相反)')
ax.set_title('全维度差距总表:生成 ÷ 原版', loc='left', fontsize=12)
ax.set_xlim(-0.8, 3.9)
ax.grid(axis='x', **GRID)
save(fig, '08_gap_summary.png')
print('CHARTS_DONE')
