# 实验 #18 B3(2026-08-29):B2 抖修版——低速段改「atempo=0.5 拉满+插静音」,>2x 区不再硬拉
# 预注册(跑前写死,trustworthy-experiments 框架):
#   背景: B2 板眼更像(裁决)但「有点抖」——>2x 慢放区 atempo artifacts 坐实(Twyman 正中)
#   H1: B3 板眼≈B2(0.8s 保留补齐),抖消除(自然度≥B1)
#   OEC: 三方盲听(B1/B2/B3 打乱)两问:①板眼最像原版?②自然度最好?(重点:抖还在不在、插入处断不断)
#   唯一变量: 低速段(rate<0.5)的执行方式——atempo 链硬拉 → atempo=0.5 拉满+段内能量谷插静音;
#            有声段(≥0.5)不变,同 A0/同 DTW/同 30 段
#   护栏(只当尺): 总长 vs 8.52s;插静音段数/每段插入量打印
#   Twyman 预防针: B3 若插入处听感「断/突兀/底噪跳变」→ 先疑插入位(能量谷选错)或纯零静音底噪不匹配
#            (改进=A0 自有静音段循环填充,不用纯零)
#   止损: B3 仍抖 → 抖源不是 >2x 段而是 30 段拼接边界 → B4 细段/交叉淡化升级;
#         B3 断 → 插入位/静音素材改;B3 板眼不如 B2 → 静音插入位破坏板眼,回 B2+细段
# 运行:models/moss-mlx-venv/bin/python models/exp18_b3.py

import subprocess

import numpy as np

A0 = "outputs/exp16_A0_16bit.wav"
ORIG = "outputs/星爷_原版_第5-7行.wav"
OUT = "outputs/exp18_B3.wav"
SR_ALIGN = 16000
HOP = 0.025  # 包络帧移(秒)
NSEG = 30
FADE = int(44100 * 0.002)  # 拼接点 2ms ramp


def load_f32(path: str, sr: int) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-ar", str(sr), "-ac", "1", "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32)


def envelope(x: np.ndarray, hop_n: int) -> np.ndarray:
    n = len(x) // hop_n
    return np.sqrt(np.mean(x[: n * hop_n].reshape(n, hop_n) ** 2, axis=1))


def atempo_chain(rate: float) -> str:
    """变速率链式分解到 atempo 高质量区 [0.5,2.0](两级链等效下限 0.25)。"""
    parts = []
    while rate < 0.5:
        parts.append("atempo=0.5")
        rate /= 0.5
    while rate > 2.0:
        parts.append("atempo=2.0")
        rate /= 2.0
    parts.append(f"atempo={rate:.4f}")
    return ",".join(parts)


def dtw_map(env_a: np.ndarray, env_o: np.ndarray) -> np.ndarray:
    na, no = len(env_a), len(env_o)
    d = (env_a[:, None] - env_o[None, :]) ** 2
    D = np.full((na + 1, no + 1), np.inf)
    D[0, 0] = 0
    for i in range(na):
        row = d[i]
        for j in range(no):
            D[i + 1, j + 1] = row[j] + min(D[i, j], D[i + 1, j], D[i, j + 1])
    i, j = na, no
    path = []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        if D[i - 1, j - 1] <= D[i - 1, j] and D[i - 1, j - 1] <= D[i, j - 1]:
            i, j = i - 1, j - 1
        elif D[i - 1, j] <= D[i, j - 1]:
            i -= 1
        else:
            j -= 1
    path.reverse()
    map_a = np.zeros(no)
    counts = np.zeros(no)
    for i, j in path:
        map_a[j] += i
        counts[j] += 1
    map_a = np.where(counts > 0, map_a / np.maximum(counts, 1), np.nan)
    for j in range(no):
        if np.isnan(map_a[j]):
            map_a[j] = map_a[j - 1] if j > 0 else 0.0
    return np.convolve(map_a, np.ones(5) / 5, mode="same")


def main() -> None:
    hop_n = int(SR_ALIGN * HOP)
    env_a = envelope(load_f32(A0, SR_ALIGN), hop_n)
    env_o = envelope(load_f32(ORIG, SR_ALIGN), hop_n)
    env_a = env_a / (env_a.max() + 1e-9)
    env_o = env_o / (env_o.max() + 1e-9)
    print(f"A0 包络 {len(env_a)} 帧({len(env_a) * HOP:.2f}s),原版 {len(env_o)} 帧({len(env_o) * HOP:.2f}s)")

    mapping = dtw_map(env_a, env_o)  # 原版帧 → A0 帧
    edges_o = np.linspace(0, len(env_o) - 1, NSEG + 1)
    edges_a = np.interp(edges_o, np.arange(len(env_o)), mapping)  # A0 帧边界
    rates = np.clip(np.diff(edges_a) / np.diff(edges_o), 0.25, 2.0)  # B2:下限放开到 0.25(两级 atempo)
    print(f"分段变速率(atempo 参数): min={rates.min():.2f} max={rates.max():.2f} mean={rates.mean():.2f}")
    print("  " + " ".join(f"{r:.2f}" for r in rates))
    extreme = [(k, r) for k, r in enumerate(rates) if r > 1.8 or r < 0.5]
    if extreme:
        print(f"  ⚠️ 极端速率段: {extreme}(artifacts 风险区)")

    # 按 A0 时间轴切段:有声段(≥0.5)atempo 质量区;低速段(<0.5)atempo=0.5 拉满+能量谷插静音
    a0 = load_f32(A0, 44100)
    seg_bounds = np.round(edges_a * HOP * 44100).astype(int)
    seg_bounds[-1] = len(a0)
    SIL_RAMP = int(44100 * 0.01)  # 插入点两侧 10ms 淡出淡入
    out = []
    inserts = []
    for k in range(NSEG):
        s, e = seg_bounds[k], seg_bounds[k + 1]
        if e - s < 400:  # <10ms 段跳过
            continue
        seg = a0[s:e]

        def run_atempo(filt: str, data: np.ndarray) -> np.ndarray:
            r = subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", "44100", "-ac", "1", "-i", "-",
                 "-filter:a", filt, "-f", "f32le", "-"],
                input=data.astype(np.float32).tobytes(), capture_output=True, check=True,
            )
            return np.frombuffer(r.stdout, dtype=np.float32)

        if rates[k] >= 0.5:
            out.append(run_atempo(atempo_chain(rates[k]), seg))
            continue
        # B3: 拉满 2 倍后,段内最低能量点插静音补到目标时长
        stretched = run_atempo("atempo=0.5", seg)
        target = int(round(len(seg) / rates[k]))
        need = target - len(stretched)
        if need <= 0:
            out.append(stretched)
            continue
        win = 44100 // 20  # 50ms 能量窗
        n_win = len(seg) // win
        if n_win > 0:
            energies = np.sqrt(np.mean(seg[: n_win * win].reshape(n_win, win) ** 2, axis=1))
            insert_at = int((np.argmin(energies) + 0.5) * win * 2)  # 拉伸后(×2)的能量谷
            insert_at = min(max(insert_at, SIL_RAMP), max(len(stretched) - SIL_RAMP, SIL_RAMP))
        else:  # 短段(<50ms):静音贴尾
            insert_at = len(stretched)
        pre = stretched[:insert_at].copy()
        post = stretched[insert_at:].copy()
        r = min(SIL_RAMP, len(pre), len(post))
        if r > 0:
            pre[-r:] *= np.linspace(1, 0, r, dtype=np.float32)
            post[:r] *= np.linspace(0, 1, r, dtype=np.float32)
        out.append(np.concatenate([pre, np.zeros(need, dtype=np.float32), post]))
        inserts.append((k, need / 44100))

    # butt 拼接 + 2ms ramp 防咔哒
    total = sum(len(s) for s in out) - FADE * (len(out) - 1)
    result = np.zeros(total, dtype=np.float32)
    pos = 0
    ramp = np.linspace(1, 0, FADE, dtype=np.float32)
    for k, seg in enumerate(out):
        if k > 0:  # 段头淡入压在前段尾部之上
            seg = seg.copy()
            seg[:FADE] = seg[:FADE] * (1 - ramp) + result[pos - FADE:pos] * ramp
            pos -= FADE
        n = min(len(seg), total - pos)
        result[pos:pos + n] = seg[:n]
        pos += n
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", "44100", "-ac", "1", "-i", "-",
         "-c:a", "pcm_s16le", OUT],
        input=result.tobytes(), capture_output=True, check=True,
    )
    dur = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", OUT],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    print(f"插静音段: {[(k, f'{t:.2f}s') for k, t in inserts]}(共 {len(inserts)} 段)")
    print(f"B3 完成: {OUT} 总长 {dur}s(目标 ≈8.52s,含拼接淡化损失)")


if __name__ == "__main__":
    main()
