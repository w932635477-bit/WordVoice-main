# 实验 #18 B2(2026-08-29):B1 破 clamp 版——放开 0.5 下限到 0.25(两级 atempo 链),补齐 B1 欠的 ~0.8s
# 预注册(跑前写死,trustworthy-experiments 框架):
#   H1: B2 总长≈8.52s,板眼比 B1 更像原版,自然度不比 B1 差
#   OEC: 盲听 B1 vs B2 两问:①板眼更像原版?②自然度更好还是更差?
#   唯一变量: clamp 下限(0.5→0.25,atempo 链式分解);其余同 B1(同 A0 输入/同 DTW/同 30 段)
#   护栏(只当尺): 总长 vs 8.52s;>2x 慢放段数与最大拉伸倍数打印
#   Twyman 预防针: B2 若崩(拖长处抖/鬼畜)→ 先疑 >2x 区 atempo 串接 artifacts,退路=低能量段改插静音(零 artifacts)
#   止损: B2 自然度比 B1 差 → 回退 B1 形态(已双过,B 路不翻盘),0.8s 差距留给静音插入版 B3
# 方法: 同 B1,仅变速实现改两级链:atempo=0.5,atempo=0.5,atempo=r(等效 0.25 下限)
# 运行:models/moss-mlx-venv/bin/python models/exp18_b2.py

import subprocess

import numpy as np

A0 = "outputs/exp16_A0_16bit.wav"
ORIG = "outputs/星爷_原版_第5-7行.wav"
OUT = "outputs/exp18_B2.wav"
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

    # 按 A0 时间轴切段,逐段 atempo
    a0 = load_f32(A0, 44100)
    seg_bounds = np.round(edges_a * HOP * 44100).astype(int)
    seg_bounds[-1] = len(a0)
    out = []
    for k in range(NSEG):
        s, e = seg_bounds[k], seg_bounds[k + 1]
        if e - s < 400:  # <10ms 段跳过
            continue
        seg = a0[s:e]
        seg_out = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", "44100", "-ac", "1", "-i", "-",
             "-filter:a", atempo_chain(rates[k]), "-f", "f32le", "-"],
            input=seg.astype(np.float32).tobytes(), capture_output=True, check=True,
        )
        out.append(np.frombuffer(seg_out.stdout, dtype=np.float32))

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
    print(f"B2 完成: {OUT} 总长 {dur}s(目标 ≈8.52s,含拼接淡化损失)")


if __name__ == "__main__":
    main()
