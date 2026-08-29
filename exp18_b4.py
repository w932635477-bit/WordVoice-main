# 实验 #18 B4(2026-08-29):B2 换引擎版——atempo 链 → rubberband R3(fine),专攻 0.8s 行末拖长的「抖」
# 预注册(跑前写死,trustworthy-experiments 框架):
#   背景: B2 板眼更近(0.8s 补齐)但「有点抖」——atempo 链 >2x 区 artifacts;B3 插静音断/哑尾未救回
#   H1: B4 板眼≈B2(0.8s 保留补齐),抖消除(自然度≥B1)
#   OEC: 三方盲听(B1/B2/B4 打乱)两问:①板眼最像原版?②自然度最好?
#   唯一变量: 变速引擎——ffmpeg atempo 链 → rubberband 4.0.0 R3 引擎(--fine);clamp 同 B2(0.25),同 A0/同 DTW/同 30 段
#   护栏(只当尺): 总长 vs 8.52s;<0.5 段数(即 rubberband -t>2 的段)打印
#   Twyman 预防针: B4 若也抖/糊(smr 含糊/相位感怪)→ 有声拖长本质难,退路=循环填充或接受 B1;
#            若抖消除但板眼不如 B2 → R3 引擎平滑过度吃掉节奏棱角
#   止损: B4 自然度/板眼均不如 B1 → B1 终局定型,转管线化(71s 全篇)
# 方法: 同 B2 管线;每段 ffmpeg 写临时 wav → rubberband -t 1/rate -3 → 读回(文件 IO,非管道)
# 运行:models/moss-mlx-venv/bin/python models/exp18_b4.py

import os
import subprocess
import tempfile

import numpy as np

A0 = "outputs/exp16_A0_16bit.wav"
ORIG = "outputs/星爷_原版_第5-7行.wav"
OUT = "outputs/exp18_B4.wav"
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


def run_rubberband(rate: float, data: np.ndarray, tmpdir: str, k: int) -> np.ndarray:
    """rubberband 文件 IO:段写临时 wav → -t 1/rate -3(R3 fine)→ 读回 f32。"""
    src = os.path.join(tmpdir, f"seg{k}.wav")
    dst = os.path.join(tmpdir, f"seg{k}_out.wav")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", "44100", "-ac", "1", "-i", "-",
         "-c:a", "pcm_s16le", src],
        input=data.astype(np.float32).tobytes(), capture_output=True, check=True,
    )
    subprocess.run(
        ["rubberband", "-3", "-t", f"{1.0 / rate:.4f}", src, dst],
        capture_output=True, check=True,
    )
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", dst, "-ar", "44100", "-ac", "1", "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32)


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
    rates = np.clip(np.diff(edges_a) / np.diff(edges_o), 0.25, 2.0)  # 同 B2 下限 0.25
    print(f"分段变速率(atempo 语义): min={rates.min():.2f} max={rates.max():.2f} mean={rates.mean():.2f}")
    print("  " + " ".join(f"{r:.2f}" for r in rates))
    slow = [(k, r) for k, r in enumerate(rates) if r < 0.5]  # rubberband -t > 2 的段
    if slow:
        print(f"  ⚠️ 慢放段(-t>2,B2 抖源区,rubberband 主场): {slow}")

    # 按 A0 时间轴切段,逐段 rubberband R3
    a0 = load_f32(A0, 44100)
    seg_bounds = np.round(edges_a * HOP * 44100).astype(int)
    seg_bounds[-1] = len(a0)
    out = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for k in range(NSEG):
            s, e = seg_bounds[k], seg_bounds[k + 1]
            if e - s < 400:  # <10ms 段跳过
                continue
            out.append(run_rubberband(rates[k], a0[s:e], tmpdir, k))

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
    print(f"B4 完成: {OUT} 总长 {dur}s(目标 ≈8.52s,含拼接淡化损失)")


if __name__ == "__main__":
    main()
