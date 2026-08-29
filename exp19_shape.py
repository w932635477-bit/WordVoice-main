# 实验 #19(2026-08-29):全篇管线化第二步——逐组 B1 塑形 + 组间拼接,产出全篇 71s 级板眼贴脸音频
# 预注册(跑前写死,trustworthy-experiments 框架):
#   H1: 全篇管线产物板眼贴脸度显著优于裸 A0 拼接,自然度不崩;质量与已验证的第 5-7 行段(B1)同级不漂移
#   OEC: 盲听全篇产物 vs 原版星爷.wav 两问:①全篇板眼贴不贴脸(整体节奏像不像)?②自然度?
#        第三问(对照):第 5-7 行位置的质量与单独 B1 相比有没有掉(组间衔接/漂移)
#   唯一变量: 已验证 B1 塑形从 3 行段外推到 11 组全篇(组1=行5-7 直接复用 exp16_A0 塑形结果链路);
#            逐组独立 DTW(组间不传染),同 30 段/clamp 0.5/atempo/2ms ramp
#   组间衔接: butt 直拼(组边界=A0 自决尾部+下组自然头部);原版参照=tpl_std 字级时间切组段(前 0.10s 后 0.15s 余量)
#   护栏(只当尺): 全篇总长 vs 原版覆盖段(12.34→70.52≈58.2s+组间);各组变速率 mean(应与 B1 的 0.81 同量级)
#   Twyman 预防针: ①某组板眼明显跑偏 → 先疑该组 A0 生成质量(漏/多字),非塑形逻辑——对照该组 A0 裸听;
#            ②组间听感赶/突兀 → 组间按原版组间 gap 插静音(停顿处纯零+2ms ramp 可接受,与 B3 段内有声拖长不同)
#   止损: 全篇板眼/自然度崩(比裸 A0 拼接还差)→ 管线化暂停,V1 demo 定案在 5-7 行段形态
# 运行:models/moss-mlx-venv/bin/python models/exp19_shape.py(需先跑 exp19_gen.py)

import json
import subprocess

import numpy as np

A0_G1 = "outputs/exp16_A0_16bit.wav"  # 组1=行5-7,复用已验证 A0
A0_GK = "outputs/exp19_A0_g{k}.wav"  # 组2-11
ORIG_FULL = "templates/星爷.wav"
TPL = "templates/星爷_tpl_std.json"
OUT = "outputs/exp19_full.wav"
PAD_PRE, PAD_POST = 0.10, 0.15  # 原版组段前后余量(与 5-7 行 8.52s 参照同量级)
SR_ALIGN = 16000
HOP = 0.025
NSEG = 30
FADE = int(44100 * 0.002)


def load_f32(path: str, sr: int) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-ar", str(sr), "-ac", "1", "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32)


def load_slice_f32(path: str, t0: float, t1: float, sr: int) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-to", f"{t1:.3f}", "-i", path,
         "-ar", str(sr), "-ac", "1", "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32)


def envelope(x: np.ndarray, hop_n: int) -> np.ndarray:
    n = len(x) // hop_n
    return np.sqrt(np.mean(x[: n * hop_n].reshape(n, hop_n) ** 2, axis=1))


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
    std = json.load(open(TPL))["std"]
    onsets, ends, lens = std["onsets"], std["ends"], std["line_lens"]
    # 行 → 字索引;分组:组1=行5-7,组2-11=行8-37 每 3 行
    line_start = np.cumsum([0] + lens[:-1])
    groups = [(4, 6)] + [(s, s + 2) for s in range(7, 37, 3)]  # 0 基行号
    print(f"{len(groups)} 组: {['行%d-%d' % (a + 1, b + 1) for a, b in groups]}")

    hop_n = int(SR_ALIGN * HOP)
    shaped = []
    for gi, (la, lb) in enumerate(groups):
        i0, i1 = line_start[la], line_start[lb] + lens[lb]
        t0, t1 = onsets[i0] - PAD_PRE, ends[i1 - 1] + PAD_POST
        a0_path = A0_G1 if gi == 0 else A0_GK.format(k=gi + 1)
        a0 = load_f32(a0_path, 44100)
        env_a = envelope(load_f32(a0_path, SR_ALIGN), hop_n)
        env_o = envelope(load_slice_f32(ORIG_FULL, t0, t1, SR_ALIGN), hop_n)
        env_a = env_a / (env_a.max() + 1e-9)
        env_o = env_o / (env_o.max() + 1e-9)

        mapping = dtw_map(env_a, env_o)
        edges_o = np.linspace(0, len(env_o) - 1, NSEG + 1)
        edges_a = np.interp(edges_o, np.arange(len(env_o)), mapping)
        rates = np.clip(np.diff(edges_a) / np.diff(edges_o), 0.5, 2.0)

        seg_bounds = np.round(edges_a * HOP * 44100).astype(int)
        seg_bounds[-1] = len(a0)
        out = []
        for k in range(NSEG):
            s, e = seg_bounds[k], seg_bounds[k + 1]
            if e - s < 400:
                continue
            r = subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", "44100", "-ac", "1", "-i", "-",
                 "-filter:a", f"atempo={rates[k]:.4f}", "-f", "f32le", "-"],
                input=a0[s:e].astype(np.float32).tobytes(), capture_output=True, check=True,
            )
            out.append(np.frombuffer(r.stdout, dtype=np.float32))

        total = sum(len(s) for s in out) - FADE * (len(out) - 1)
        result = np.zeros(total, dtype=np.float32)
        pos = 0
        ramp = np.linspace(1, 0, FADE, dtype=np.float32)
        for k, seg in enumerate(out):
            if k > 0:
                seg = seg.copy()
                seg[:FADE] = seg[:FADE] * (1 - ramp) + result[pos - FADE:pos] * ramp
                pos -= FADE
            n = min(len(seg), total - pos)
            result[pos:pos + n] = seg[:n]
            pos += n
        shaped.append(result)
        print(f"组{gi + 1}(行{la + 1}-{lb + 1}): A0 {len(a0)/44100:.2f}s → 塑形 {len(result)/44100:.2f}s"
              f"(原版段 {t1 - t0:.2f}s),rate mean {rates.mean():.2f} min {rates.min():.2f} max {rates.max():.2f}")

    # 组间 butt 直拼(同 2ms ramp)
    total = sum(len(s) for s in shaped) - FADE * (len(shaped) - 1)
    full = np.zeros(total, dtype=np.float32)
    pos = 0
    ramp = np.linspace(1, 0, FADE, dtype=np.float32)
    for k, seg in enumerate(shaped):
        if k > 0:
            seg = seg.copy()
            seg[:FADE] = seg[:FADE] * (1 - ramp) + full[pos - FADE:pos] * ramp
            pos -= FADE
        n = min(len(seg), total - pos)
        full[pos:pos + n] = seg[:n]
        pos += n
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", "44100", "-ac", "1", "-i", "-",
         "-c:a", "pcm_s16le", OUT],
        input=full.tobytes(), capture_output=True, check=True,
    )
    dur = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", OUT],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    print(f"全篇完成: {OUT} 总长 {dur}s(原版覆盖段 12.34→70.52 ≈ 58.2s,组间直拼)")


if __name__ == "__main__":
    main()
