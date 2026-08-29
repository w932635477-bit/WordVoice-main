# 定位 24k 参考在 48k 原版中的起始点(互相关),供 M0-R 截原生 48k 参考
# 运行:models/moss-mlx-venv/bin/python models/exp17_locate_ref.py
import subprocess

import numpy as np


def load_mono(path: str, sr: int) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-ar", str(sr), "-ac", "1", "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32)


REF = "templates/星爷_12s参考_24k_mono.wav"
FULL = "templates/星爷.wav"
SR = 24000  # 降到 24k 做相关,两边同带宽

ref = load_mono(REF, SR)
full = load_mono(FULL, SR)
# 归一化
ref = (ref - ref.mean()) / (ref.std() + 1e-9)
# 滑窗互相关(FFT 法)
n, m = len(full), len(ref)
size = 1 << (n + m - 1).bit_length()
corr = np.fft.irfft(np.fft.rfft(full, size) * np.conj(np.fft.rfft(ref, size)), size)
corr = corr[: n - m + 1]
best = int(np.argmax(corr))
print(f"参考时长 {m / SR:.2f}s,原版时长 {n / SR:.2f}s")
print(f"最佳起点 {best / SR:.3f}s(相关峰 {corr[best] / m:.4f})")
