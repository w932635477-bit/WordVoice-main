# 三测机器裁决(2026-09-02,用户放弃人耳裁决 J2/J3,改客观指标;J1 已用户终审判活):
#   J2 音色:CAM++ 说话人嵌入(checkpoints/Fun-CosyVoice3-0.5B/campplus.onnx,与 frontend.py 同口径)
#     cos(星爷12s ref, 生成版) 逐组比大小,WordVoice 得票 >=3/10 = 过线(预注册判据不变,裁决主体换 SIM)
#   J3 板眼:MMS-FA 强制对齐提取逐字时长,与山东数来宝 tpl_std 实测板眼模板比:
#     Pearson r(结构贴合)/ MAD(ms)/ onset 间隔 CV(等时性=板眼律动强度)
#     对象:WV free/ctrl × 行8/23 + MOSS e41_seg 同行对照(拼音方言,对齐质量存疑,标注)
# 运行:cd models/WordVoice-main && .venv/bin/python wv_verdict.py
import json
import sys
from pathlib import Path

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')

import numpy as np
import onnxruntime
import torch
import torchaudio
from torchaudio.compliance import kaldi
from torch.nn.functional import cosine_similarity

from get_timestamp_mmsfa import MMSFA_Aligner

ROOT = Path('/Users/weilei/DialVox Studio')
OUT = ROOT / 'outputs'

session = onnxruntime.InferenceSession(
    'checkpoints/Fun-CosyVoice3-0.5B/campplus.onnx',
    sess_options=onnxruntime.SessionOptions(),
    providers=['CPUExecutionProvider'],
)


def embed(path):
    wav, sr = torchaudio.load(str(path))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    feat = kaldi.fbank(wav, num_mel_bins=80, dither=0, sample_frequency=16000)
    feat = feat - feat.mean(dim=0, keepdim=True)
    emb = session.run(None, {session.get_inputs()[0].name: feat.unsqueeze(dim=0).numpy()})[0].flatten()
    return torch.tensor(emb, dtype=torch.float32)


def j2_verdict():
    ref = embed(ROOT / 'templates/星爷_12s参考_24k_mono.wav')
    ref_full = embed(ROOT / 'templates/星爷.wav')  # 全量 71s 对照(克隆源=12s,方向应一致)
    key = json.load(open(OUT / 'wv_j2_key.json'))
    votes = 0
    print('===== J2 音色 SIM 裁决(cos 越高越像星爷)=====')
    for k in range(1, 11):
        fx = OUT / f'wv_j2_blind_{k:02d}_X.wav'
        fy = OUT / f'wv_j2_blind_{k:02d}_Y.wav'
        ex, ey = embed(fx), embed(fy)
        cx, cy = cosine_similarity(ref, ex, dim=0).item(), cosine_similarity(ref, ey, dim=0).item()
        fx_full = cosine_similarity(ref_full, ex, dim=0).item()
        fy_full = cosine_similarity(ref_full, ey, dim=0).item()
        xv = key[f'pair_{k:02d}']['X'] == 'wordvoice'
        wv_cos = cx if xv else cy
        moss_cos = cy if xv else cx
        wv_cos_f = fx_full if xv else fy_full
        moss_cos_f = fy_full if xv else fx_full
        win = 'WV' if wv_cos > moss_cos else 'MOSS'
        votes += win == 'WV'
        agree = '(全量一致)' if (wv_cos_f > moss_cos_f) == (wv_cos > moss_cos) else '(全量反转!)'
        print(f'组{k:02d}: WV={wv_cos:.4f} MOSS={moss_cos:.4f} -> {win} {agree}')
    print(f'\nWordVoice 得票 {votes}/10 -> ' + ('过线(>=3)' if votes >= 3 else '未过线(<3)'))


def j3_verdict():
    aligner = MMSFA_Aligner(model_path='checkpoints/mms_fa')
    tpl = json.load(open(ROOT / 'templates/_intake/山东数来宝/tpl_std.json'))['std']
    b = [0]
    for ln in tpl['line_lens']:
        b.append(b[-1] + ln)

    def line_stats(r, wav, tag):
        han = ''.join(tpl['texts'][b[r]:b[r + 1]])
        words = aligner.infer(str(wav), ' '.join(han), 'zh')
        assert ''.join(w['word'] for w in words) == han, f"{tag} 对齐字数不符: {[w['word'] for w in words]}"
        durs = np.array([w['end'] - w['start'] for w in words])
        t_durs = np.array(tpl['durs'][b[r]:b[r + 1]])
        r_p = float(np.corrcoef(durs, t_durs)[0, 1])
        mad = float(np.mean(np.abs(durs - t_durs))) * 1000
        onsets = np.array([w['start'] for w in words])
        ioi = np.diff(onsets)
        cv = float(np.std(ioi) / np.mean(ioi))
        print(f'  {tag:22s} r={r_p:+.3f}  MAD={mad:5.0f}ms  逐字dur={np.round(durs, 2).tolist()}')
        print(f'  {"":22s} onset间隔CV={cv:.2f}  模板dur={np.round(t_durs, 2).tolist()}')
        return r_p, mad, cv

    print('===== J3 板眼贴合裁决(r=结构贴合,onset CV 越小越等时)=====')
    for r in [8, 23]:
        print(f'--- 行{r} ---')
        line_stats(r, OUT / 'wv_j3_L08_free.wav' if r == 8 else OUT / 'wv_j3_L23_free.wav', 'WV free')
        line_stats(r, OUT / 'wv_j3_L08_ctrl.wav' if r == 8 else OUT / 'wv_j3_L23_ctrl.wav', 'WV ctrl(板眼回灌)')
        line_stats(r, OUT / f'e41_seg_{r:02d}.wav', 'MOSS(拼音,对齐存疑)')


if __name__ == '__main__':
    j2_verdict()
    print()
    j3_verdict()
