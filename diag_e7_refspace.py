# -*- coding: utf-8 -*-
"""E7 调研(9-12,只读不生成):「男声健康/女声中毒」因果变量拆解。
已知混淆结构:毒证据=n=1(d_shandong_f,longanhuan_v3 预设合成女声);健康=dvxmale 定制男×2
+longlaotie_v3 预设合成男(bb_16 已验)+zh_hk 真人+E6 真人女×2。
→ 「API 合成=毒」已被合成男声否掉;剩两假设:合成×高f0 交互 / longanhuan_v3 音色本身。
三路只读证据,把变量摆到同一张表上:
1. f0 中位(与 5A jsonl 同尺度 [-1,1],log[4.0,6.3] 归一)vs dev 分布
2. campplus 说话人嵌入到 5A dev 云的 kNN 余弦(音色 OOD 度)
3. speech token 序列统计(熵/重复率,合成音 token 层指纹)
用法: .venv/bin/python diag_e7_refspace.py
"""
import json
import random
import sys

import numpy as np
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi
import torchcrepe
import whisper
import onnxruntime

CKPT = 'checkpoints/Fun-CosyVoice3-0.5B'
FIXED_F0_MIN, FIXED_F0_MAX = 4.0, 6.3   # get_dsp.py 定死的归一界
DEV_JSONL = 'datasets/wordvoice-5a-zh/dev_cv2k.jsonl'
AUDIO_ROOT = 'datasets/wordvoice-5a-zh/'
E6_WAV = AUDIO_ROOT + 'dev/emilia_zh_0005246487.mp3'   # E6 真人女声(健康,PASS 1.3×)

# (标签, wav 路径, 实测判定) —— 判定=官方成品 gate2 实测口径
REFS = [
    ('d_shandong_f(毒源/longanhuan_v3预设合成女)', 'dialect_ref/d_shandong_f.wav', 'TOXIC 1.9-3.0×'),
    ('d_shandong_m(健康/dvxmale定制合成男)',       'dialect_ref/d_shandong_m.wav', 'OK 0.7-1.0×'),
    ('d_sichuan_m(健康/dvxmale定制合成男)',        'dialect_ref/d_sichuan_m.wav', 'OK'),
    ('d_dongbei_m(健康/longlaotie_v3预设合成男)',  'dialect_ref/d_dongbei_m.wav', 'OK bb_16'),
    ('zh_hk(健康/真人录音)',                        'dialect_ref/cantonese.wav', 'OK bb_14'),
    ('E6真人女声(健康/emilia)',                     E6_WAV, 'OK 1.3×'),
    ('d_yue_f(未测/longanhuan_v3)',                'dialect_ref/d_yue_f.wav', '未测'),
    ('d_yue_m(未测/longanyue_v3预设合成男)',       'dialect_ref/d_yue_m.wav', '未测'),
    ('d_shaanxi_m(未测/longshange_v3预设合成男)',  'dialect_ref/d_shaanxi_m.wav', '未测'),
]


def load_wav16(path):
    speech, sr = torchaudio.load(path)
    if speech.shape[0] > 1:
        speech = speech.mean(dim=0, keepdim=True)
    if sr != 16000:
        speech = torchaudio.functional.resample(speech, sr, 16000)
    return speech  # (1, T)


def f0med_normalized(path):
    """torchcrepe 帧级 f0 → log → 与 5A 同界归一 → 中位(与 dev jsonl 同尺度,近似复刻)。"""
    audio = load_wav16(path)[0]
    f0 = torchcrepe.predict(audio.unsqueeze(0), sample_rate=16000, fmin=50, fmax=500,
                            device='cpu', batch_size=512, pad=True)[0]
    f0 = f0[f0 > 0].numpy()
    if len(f0) == 0:
        return float('nan')
    logf0 = np.log(f0)
    v = (logf0 - FIXED_F0_MIN) / (FIXED_F0_MAX - FIXED_F0_MIN) * 2 - 1
    return float(np.median(v))


def main():
    # --- 0. dev 分布参照系(f0 来自 jsonl 原生数组;嵌入抽样 400 条) ---
    rows = [json.loads(l) for l in open(DEV_JSONL)]
    dev_f0med = np.array([sorted(r['f0'])[len(r['f0']) // 2] for r in rows])
    print(f'dev f0med(n={len(rows)}): p10={np.percentile(dev_f0med,10):.2f} '
          f'p50={np.percentile(dev_f0med,50):.2f} p90={np.percentile(dev_f0med,90):.2f} '
          f'max={dev_f0med.max():.2f}  (尺度 [-1,1];E6 真人女=0.86/0.89)')

    random.seed(20260912)
    dev_sample = random.sample(rows, 400)

    # --- 1. campplus 嵌入(kNN 余弦到 dev 云) ---
    camp = onnxruntime.InferenceSession(f'{CKPT}/campplus.onnx',
                                        providers=['CPUExecutionProvider'])
    camp_in = camp.get_inputs()[0].name

    def embed(path):
        feat = kaldi.fbank(load_wav16(path), num_mel_bins=80, dither=0, sample_frequency=16000)
        feat = feat - feat.mean(dim=0, keepdim=True)
        return camp.run(None, {camp_in: feat.unsqueeze(0).numpy()})[0].flatten()

    print('提 dev 云嵌入(400 条)...', flush=True)
    dev_emb = np.stack([embed(AUDIO_ROOT + r['audio_path']) for r in dev_sample])
    dev_emb = dev_emb / np.linalg.norm(dev_emb, axis=1, keepdims=True)

    # --- 2. speech token 统计(whisper mel + speech_tokenizer onnx) ---
    tok = onnxruntime.InferenceSession(f'{CKPT}/speech_tokenizer_v3.onnx',
                                       providers=['CPUExecutionProvider'])

    def token_stats(path):
        feat = whisper.log_mel_spectrogram(load_wav16(path), n_mels=128)
        t = tok.run(None, {tok.get_inputs()[0].name: feat.numpy(),
                           tok.get_inputs()[1].name: np.array([feat.shape[2]], dtype=np.int32)})[0].flatten()
        _, counts = np.unique(t, return_counts=True)
        p = counts / counts.sum()
        ent = float(-(p * np.log2(p)).sum())                      # unigram 熵(bit)
        rep = float(1 - len(np.unique(t)) / len(t))               # 重复 token 占比
        return len(t), ent, rep

    print(f'{"参考":44s} {"f0med":>6s} {"kNNmax":>7s} {"kNN5":>6s} {"ntok":>5s} {"熵":>5s} {"重复率":>6s}  判定')
    ref_emb = {}
    for label, wav, verdict in REFS:
        e = embed(wav)
        e = e / np.linalg.norm(e)
        ref_emb[label.split('(')[0]] = e
        sims = dev_emb @ e
        top = np.sort(sims)[-5:]
        n, ent, rep = token_stats(wav)
        f0m = f0med_normalized(wav)
        print(f'{label:44s} {f0m:6.2f} {sims.max():7.3f} {top.mean():6.3f} {n:5d} {ent:5.2f} {rep:6.3f}  {verdict}',
              flush=True)

    print('\n参考间余弦(同音色家族应≈1——验证「全部女声=同一合成说话人」):')
    for a, b in [('d_shandong_f', 'd_yue_f'), ('d_shandong_m', 'd_sichuan_m'),
                 ('d_shandong_m', 'd_dongbei_m'), ('d_shandong_f', 'd_shandong_m'),
                 ('d_shandong_f', 'E6真人女声')]:
        print(f'  {a} ↔ {b}: {float(ref_emb[a] @ ref_emb[b]):.3f}')


if __name__ == '__main__':
    sys.exit(main())
