#!/usr/bin/env python3
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import torch
import json
from tqdm import tqdm
import onnxruntime
import numpy as np
import torchaudio
import soundfile as sf
import whisper


def load_audio(path):
    # 云机坑:torch 2.8+cu128 的 from_numpy 对 numpy 1.26 ABI 协商失败(torchaudio.load 内部走它)
    # 换 soundfile 直读 + as_tensor(拷贝桥),输出与 torchaudio.load 同语义 (C,T) float32
    data, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    audio = torch.as_tensor(data)
    if audio.dim() == 1:
        audio = audio.unsqueeze(0)
    else:
        audio = audio.t()
    return audio, sample_rate


def single_job(utt):
    audio, sample_rate = load_audio(utt2wav[utt])
    if sample_rate != 16000:
        audio = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(audio)
    # Convert audio to mono
    if audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)
    if audio.shape[1] / 16000 > 30:
        logging.warning('do not support extract speech token for audio longer than 30s')
        speech_token = []
    else:
        feat = whisper.log_mel_spectrogram(audio, n_mels=128)
        speech_token = ort_session.run(None, {ort_session.get_inputs()[0].name: feat.detach().cpu().numpy(),
                                              ort_session.get_inputs()[1].name: np.array([feat.shape[2]], dtype=np.int32)})[0].flatten().tolist()
    return utt, speech_token


def main(args):
    all_task = [executor.submit(single_job, utt) for utt in utt2wav.keys()]
    utt2speech_token = {}
    for future in tqdm(as_completed(all_task)):
        utt, speech_token = future.result()
        utt2speech_token[utt] = speech_token
    torch.save(utt2speech_token, '{}/utt2speech_token.pt'.format(args.dir))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str)
    parser.add_argument("--onnx_path", type=str)
    parser.add_argument("--num_thread", type=int, default=8)
    args = parser.parse_args()

    with open('{}/wav.json'.format(args.dir)) as f:
        utt2wav = json.load(f)

    option = onnxruntime.SessionOptions()
    option.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    option.intra_op_num_threads = 1
    # GPU 机器走 CUDA,无 CUDA 的机器(如 Mac,数据冒烟)自动落 CPU
    if "CUDAExecutionProvider" in onnxruntime.get_available_providers():
        providers = [
            (
                "CUDAExecutionProvider",
                {"cudnn_conv_algo_search": "HEURISTIC"},
            )
        ]
    else:
        providers = ["CPUExecutionProvider"]
    ort_session = onnxruntime.InferenceSession(args.onnx_path, sess_options=option, providers=providers)
    executor = ThreadPoolExecutor(max_workers=args.num_thread)

    main(args)
