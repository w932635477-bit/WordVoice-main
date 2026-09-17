# -*- coding: utf-8 -*-
"""E9 调研(9-12,用户质疑「CV3 参数体系未查验」):CV3 指令通路在 WordVoice 引擎上的存活性。
官方锚(CosyVoice/README.md):Fun-CosyVoice3 支持 18+ 中国方言(含 Shandong)+
instruct(languages/dialects/emotions/speed/volume);但 wordvoice_llm_zh.pt 训练数据 5A 无 instruct 标签。
代码层:WordVoice(CosyVoice2) 继承 inference_zero_shot/inference_instruct2(方法在,能力存疑→实测)。
三格(同文本 bb_01 同 seed,读数=alive/dur,产物人耳):
T1 wv官方llm + inference_zero_shot   —— CV3 基座零样本通路(无字级条件)存活否
T2 wv官方llm + inference_instruct2  —— CV3 方言指令通路存活否
T3 CV3原版llm + inference_instruct2 —— CV3 官方方言指令能力对照(预期活)
坑:T3 必须配 Fun 自带 cosyvoice3.yaml(293 键,无字级头);配 wordvoice.yaml 会让字级头随机(BB04 方法论坑)。
用法: .venv/bin/python diag_e9_cv3path.py
"""
import sys

import torch
import torchaudio

sys.path.append('CosyVoice/third_party/Matcha-TTS')
sys.path.append('CosyVoice')
sys.path.append('xxh_tools')
import gen_probe2 as G  # noqa: E402
from cosyvoice.cli.cosyvoice import WordVoice  # noqa: E402

FUN = 'checkpoints/Fun-CosyVoice3-0.5B'
WV = 'checkpoints/WordVoice-base-0.5B'
TEXT = '竹板这么一打呀,别的咱不夸,夸一夸山东大葱顶呱呱。'   # bb_01 known-good
INSTRUCT = '请用地道的山东话说,口音要浓。'
PROMPT_WAV = 'dialect_ref/d_shandong_m.wav'   # 健康男声参考
PROMPT_TEXT = '今儿个天气真好,咱去菜市场,买苹果跟梨,再顺便逛逛书店。'
SEED = 20260912


def run(tag, model, prompt_text):
    """直调 frontend 内核(= inference_zero_shot / inference_instruct2 的内核,
    绕开 CV1 外壳 bug:text_normalize(split=False) 返回 [text] 列表直传 tokenizer 必崩,
    佐证官方从未跑过该通路)。prompt_text=转写(T1/零样本)或指令文本(T2/T3=instruct2 语义)。"""
    tts = model.frontend.text_normalize(TEXT, split=False)[0]
    ptext = model.frontend.text_normalize(prompt_text, split=False)[0]
    mi = model.frontend.frontend_zero_shot(tts, ptext, PROMPT_WAV, model.sample_rate, '')
    torch.manual_seed(SEED)
    speech = None
    for out in model.model.tts(**mi, stream=False):
        speech = out['tts_speech']
    ok, dur, rms, peak = G.alive_check(speech, model.sample_rate)
    torchaudio.save(f'probe_out/diag_e9_{tag}.wav', speech, model.sample_rate)
    print(f'{tag}: dur={dur:.1f}s rms={rms:.4f} peak={peak:.3f} alive={ok}'
          f' -> probe_out/diag_e9_{tag}.wav', flush=True)


if __name__ == '__main__':
    # T1/T2: WordVoice 官方成品(与日常推理同配置:Fun 目录 + wv llm/fm + wordvoice.yaml)
    wv = WordVoice(model_dir=FUN, llm_path=f'{WV}/wordvoice_llm_zh.pt',
                   flow_path=G.FM_PATH, hyper_yaml_path=G.YAML_PATH)
    run('T1_wv_zeroshot', wv, PROMPT_TEXT)
    run('T2_wv_instruct2', wv, INSTRUCT)
    del wv

    # T3: CV3 原版引擎对照(Fun llm+flow+Fun yaml)
    cv3 = WordVoice(model_dir=FUN, llm_path=f'{FUN}/llm.pt',
                    flow_path=f'{FUN}/flow.pt', hyper_yaml_path=f'{FUN}/cosyvoice3.yaml')
    run('T3_cv3_instruct2', cv3, INSTRUCT)
