# -*- coding: utf-8 -*-
"""无换色管线(2026-09-09 定案:删 Seed-VC):近似声音 × 方言读音 × 模板板眼。

用法:
  python voice_clone.py <template.wav> <text.txt> <dialect_id> [选项]
  dialect_id 传方言组(如 d_shandong;带 _f/_m 后缀自动归组),A 步自动选声。
  --from A --to F 步骤区间(默认 A 到 F 全链);--force 忽略缓存重跑

六步(产品灵魂=板眼准确率,重点工序 D):
  A 选声:模板音色分析 → registry 同方言组男女条目里选最近似 CV3 声音
    (WeSpeaker 余弦,男声模板落男声)。2026-09-09 删 Seed-VC 换色的替代:
    换色曾贡献最大单点损耗(错字率 +5.5pp)+全链最慢工序(MPS 每段 3 分钟、
    F0 闭环最多三轮)+缓存错源事故源;近似声音直出方言省掉整道工序,且
    方言味更正(换色模型在普通话数据上训练,换色会抹平方言韵味)。已知代价:
    音色不再是模板本人(timbre 0.67→~0.4,产品定位=方言翻唱,近似即可)。
  B 字级标注:MMSFA 对齐模板 → tpl_words.json(板眼轴;文本须与音频严格配套)
  C 方言生成+自愈:CV3 选中声音分句→裁边+响度归一+可控段间静音拼接;句级
    speech_rate 校正闭环(节奏控制前移生成端,CV3 同参数确定性输出,rate 是
    唯一节奏杠杆,重掷=换 rate,保留=省 API);停顿结构注入(2026-09-10):
    句界拼接静音逐处=模板间隙,句内模板真气口处注 <break>(SSML 与 speech_rate
    参数并存,冒烟实测;过冲不标定,D 步间隙因子精修)
  D 板眼移植(核心工序):Signalsmith 流式时变拉伸@44.1k 字级锁模板(自写薄绑定
    ss_stretch,2026-09-10 替换 PSOLA——分段常数因子相邻比>1.5× 共 52 处=顿感、
    高倍拉伸颗粒感=沙沙;段表驱动逐段 process 段间状态连续,台阶变斜坡;字段因子
    =暴力界 0.67~2.5,板眼贴合优先)+ 气口移植(非真气口间隙音频域删样本;真气口
    保模板间隙)+ 能量包络移植。字级板眼贴合度落盘 beat_dev.json(相邻字终点间隔与模板
    同间隔的偏差,差分口径,F 闸门消费)——执行位置在源轴上精确可算(控制误差,
    无测量噪声;绝对位置口径会把赤字分摊的设计停顿记成累计假偏差,已废弃)。
  E 发飘修复:门控 OU 微移,闭环校准 σ 至模板 jitter 75%。包络跟随激励器已删
    (2026-09-09 消融+人耳裁决:tanh 饱和×butter 2-8k 撒回人声=2-4k 能量×3.1
    沙毛刺,e_exc 单变量复现 final 全部增量;模板 HF 0.021 本身被竹板伴奏污染,
    闭环追的是不可达假目标)
  F 质检闸门:voice_qc 规则+机判面板+板眼贴合闸门;PASS 出厂,FAIL 拒出厂
    +报告落盘(SaaS 接口读 json)

已废(2026-09-09 用户裁决):Seed-VC 换色步骤整体删除——「避开训练/重计算,
组合现成能力」回归项目初衷。历史教训保留:块式 rubberband 板眼在换色前=vocoder
重建抹掉精细时长结构;能量峰窗无 F0 条件会选错音区(v1 事故)。
"""
import json
import os
import re
import shutil
import sys

import librosa
import numpy as np
import parselmouth
import soundfile as sf
from parselmouth.praat import call
from scipy.interpolate import CubicSpline
from scipy.signal import lfilter, medfilt

from dialect_pipeline import GAIN_RANGE, synth_api

SR44 = 44100          # 板眼/修复链(PSOLA 工作率)
SR24 = 24000          # CV3 API / MMSFA / F0 测量
BASE = os.path.dirname(os.path.abspath(__file__))
XXH = os.path.join(BASE, 'xxh_tools')
sys.path.insert(0, os.path.join(BASE, 'ss_stretch'))
import ss_stretch  # Signalsmith 流式时变拉伸薄绑定(D 步执行层,ss_stretch/build.sh 重建)
F0_SEX_ST = 6.0       # A 步性别护栏:选中声音与模板 F0 差>6st 报警(选错声=bug)
SIGMA_D, TAU = 92e-6, 5e-3  # E 步微移(星爷用例标定;激励器已删 2026-09-09)
SEG_GAP = 0.12         # C 步拼接段间静音(可控,替代 CV3 随机首尾静音)
TRIM_PAD = 0.08        # C 步裁边保留垫
C_TRIES = 4            # C 步节奏自愈重掷轮数
WARP_LO, WARP_HI = 0.67, 1.5   # 字级时长因子暴力界(与 voice_qc.warp_violence 同尺)
WARP_GATE = 0.32       # 暴力段占比闸门(已批27.3%/崩坏37.7%)
# D 步 PSOLA 字因子界=暴力界 WARP_LO~WARP_HI(2026-09-09 星爷实测定案:±15% 限幅下
# 46% 字被钳、连唱长句(290字仅11真气口)逐字累积,板眼贴合中位 787ms 爆表——用户
# 裁决板眼=产品灵魂,音质换板眼;回旧链暴力界,音质由 E 步修复+F 闸门把关)
E_FACTOR_LO, E_FACTOR_HI = WARP_LO, WARP_HI
# 拉方向单侧放宽 2.5(2026-09-10 0910f 诊断定案):拖腔处字间点只留 FLOW_SEAM,
# 模板拖腔时值整段压给下一字去「唱」(71/291 段 raw>1.5,其中 2.0~2.5 共 20 段),
# 1.5 上界把字掐在半途=落拍早、板眼漂移;唱腔里拉长=拖腔听感方向本就对,
# PSOLA 拉向质量远好于压向(压碎才是 CER 崩点)。压向 0.67 不动。执行界与
# F 闸门暴力界(标注域)解耦:F 量生成端字长分布,此处是执行端真实因子
E_FACTOR_HI = 2.5
BEAT_OVER_MS = 150     # D 步板眼贴合:字终点偏差超标线(F 闸门同尺)
GAP_SPREAD_CAP = 0.15  # D 步赤字分摊单处上限:集中拉长听感突兀,溢出顺延后续气口
GAP_KEEP = 0.3         # D 步真气口判定容差(距模板真气口中心)
FLOW_SEAM = 0.05       # 非人声停顿处(拖腔/贴字)目标间隙:流过不留气口(2026-09-10)
GAP_SEARCH = 0.040     # D 步删气口切口精修:能量最小值搜索半径(mer.vin 三步法)
GAP_XFADE = 0.005      # D 步删气口拼接 crossfade 时长(接缝软过渡消新 click)
STEPS = 'ABCDEF'


def f0_med(path: str) -> float:
    y, _ = librosa.load(path, sr=SR24)
    snd = parselmouth.Sound(y.astype(np.float64), SR24)
    return call(call(snd, 'To Pitch', 0.01, 75, 500), 'Get mean', 0, 0, 'Hertz')


def step_a(template_wav: str, tpl_y: np.ndarray, dialect_id: str, cache: str) -> None:
    """选声:registry 同方言组(_f/_m 归组)带 api 候选里,WeSpeaker 余弦选最近似
    CV3 声音(男声模板落男声——余弦对性别敏感)。F0 差>6st 打警钟(选反=bug 人工复核)。
    落 voice_pick.json(voice_id/余弦/api);选中种子 wav 复制为 cache/ref.wav
    (面板音色基准沿用该路径,基准含义=选中近似声而非模板本人)。"""
    import voice_qc
    with open(os.path.join(BASE, 'dialect_ref', 'registry.json')) as f:
        reg = json.load(f)
    group = re.sub(r'_(f|m)$', '', dialect_id)
    cands = [(k, v) for k, v in reg.items()
             if re.sub(r'_(f|m)$', '', k) == group and v.get('api')]
    if not cands:
        sys.exit(f'[A] {dialect_id} 无可用声音:registry 里 {group}_f / {group}_m 均缺 api')
    snd = parselmouth.Sound(tpl_y.astype(np.float64), SR44)
    f0_tpl = call(call(snd, 'To Pitch', 0.01, 75, 500), 'Get mean', 0, 0, 'Hertz')
    scored = []
    for k, v in cands:
        wav = v['wav'] if os.path.isabs(v['wav']) else os.path.join(BASE, v['wav'])
        cos = voice_qc.timbre_cos(template_wav, wav)
        f0_c = f0_med(wav)
        scored.append((cos, k, v))
        print(f"[A] 候选 {v['label']}:音色余弦 {cos:.3f} F0 {f0_c:.0f}Hz(模板 {f0_tpl:.0f}Hz)")
    cos, voice_id, v = max(scored)
    wav = v['wav'] if os.path.isabs(v['wav']) else os.path.join(BASE, v['wav'])
    f0_c = f0_med(wav)
    if abs(12 * np.log2(f0_c / f0_tpl)) > F0_SEX_ST:
        print(f"[A] ⚠️ 选中声音与模板音区差 {12 * np.log2(f0_c / f0_tpl):+.1f}st 超 {F0_SEX_ST}st 护栏"
              f"——疑似选反性别,请人工复核 voice_pick.json")
    shutil.copyfile(wav, os.path.join(cache, 'ref.wav'))
    with open(os.path.join(cache, 'voice_pick.json'), 'w') as f:
        json.dump({'voice_id': voice_id, 'label': v['label'], 'cos': cos,
                   'f0_tpl': f0_tpl, 'f0_pick': f0_c, 'api': v['api']},
                  f, ensure_ascii=False, indent=1)
    print(f"[A] 选定 {v['label']}({voice_id},余弦 {cos:.3f})→ voice_pick.json;种子 → ref.wav")


def step_b(wav_path: str, text: str, cache: str, tag: str) -> list:
    """MMSFA 字级对齐 → [{word,start,end}]。音频文本必须严格配套(尾部死静音会致字漂移)。"""
    sys.path.insert(0, XXH)
    from get_timestamp_mmsfa import MMSFA_Aligner
    aligner = MMSFA_Aligner(model_path=os.path.join(BASE, 'checkpoints', 'mms_fa'), device='cpu')
    words = aligner.infer(wav_path, ' '.join(text.replace('\n', '')), lan='zh')
    path = os.path.join(cache, f'{tag}_words.json')
    with open(path, 'w') as f:
        json.dump(words, f, ensure_ascii=False, indent=1)
    print(f"[B] {tag}: {len(words)} 字 → {path}")
    return words


def _trim_edges(y: np.ndarray, thresh_db: float = -42.0) -> np.ndarray:
    """裁段首尾静音(留 TRIM_PAD)+ 首尾 10ms 余弦 ramp:CV3 每段自带随机首尾静音,
    裸拼=人造断口;裁边后硬切瞬态(click)会压 DNSMOS,ramp 消除(实测 2.35→回升)。"""
    hop = int(0.025 * SR24)
    rms = librosa.feature.rms(y=y, frame_length=int(0.05 * SR24), hop_length=hop)[0]
    idx = np.where(20 * np.log10(rms + 1e-9) > thresh_db)[0]
    if len(idx) == 0:
        return y
    a = max(0, int(idx[0] * hop - TRIM_PAD * SR24))
    b = min(len(y), int((idx[-1] + 1) * hop + TRIM_PAD * SR24))
    z = y[a:b].copy()
    r = min(int(0.01 * SR24), len(z) // 4)  # 10ms 余弦半窗,短段自适应
    if r > 0:
        w = 0.5 - 0.5 * np.cos(np.pi * np.arange(r) / r)
        z[:r] *= w
        z[-r:] *= w[::-1]
    return z


def _rms_norm(pieces: list) -> list:
    """段间响度归一(每段 RMS 对齐全段中位):CV3 逐段响度随机,裸拼=忽大忽小。"""
    rms = [float(np.sqrt(np.mean(p ** 2)) + 1e-9) for p in pieces]
    med = float(np.median(rms))
    return [p * (med / r) for p, r in zip(pieces, rms)]


def _word_warp(gen_words: list, tpl_words: list) -> float:
    """字级时长因子出界占比(<WARP_LO 或 >WARP_HI):与模板板眼的节奏贴合度,
    C 步自愈与 F 步闸门同尺(voice_qc.warp_violence)。"""
    facs = np.array([(t['end'] - t['start']) / max(g['end'] - g['start'], 1e-3)
                     for g, t in zip(gen_words, tpl_words)])
    return float(((facs < WARP_LO) | (facs > WARP_HI)).mean())


def _voice_pause_centers(tpl_y: np.ndarray) -> list:
    """模板人声真停顿中心(HPSS 谐波轨 -42dB ≥80ms)。竹板伴奏模板里人声停顿常被
    竹板填充,原始轨静音检测(_breath_centers)看不见;谐波轨滤掉打击瞬态后同尺
    检测=人声停顿全集(真静音+竹板填充)。星爷实测 34 段,覆盖 29 处标注间隙/8.0s,
    大间隙全部命中(标注间隙≠人声停顿:拖腔/贴字处 190 处/20.3s 里有声,全留静音
    =把假气口从 42 处换成 36 处)。C 步停顿注入/D 步空当锁模板共用此口径。"""
    h, _ = librosa.effects.hpss(tpl_y.astype(np.float32), margin=2.0)
    hop = int(0.025 * SR44)
    rms = librosa.feature.rms(y=h, frame_length=int(0.05 * SR44), hop_length=hop)[0]
    silent = 20 * np.log10(rms + 1e-9) < -42.0
    centers, i = [], 0
    while i < len(silent):
        if silent[i]:
            j = i
            while j < len(silent) and silent[j]:
                j += 1
            if (j - i) * 0.025 >= 0.08:
                centers.append((i + j) / 2 * 0.025)
            i = j
        else:
            i += 1
    return centers


def step_c(text: str, api: dict, cache: str, tpl_words: list, tpl_y: np.ndarray) -> list:
    """CV3 分句生成→裁边+响度归一+可控段间静音拼接→MMSFA 标注→节奏自愈重掷。
    切分优先级:文本行(数来宝行=自然句界)> 标点 > 100字块兜底。
    实测(2026-09-08):DashScope >150 字整篇调用不可靠,单句 ≤100 字稳定。
    句级 rate(2026-09-09 SSML 冒烟定案:节奏控制前移生成端):每轮生成后按句
    实测偏差独立校正 rates[i]←gen句时长/模板句时长——替代全篇单一 rate。63% 字
    被拉压超±15% 的根因是 CV3 自由节奏与模板板眼错配,句级校正让生成端先贴一程,
    D 步 DSP 只做微调不再硬掰。字数映射失配(标点口径等)自动退化全局 rate。
    选择性重生成(2026-09-09 定案:CV3 同参数确定性输出(实测同 md5),重掷唯一
    作用=换 rate;词级内联 prosody 标签双向对称变长=不可用,句级 rate 即节奏控制
    天花板,且服务端钳 [0.5,2.0]):只重生成偏差>6% 句、保留已收敛句,纯省 API。
    句级偏差 gen 侧用音频域段长(免疫 MMSFA 全文件对齐的静音归属抖动)。"""
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    if len(lines) <= 1:
        lines = [s + t for s, t in re.findall(r'([^。!?;!?;,]*)([。!?;!?;,]?)', text) if s.strip()]
    chunks = [c for s in lines for c in ([s] if len(s) <= 100 else
                                         [s[i:i + 100] for i in range(0, len(s), 100)])]
    d_tpl = tpl_words[-1]['end']
    path = os.path.join(cache, 'gen.wav')
    # chunk→字序映射(字数对齐 MMSFA 整篇标注;失配退化全局)
    chars = [len(re.sub(r'\s', '', c)) for c in chunks]
    bounds = ([0] + list(np.cumsum(chars[:-1]))) if chunks and sum(chars) == len(tpl_words) else None
    # 停顿结构注入(2026-09-10 两刀之二;根因=生成端从未收到模板停顿:42 假气口
    # 11.05s vs 模板人声真停 29 处/8.0s):句界人声停→拼接静音逐处=模板该处间隙
    # (样本级精准零过冲);句内人声停→<break time="Xms"/> 注入 chunk 文本;拖腔/
    # 贴字处→小缝流过(标注间隙≠人声停顿,全留静音=造新假气口)。SSML 与 SDK
    # speech_rate 构造参数并存已冒烟实测(2026-09-10);+20% 过冲不标定——D 步
    # 间隙因子把生成静音精修到模板时长,拉压静音无音质损失。人声停口径=HPSS
    # 谐波轨(_voice_pause_centers,竹板填充的停顿也可见),与 D 步锁模板同源。
    vpause = _voice_pause_centers(tpl_y)
    n_split = 0
    if bounds is not None:
        # 引擎 413 边界(2026-09-10 探针实测):<speak> 首字后紧跟 <break> 触发
        # cosyvoice 引擎 413(句0「哼|还」440ms/句23「把|我」/句32「发|誓」三处
        # 复现,同句 break 挪后即恢复,前插标点也救不了)。首字后人声停改拆句:
        # 该字后一分为二(循环至不动点,防「哼|哼|还」连续首停),停顿落到句界
        # 由拼接静音逐处锁模板间隙(seg_gap 人声停分支)——样本级零过冲,比
        # break 还干净。
        split_at = []
        while True:
            hit = None
            for i, c in enumerate(chunks):
                pos = next((k for k, ch in enumerate(c) if not ch.isspace()), None)
                if pos is None or pos + 1 >= len(c):
                    continue
                j = bounds[i] + sum(1 for ch in c[:pos] if not ch.isspace())
                if j + 1 >= bounds[i] + chars[i]:
                    continue
                gap = tpl_words[j + 1]['start'] - tpl_words[j]['end']
                if gap >= 0.1 and any(abs(tpl_words[j]['end'] + gap / 2 - b)
                                      < GAP_KEEP for b in vpause):
                    hit = (i, pos)
                    break
            if hit is None:
                break
            i, pos = hit
            chunks[i:i + 1] = [chunks[i][:pos + 1], chunks[i][pos + 1:]]
            split_at.append(i)
            n_split += 1
            chars = [len(re.sub(r'\s', '', c)) for c in chunks]
            bounds = [0] + list(np.cumsum(chars[:-1]))
        # 拆出前缀预检:单字语气词(哼)被 SSR 稳定拒(标点救不了,2026-09-10
        # 实测),撤销该拆分防整链崩——停顿降级 D 步间隙因子近似;残余首字后
        # 停顿注入循环也不再注 break(硬注=413)
        for i in sorted(split_at, reverse=True):
            try:
                synth_api(chunks[i], api)
            except Exception:
                pre = chunks[i]
                chunks[i:i + 2] = [pre + chunks[i + 1]]
                n_split -= 1
                print(f"[C] ⚠️ 前缀「{pre}」被 SSR 拒,拆分撤销(停顿降级 D 步近似)", flush=True)
        if split_at:
            chars = [len(re.sub(r'\s', '', c)) for c in chunks]
            bounds = [0] + list(np.cumsum(chars[:-1]))
    texts, injs, n_brk = list(chunks), [0.0] * len(chunks), 0
    rates = [1.0] * len(chunks)  # 句级 rate 向量(拆句后长度;synth_api 逐 chunk 独立传)
    if bounds is not None:
        for i, c in enumerate(chunks):
            lo, hi, out, seen, secs = bounds[i], bounds[i] + chars[i], [], 0, 0.0
            for ch in c:
                out.append(ch)
                if not ch.isspace():
                    j = lo + seen
                    seen += 1
                    if j + 1 < hi and seen >= 2:  # 首字后不注(拆句/撤销已分流,硬注=413)
                        gap = tpl_words[j + 1]['start'] - tpl_words[j]['end']
                        if gap >= 0.1 and any(abs(tpl_words[j]['end'] + gap / 2 - b)
                                              < GAP_KEEP for b in vpause):
                            out.append(f'<break time="{int(round(gap * 1000))}ms"/>')
                            secs += gap
            if secs > 0:
                texts[i] = f'<speak>{"".join(out)}</speak>'
                injs[i] = secs
                n_brk += 1

    def seg_gap(i: int) -> float:
        """句 i/i+1 拼接静音:人声停→模板该处字间隙;拖腔/贴字→小缝(失配退化 SEG_GAP)。"""
        if bounds is None:
            return SEG_GAP
        j = bounds[i] + chars[i] - 1
        if j + 1 >= len(tpl_words):
            return SEG_GAP
        gap = tpl_words[j + 1]['start'] - tpl_words[j]['end']
        mid = tpl_words[j]['end'] + gap / 2
        vp = any(abs(mid - b) < GAP_KEEP for b in vpause)
        return float(np.clip(gap, 0.02, 2.0)) if vp else min(gap, SEG_GAP)

    print(f"[C] 停顿注入:句界间隙逐处锁模板,首字停顿拆句 {n_split} 处,"
          f"{n_brk} 句内注 break 共 {sum(injs):.2f}s", flush=True)
    rate, best = None, None  # rate=退化模式全局值;best=(violence, gen, words)
    keep = [None] * len(chunks)  # 已收敛句的归一段(好句骰子不重掷)
    over = set(range(len(chunks)))  # 待重掷句(首轮全量)
    prev = {}  # i -> (本轮生成所用 rate, 本轮实测句级偏差)——在线估计该句响应幂律
    for rnd in range(C_TRIES):
        raw = []
        for i, (c, r) in enumerate(zip(texts, rates)):
            if i not in over and keep[i] is not None:
                raw.append(keep[i])
            else:
                raw.append(_trim_edges(synth_api(c, api, speech_rate=(r if r != 1.0 else None))))
        pieces = _rms_norm(raw)  # 保留段已贴中位,重复归一漂移可忽略
        for i in over:
            keep[i] = pieces[i]  # 本轮掷过的句存保留(下轮仍超阈会再进 over)
        if len(pieces) == 1:
            gen = pieces[0]
        else:
            sils = [np.zeros(int(seg_gap(i) * SR24)) for i in range(len(pieces) - 1)]
            gen = np.concatenate([x for i, p in enumerate(pieces)
                                  for x in ((p, sils[i]) if i < len(sils) else (p,))])
        sf.write(path, gen, SR24)
        words = step_b(path, text, cache, 'gen')
        v = _word_warp(words, tpl_words)
        dev = len(gen) / SR24 / d_tpl
        adj = 0
        over = set()
        if bounds is not None:
            for i in range(len(chunks)):  # 句级偏差→下轮只重掷超阈句并校正 rate
                # 双侧纯字声口径(2026-09-10 二刀重跑两版踩坑定案):段长口径把
                # CV3 字间自然停顿(实测 16.4s)当语声——总量看着贴上,字声实测
                # 27.1s vs 模板字段 40s 每字短 32%,D 步拉 1.48× 全卡上界;句跨
                # 度口径则把模板间隙记进 t 逼 rate 逼慢两走极端。定案:g=句内
                # MMSFA 字长和(静音归属抖动只影响词跨度 ±0.6s,字长和稳定;
                # 注入静音天然不在字长内),t=句内模板字段和——字声对字声,
                # rate 只管字声语速,CV3 自然停顿/模板间隙全归 D 步删气口+锁模板。
                e_idx = min(bounds[i] + chars[i] - 1, len(tpl_words) - 1, len(words) - 1)
                g_dur = max(0.1, sum(words[j]['end'] - words[j]['start']
                                     for j in range(bounds[i], e_idx + 1)))
                t_dur = max(0.1, sum(tpl_words[j]['end'] - tpl_words[j]['start']
                                     for j in range(bounds[i], e_idx + 1)))
                if t_dur > 0.1 and g_dur > 0.1:
                    d_i = g_dur / t_dur
                    if abs(d_i - 1) > 0.06:
                        # rate 校正指数(响应幂律反解):CV3 同参数确定性输出(实测同
                        # md5)无骰子,rate 是唯一节奏杠杆;响应幂律逐句异构(7字短句
                        # 实测 p≈0.55 慢方向压缩,11字长句近严格 p≈1,全局激进指数 1.8
                        # 冷启动把长句打飞 +52% 且污染后续 Newton 估计)——冷启动温和
                        # 乘性 d^1(实测 31/37 句 2-3 轮收敛),轮2起用该句两轮
                        # (rate,dev) 实测幂律 Newton 反解一步到位
                        if i in prev and prev[i][0] > 0 and prev[i][0] != rates[i]:
                            p_i = np.log(prev[i][1] / d_i) / np.log(rates[i] / prev[i][0])
                            exp = 1.0 / p_i if 0.3 < p_i < 3.0 else 1.0
                        else:
                            exp = 1.0
                        prev[i] = (rates[i], d_i)
                        new_r = round(min(2.0, max(0.5, rates[i] * d_i ** exp)), 2)
                        if new_r != rates[i]:
                            rates[i] = new_r
                            over.add(i)  # rate 变了才重掷(rate 不变+CV3 确定性=重掷纯烧 API)
                        adj += 1
        else:
            over = set(range(len(chunks)))  # 失配退化:算不了句级偏差,全量重掷
            if abs(dev - 1) > 0.08:
                rate = round(min(2.0, max(0.5, (rate or 1.0) * dev)), 2)  # gen 偏长→下轮提速
        span = f"rate[{min(rates):.2f}-{max(rates):.2f}]余超阈{adj}句" if bounds else f"rate={rate or 1.0:.2f}"
        print(f"[C] 轮{rnd + 1}/{C_TRIES} {span} {len(pieces)}段 "
              f"{len(gen) / SR24:.1f}s(模板{d_tpl:.1f}×{dev:.2f}) 字级暴力段占比{v:.1%}", flush=True)
        # best 口径:句级超阈数优先(直指 D 步因子超限段——v 的 ±50% 尺度对句级
        # 偏差欠敏感,句1过冲+52% 那轮 v 反而最优的实测踩坑),v 平决
        if best is None or (adj, v) < best[0]:
            best = ((adj, v), gen, words)
        if v <= WARP_GATE and adj == 0:
            break  # 达标且句级全收敛才停(仅达标就停=校正 rates 永远轮空转,轮1实测踩坑)
    if best[2] is not words:  # 留最优:末轮非最优则回写落盘
        sf.write(path, best[1], SR24)
        with open(os.path.join(cache, 'gen_words.json'), 'w') as f:
            json.dump(best[2], f, ensure_ascii=False, indent=1)
        print(f"[C] 回写最优轮:超阈{best[0][0]}句 暴力段占比{best[0][1]:.1%}")
    print(f"[C] 定稿 → {path} {len(best[1]) / SR24:.2f}s 超阈{best[0][0]}句 暴力段占比{best[0][1]:.1%}")
    return best[2]


def _refined_gap_cut(y: np.ndarray, wins: list) -> tuple:
    """删气口切口三步精修(mer.vin 法,2026-09-09 DSP 深挖实测定案):
    ①删窗中心在 ±GAP_SEARCH 内以 10ms RMS 帧搜能量最小值(标注间隙≠真静点);
    ②两沿吸附最近过零点(消新 click);③邻字钳位——搜索永不出间隙,只可能更好
    不可能更坏。拼接用 GAP_XFADE 线性 crossfade。断口连续→后续 PSOLA 基音标注
    稳:删气口 -0.30 分解为 纯删-0.14 + 断口×PSOLA 交互-0.16,精修压交互,
    管线形态实测 2.839→2.920(+0.08 DNSMOS),裸域打平(测删法必须测过 PSOLA)。
    返回(拼接音频, [(原段起,新段起)] 映射)——crossfade 每接缝吃掉 xf 样本,
    时间轴须按拼接实况重映射(step_d remap 消费)。"""
    hop = int(0.01 * SR44)
    rms = librosa.feature.rms(y=y, frame_length=int(0.02 * SR44), hop_length=hop)[0]
    search, xf = int(GAP_SEARCH * SR44), int(GAP_XFADE * SR44)

    def zc_before(k: int, lo: int) -> int:
        while k > lo and not (y[k - 1] <= 0 >= y[k] or y[k - 1] >= 0 <= y[k]):
            k -= 1
        return k

    def zc_after(k: int, hi: int) -> int:
        while k < hi - 1 and not (y[k] <= 0 >= y[k + 1] or y[k] >= 0 <= y[k + 1]):
            k += 1
        return k

    pieces, starts, pos = [], [], 0
    for a, b, lo, hi in wins:
        w = b - a
        c = (a + b) // 2
        f0, f1 = max(0, (c - search) // hop), min(len(rms), (c + search) // hop)
        if f1 > f0:
            c = (f0 + int(np.argmin(rms[f0:f1]))) * hop
        a2 = zc_before(max(lo + 1, c - w // 2), lo)          # 钳位:永不出间隙
        b2 = zc_after(min(hi - 1, c + w - w // 2), hi)
        if b2 <= a2:
            continue  # 钳位内无空间:不删(退回原切口会越钳位削字缘)
        starts.append(pos)
        pieces.append(y[pos:a2])
        pos = b2
    starts.append(pos)
    pieces.append(y[pos:])

    out, maps = pieces[0], [(0, 0)]
    for i in range(1, len(pieces)):
        if len(out) >= xf and len(pieces[i]) >= xf:
            t = np.linspace(0, 1, xf, dtype=np.float32)
            n0 = len(out) - xf
            out = np.concatenate([out[:-xf], out[-xf:] * (1 - t) + pieces[i][:xf] * t,
                                  pieces[i][xf:]])
        else:
            n0 = len(out)
            out = np.concatenate([out, pieces[i]])
        maps.append((starts[i], n0))
    return out.astype(np.float32), maps


def step_d(gen_path: str, tpl_y: np.ndarray, tpl_words: list, gen_words: list, cache: str) -> str:
    """层2 Signalsmith 流式时变拉伸@44.1k(2026-09-10 替换 PSOLA 重合成:分段常数
    因子相邻比>1.5× 共 52 处=顿感,高倍拉伸颗粒感=沙沙;薄绑定逐段 process 段间
    状态连续=台阶变斜坡):gen(CV3 方言版,librosa.load 自动重采样 24k→44.1k)字级
    映射到模板轴(连续段表+样本精确计数),能量包络时间等效移植。输出=QC 基件
    (DNSMOS 在微移前测)。

    气口移植(2026-09-08 架构修复):标注间隙≠听感间隙——模板字间拖腔/伴奏让
    标注间隙里有声(人耳听连贯),gen 的句读停顿映射进去=同时长真空=一顿一顿。
    修复:非模板真气口位置的静音(音频域检测,-42dB/80ms 与 F 闸门同尺,免疫
    MMSFA 标注噪声)逐处配额删样本——配额=模板该处字间隙(2026-09-10 两刀之一:
    旧全局预算=gen−模板,gen 偏短时恒 0 从未激活,星爷 42 假气口全保留进成品)。
    v2 一刀切删 8.5s 教训:须拉
    +8.8% 且局部超±15% 限幅,末尾补零死静音+断裂 9→14;逐处「模板间隙配额」也不
    可行(探针实测:字级线性映射把停顿摊进模板字内,38 窗 30 个配额 0,总删量仍
    7.4s)。真气口 ±GAP_KEEP 内保模板间隙。省下的时值让给相邻字。

    包络移植:模板 RMS 先中值滤波(0.31s)去竹板打击瞬态(消融实测瞬态被 ratio
    抬进成品,包络损耗 -0.39→-0.23);成品 -36dB 下帧不抬升(静音门控,防假拖腔)。"""
    if len(tpl_words) != len(gen_words):
        print(f"[D] 警告:字数不等 模板{len(tpl_words)}/生成{len(gen_words)},取短者对齐")
    y, _ = librosa.load(gen_path, sr=SR44)
    scale = len(y) / SR44 / (gen_words[-1]['end'] + 0.05)  # gen 轴 → 源轴微校正(重采样保时长,≈1)
    d_tpl = len(tpl_y) / SR44
    vpause = _voice_pause_centers(tpl_y)

    def is_vp(mid: float) -> bool:
        """模板轴 mid 处是否人声真停顿(HPSS 谐波轨口径,C 步注入同源)。"""
        return any(abs(mid - b) < GAP_KEEP for b in vpause)

    # 非真气口静音删样本:音频域静音检测驱动(2026-09-09 定案,替代 MMSFA 标注
    # 间隙驱动——全文件对齐噪声让真静音被标成语音而漏删,F 实测气口 43 处 vs 模板
    # 11 超线;检测口径与 F 步闸门气口结构同尺 -42dB/80ms)。删量按预算等比例分配
    # (见上 docstring);切口过三步精修(能量最小值定心→过零吸附→crossfade)
    gedges = np.array([w['start'] for w in gen_words] + [gen_words[-1]['end']])

    def tpl_axis(t: float) -> float:
        """源轴时间 → 模板轴时间(字级线性查表;静音中心的真气口判定用,
        间隙处 f 出 [0,1] 线性外插,GAP_KEEP 容差 0.3s 内误差可忽略)"""
        tg = t / scale
        j = max(0, min(int(np.searchsorted(gedges, tg, 'right')) - 1, len(gen_words) - 1))
        f = (tg - gen_words[j]['start']) / max(gen_words[j]['end'] - gen_words[j]['start'], 1e-3)
        return tpl_words[j]['start'] + f * (tpl_words[j]['end'] - tpl_words[j]['start'])

    hop_g = int(0.025 * SR44)
    rms_g = librosa.feature.rms(y=y, frame_length=int(0.05 * SR44), hop_length=hop_g)[0]
    sil = 20 * np.log10(rms_g + 1e-9) < -42.0
    sil_segs = []  # (t0,t1) gen 静音段(≥80ms;人声停/贴字由下方配额分流)
    i = 0
    while i < len(sil):
        if sil[i]:
            j = i
            while j < len(sil) and sil[j]:
                j += 1
            t0, t1 = i * 0.025, j * 0.025
            if (t1 - t0) >= 0.08:
                sil_segs.append((t0, t1))
            i = j
        else:
            i += 1
    # 删气口逐处配额(2026-09-10 两刀之一:空当锁模板·人声口径):人声停处静音
    # 目标=模板该处字间隙(tpl_axis 定位字对);贴字/拖腔处目标=FLOW_SEAM——生成
    # 端假气口(星爷实测 42 处/11.05s)收拢,机判气口口径同步变真(F 闸门基准=gen,
    # C 步注入后 gen 停顿结构已≈模板)。替代旧全局预算(gen−模板,gen 偏短时恒 0
    # 从未激活)。
    tstarts = np.array([w['start'] for w in tpl_words])
    tends = np.array([w['end'] for w in tpl_words])
    wins = []  # (删窗 a,b, 静音钳位 lo,hi)样本坐标
    for t0, t1 in sil_segs:
        mid_t = tpl_axis((t0 + t1) / 2)
        j = int(np.searchsorted(tstarts, mid_t))
        quota = (float(np.clip(tstarts[j] - tends[j - 1], 0.0, 2.0))
                 if 0 < j < len(tstarts) and is_vp(mid_t) else FLOW_SEAM)
        cut = int((t1 - t0 - quota) * SR44)
        if cut <= 0:
            continue
        c = int((t0 + t1) / 2 * SR44)
        wins.append((max(0, c - cut // 2), min(len(y), c + cut - cut // 2),
                     max(0, int(t0 * SR44)), min(len(y), int(t1 * SR44))))
    n_before = len(y)
    y, maps = _refined_gap_cut(y, wins)

    def remap(t):  # gen 轴时间 → 删减后轴(PSOLA 输入时间;crossfade 接缝吃样,按 maps 精确)
        i = min(int(t * SR44), n_before - 1)
        s = n = 0
        for ms, mn in maps:
            if ms <= i:
                s, n = ms, mn
        return (n + i - s) / SR44

    # 首尾段按间隙语义(gp=True):模板开头过门/结尾静音是伴奏留白,拉压无伤、
    # 不计暴力统计(0910d 诊断:首段 v 跨=模板过门 440ms/x=gen 开头垫 60ms,当
    # 字段统计虚增超界)。首尾段非人声停,不进赤字分摊(rb=False)。
    pts = [(0.0, 0.0, True, False)]  # (源x, 目标v, 间隙段终点, 人声停=赤字分摊对象)
    for i, (g, t) in enumerate(zip(gen_words, tpl_words)):
        if i == 0:
            # 终点 gp=True:首段(模板过门)按间隙段计,不进字段暴力统计——段分类
            # 看终点标志,0910f 改起点无效即此因;尾段终点本就 gp=True
            pts.append((remap(g['start'] * scale), t['start'], True, False))
        pts.append((remap(g['end'] * scale), t['end'], False, False))
        if i + 1 < len(gen_words):
            t_gap = tpl_words[i + 1]['start'] - t['end']
            mid = t['end'] + t_gap / 2
            # 空当锁模板·人声口径(2026-09-10 两刀之一):旧非真气口目标=gen 现状
            # (g_gap_now)把生成端乱停顿原样搬进成品。人声停→模板间隙(=气口时长,
            # 位置与时长都锁);拖腔/贴字→FLOW_SEAM 流过(字提前落位,局部板眼让位
            # 于人声连续性,下一处人声停间隙重新对齐模板轴)。生成侧多余静音已在
            # 上面逐处配额删,缺口由间隙段因子拉静音补(无音质损失)
            rb = is_vp(mid)
            # 贴字处(模板真实间隙<FLOW_SEAM)字间点 v 不得越过下字 start——越界=
            # 下字字段 v 跨被吃短,凭空造压向超界;拖腔处 min() 不触发,机制不变
            pts.append((remap(gen_words[i + 1]['start'] * scale),
                        t['end'] + (t_gap if rb else min(FLOW_SEAM, t_gap)), True, rb))
    pts.append((len(y) / SR44, d_tpl, True, False))
    # 排序让字间点在同 (x,v) 处排在字 start 点前(0910e 诊断 97 超界段根因:
    # 真气口处字间点与下字 start 点坐标相同,默认元组序让字段点排前——「上字
    # end→下字 start」整段(v 跨=模板气口 0.3s,x 跨=删后 50ms,raw≈6)被当
    # 字段统计,72/97 超界段皆此伪影,PSOLA 实际执行的 gap 段因子并无问题)
    pts.sort(key=lambda p: (p[0], p[1], not p[2]))
    mono = []
    for x, v, gp, rb in pts:
        x = max(x, (mono[-1][0] + 0.002) if mono else 0.0)
        v = max(v, (mono[-1][1] + 0.002) if mono else 0.0)
        mono.append((x, v, gp, rb))

    # 因子=暴力界 0.67~2.5(2026-09-09 星爷实测反转:±15% 限幅下 46% 字被钳,
    # 连唱长句逐字累积板眼中位漂 787ms——板眼=产品灵魂,贴合优先于拉伸感;界与
    # C 步自愈/F 闸门 warp_violence 同尺,超界字仍钳防崩坏)。限幅后字终点偏离
    # 量化在下面 beat_dev,F 闸门把关。eps 仅存于 pairs 有效段判定(执行已换
    # Signalsmith 段表,不再需要 DurationTier 的 2ms 缩段)。
    eps = 0.002

    # 赤字补间隙(2026-09-09 方案2):字级限幅 ±15% 吸收不掉的时长赤字(方言纯
    # 发声比模板短 9.4% 的物理赤字),原由末尾补死静音吃(断裂感);改为按真气口
    # 间隙目标时长比例分摊进间隙——PSOLA 拉静音无音质损失,字因子不背赤字。实现
    # =间隙段终点及其后所有 mono 点目标值累计平移(字的目标时长不变只整体后移),
    # 间隙段因子不钳(拉静音无伤;0.2~5.0 宽界防数值极端),字段照旧 ±15%。
    pairs = [k for k in range(len(mono) - 1)
             if mono[k + 1][0] - mono[k][0] >= 2 * eps + 1e-4]  # 有效段(与因子循环同尺)
    raw = {k: (mono[k + 1][1] - mono[k][1]) / (mono[k + 1][0] - mono[k][0]) for k in pairs}
    gap_any = {k for k in pairs if mono[k + 1][2]}  # 间隙段(gen 字间静音,拉压无伤)
    gaps = {k for k in gap_any if mono[k + 1][3]}   # 人声停段=赤字分摊对象(拉长不违和)
    l_now = sum((raw[k] if k in gaps else
                 float(np.clip(raw[k], 0.2, 5.0)) if k in gap_any else
                 min(max(raw[k], E_FACTOR_LO), E_FACTOR_HI)) *
                (mono[k + 1][0] - mono[k][0]) for k in pairs)
    deficit = d_tpl - l_now
    g_tot = sum(raw[k] * (mono[k + 1][0] - mono[k][0]) for k in gaps)
    if deficit > 1e-3 and g_tot > 0:  # 超长(负赤字)罕见,末尾裁兜底不分摊
        # 单处封顶 GAP_SPREAD_CAP,溢出按剩余气口原始权重顺延(2026-09-09 三件套:
        # 无封顶时星爷实测单处最大 +377ms 集中拉长听感突兀;13 处×150ms=1.95s>
        # 赤字 1.76s 本例够吸收,极端不够时剩余赤字由末尾 pad 兜底并告警)
        add = {k: 0.0 for k in gaps}
        w = {k: raw[k] * (mono[k + 1][0] - mono[k][0]) for k in gaps}
        remain = deficit
        while remain > 1e-6:
            open_g = [k for k in gaps if add[k] < GAP_SPREAD_CAP - 1e-9]
            if not open_g:
                print(f"[D] ⚠️ 赤字 {deficit:.2f}s 超全部气口封顶容量,剩 {remain:.2f}s 末尾兜底")
                break
            wsum = sum(w[k] for k in open_g)
            spill = 0.0
            for k in open_g:
                give = remain * w[k] / wsum
                if add[k] + give > GAP_SPREAD_CAP:
                    spill += add[k] + give - GAP_SPREAD_CAP
                    add[k] = GAP_SPREAD_CAP
                else:
                    add[k] += give
            remain = spill
        sh, acc = [0.0] * len(mono), 0.0
        for k in range(len(mono) - 1):
            if k in gaps:
                acc += add[k]
            sh[k + 1] = acc
        mono = [(x, v + s, gp, rb) for (x, v, gp, rb), s in zip(mono, sh)]

    segs = []  # (x0, x1, factor) 源轴连续段表——Signalsmith 逐段 process 执行
    n_over = n_seg = 0
    prev_end = 0.0
    for k in pairs:
        (x0, y0, _, _), (x1, y1, g1, _) = mono[k], mono[k + 1]
        raw_k = (y1 - y0) / (x1 - x0)
        if x0 > prev_end + 1e-9:
            segs.append((prev_end, x0, 1.0))  # pairs 排除的微缺口垫 1.0 直通
        if g1:  # 间隙段(人声停/贴字皆是 gen 静音):拉压无伤,不钳,不计超限统计
            s = float(np.clip(raw_k, 0.2, 5.0))
        else:
            n_seg += 1
            n_over += raw_k < E_FACTOR_LO or raw_k > E_FACTOR_HI
            s = float(np.clip(raw_k, E_FACTOR_LO, E_FACTOR_HI))
        segs.append((x0, x1, s))
        prev_end = x1
    total = len(y) / SR44
    if total > prev_end + 1e-9:
        segs.append((prev_end, total, segs[-1][2]))  # 尾段沿用末因子(旧链 extension 同款)
    factors = [(x, s) for x0, x1, s in segs for x in (x0, x1)]  # beat_dev 断点表(重复端点=零长区间,cum/searchsorted 均安全)

    # 字级板眼贴合度(2026-09-09 板眼=产品灵魂):限幅后字终点执行位置=segs 段表
    # 积分 Σs_k×段长(Signalsmith 全段恒比率执行,比旧 eps 缩段更精确)——控制
    # 误差口径,精确无测量噪声(成品二次 MMSFA 对齐
    # 同音频抖动 ±0.3s 不可用)。每相邻字对 |执行间隔−模板间隔| → 中位/p95/超 150ms
    # 占比落盘 beat_dev.json,F 闸门消费;持续超标=回 C 步收紧句级 rate。
    fx = [p[0] for p in factors]
    cum = [0.0]
    for (xa, sa), (xb, _) in zip(factors, factors[1:]):
        cum.append(cum[-1] + sa * (xb - xa))

    def exec_at(x: float) -> float:
        i = max(0, min(int(np.searchsorted(fx, x, 'right')) - 1, len(fx) - 2))
        return cum[i] + factors[i][1] * (x - fx[i])

    # 板眼=局部拍点间隔(差分口径):相邻字终点执行间隔 vs 目标间隔。目标=分摊后
    # mono 值(字终点是 mono 组成点,已含赤字分摊平移)——原始 t['end'] 差分会把
    # 跨气口对的分摊平移差(设计停顿,星爷实测单处最大 377ms)记成偏差,超150ms
    # 3.5% 里 6/10 对来自此项;剥离后真实控制误差 中位1ms/p95 79ms/超标1.0%,
    # 残余=被钳字,持续超标=回 C 步收紧句级 rate
    xs = [remap(g['end'] * scale) for g in gen_words]
    ex = [exec_at(x) for x in xs]
    te = [min(mono, key=lambda m: abs(m[0] - x))[1] for x in xs]
    devs = np.array([abs((ex[i] - ex[i - 1]) - (te[i] - te[i - 1])) * 1000
                     for i in range(1, len(ex))])
    beat = {'median_ms': float(np.median(devs)), 'p95_ms': float(np.percentile(devs, 95)),
            'over': float((devs > BEAT_OVER_MS).mean())}
    with open(os.path.join(cache, 'beat_dev.json'), 'w') as f:
        json.dump(beat, f, ensure_ascii=False, indent=1)

    # 样本精确计数:spans 累计取整出 in_counts(diff 口径 Σ=len(y),残差归最长段
    # 兜底),调整后重算 out_counts(因子精确);管线 factor=out/in,传计数无需
    # 方向换算(Signalsmith seek 才用 1/factor,绑定内部已处理)。
    spans = np.array([b - a for a, b, _ in segs])
    in_counts = np.diff(np.round(np.concatenate([[0.0], np.cumsum(spans)]) * SR44)).astype(np.int64)
    in_counts[int(np.argmax(in_counts))] += len(y) - int(in_counts.sum())
    fac = np.array([s for _, _, s in segs])
    out_counts = np.round(in_counts * fac).astype(np.int64)
    z = ss_stretch.stretch_segments(y.astype(np.float32), in_counts, out_counts, fac, float(SR44))

    # 能量包络移植(时间等效:hop 10ms@SR44,0.1s 平滑,GAIN_RANGE 同源)。
    # 模板包络中值滤波(31帧=0.31s)去竹板打击瞬态;静音门控 -36dB:成品近静音帧
    # 不抬升——模板间隙里的拖腔/竹板能量若被移进成品静音,会造出 -36dB 假拖腔
    # 嗡声(75-100ms 软断口:压 DNSMOS、触发断裂检测)。DSP 造不出拖腔,宁要真空。
    hop = int(0.01 * SR44)
    g = librosa.feature.rms(y=z, frame_length=512, hop_length=hop)[0]
    t = medfilt(librosa.feature.rms(y=tpl_y, frame_length=512, hop_length=hop)[0], 31)
    t[t <= 0] = np.median(t[t > 0])  # 中值后零帧占位,防除零
    m = min(len(g), len(t))
    ratio = (t[:m] / t.max()) / (g[:m] / (g.max() + 1e-9) + 1e-9)
    k = max(3, int(0.1 / (hop / SR44)) | 1)
    # ratio 上限收 1.6(消融:2.0→2.66 / 1.6→2.71 / 1.4→2.73,动态范围指标富余可让)
    ratio = np.clip(np.convolve(np.pad(ratio, k // 2, mode='edge'), np.ones(k) / k, 'valid'), 0.5, 1.6)
    silent = g[:len(ratio)] < g.max() * 10 ** (-36 / 20)
    ratio[silent] = 1.0
    gains = np.repeat(ratio, hop)
    if len(gains) < len(z):  # 包络帧网格(hop 10ms)短于拉伸输出时:尾帧沿用
        gains = np.pad(gains, (0, len(z) - len(gains)), mode='edge')
    z = (z * gains[:len(z)]).astype(np.float32)

    n = int(d_tpl * SR44)
    z = z[:n] if len(z) >= n else np.pad(z, (0, n - len(z)))
    peak = np.abs(z).max()
    if peak > 0.98:
        z = z / peak * 0.98
    path = os.path.join(cache, 'aligned.wav')
    sf.write(path, z, SR44)
    extra = (f" 赤字{deficit:.2f}s分摊{len(gaps)}处真气口"
             f"(单处≤{GAP_SPREAD_CAP * 1000:.0f}ms,max {max(add.values()) * 1000:.0f}ms)"
             if deficit > 1e-3 and g_tot > 0 else "")
    print(f"[D] 板眼移植 {len(z)/SR44:.2f}s 锁模板{d_tpl:.2f}s 因子超界段{n_over}/{n_seg}({E_FACTOR_LO}~{E_FACTOR_HI})"
          f"({n_over / max(n_seg, 1):.0%}——持续>30% 回 C 步收紧句级 rate)"
          f" 字级贴合 中位{beat['median_ms']:.0f}ms/p95 {beat['p95_ms']:.0f}ms"
          f"/超{BEAT_OVER_MS}ms {beat['over']:.1%}{extra} → {path}(QC 基件)")
    return path


def step_e(src: str, dst: str, template: str | None = None) -> str:
    """发飘修复 v7:门控 OU 微移(有声段注入周期抖动,尾音/静音保原始相位)。
    包络跟随激励器已删(2026-09-09 消融定案):butter 2-8k 带通滤 tanh(z*3) 软
    饱和失真撒回人声=2-4k 能量×3.1 的沙毛刺(e_exc 单变量复现 final 全部增量,
    e_shift 与 aligned 逐位干净,用户人耳裁决);且模板 HF 被竹板伴奏污染(0.021),
    闭环追的是不可达假目标才把 gain 顶到 ×1.35 饱和。

    闭环校准(σ,2026-09-08 架构修复):不再写死旧链标定值——测 D 步输出与模板
    的 jitter,自适应放大到模板 75%(F 闸门线 70% 留 margin;输入已达标时比例=1)。
    PSOLA 板眼会把 jitter 1.76→1.16 抹平,固定 σ92 补不回,闭环按实测缺口定力度。"""
    y, _ = librosa.load(src, sr=SR44)
    sig_d = SIGMA_D
    j_t = None
    if template:
        import voice_qc
        j_in = voice_qc.jitter(voice_qc.load(src))
        j_t = voice_qc.jitter(voice_qc.load(template))
        sig_d = SIGMA_D * min(2.0, max(1.0, (j_t * 0.73) / j_in))
        print(f"[E] 闭环校准 jitter {j_in:.2f}%(模板{j_t:.2f}→目标{j_t * 0.75:.2f})"
              f" σ×{sig_d / SIGMA_D:.2f}")

    n = len(y)
    t = np.arange(n) / SR44
    hop = int(0.025 * SR44)
    env_fr = np.sqrt(np.convolve(y ** 2, np.ones(hop) / hop, mode='same'))
    gate = np.clip(env_fr / (np.percentile(env_fr, 95) + 1e-9), 0, 1) ** 2.0

    k = (1 / SR44) / TAU
    d = lfilter([np.sqrt(k)], [1, -(1 - k)], np.random.default_rng(42).standard_normal(n)) * sig_d * gate
    out = CubicSpline(t, y)(t + d).astype(np.float32)

    peak = np.abs(out).max()
    if peak > 0.98:
        out = out / peak * 0.98
    sf.write(dst, out, SR44)
    if template:
        import voice_qc
        print(f"[E] 修复后 jitter {voice_qc.jitter(voice_qc.load(dst)):.2f}%(线≥{j_t * 0.7:.2f})")
    print(f"[E] 发飘修复 → {dst}")
    return dst


def step_f(final_path: str, template_wav: str, tpl_words_path: str, dns_base: str,
           gen_words_path: str, cache: str, text_file: str) -> bool:
    """voice_qc 闸门(2026-09-08 重构:原九指标对断裂/扭曲/气口/段间电平四维全盲,
    9/9 PASS 与人耳崩坏并存):断裂绝对线+字级扭曲暴力度+气口结构+段间电平+
    DNSMOS 成品底线。PASS 出厂,FAIL 拒出厂(报告落盘,SaaS 接口读 json)。
    2026-09-09 接机判面板(试金石三件):三产物×三指标每步增量定位劣化层,
    面板 FAIL=拒出厂,定位层=闭环定向重跑起点。板眼贴合闸门:读 D 步
    beat_dev.json(字级贴合中位/超标占比)——板眼=产品灵魂,贴合度单独把关。"""
    import voice_qc
    res = voice_qc.compare(final_path, template_wav, tpl_words_path, dns_base=dns_base,
                           gen_words_json=gen_words_path)
    ok = voice_qc.report(res)
    pres = voice_qc.panel(cache, text_file)
    ok = ok and pres['ok']
    beat = None
    bd = os.path.join(cache, 'beat_dev.json')
    if os.path.exists(bd):
        beat = json.load(open(bd))
        b_ok = (beat['median_ms'] <= voice_qc.RULES['beat_med_ms']
                and beat['over'] <= voice_qc.RULES['beat_over'])
        print(f"{'✅' if b_ok else '❌'} 板眼 字级贴合   {beat['median_ms']:.0f}ms 中位"
              f"/p95 {beat['p95_ms']:.0f}ms/超150ms {beat['over']:.1%}"
              f"{'(持续超标 回 C 步收紧句级 rate)' if not b_ok else ''}")
        ok = ok and b_ok
    with open(os.path.join(cache, 'qc_report.json'), 'w') as f:
        json.dump({'checks': [{'name': n, 'value': v, 'pass': bool(o), 'rule': r}
                              for n, v, o, r in res['checks']],
                   'panel': {'ok': pres['ok'], 'bad_steps': pres['bad_steps'],
                             'cer': pres['cer'], 'utmos': pres['utmos'], 'timbre': pres['timbre']},
                   'beat': beat, 'verdict': 'PASS' if ok else 'FAIL'}, f, ensure_ascii=False, indent=1)
    print(f"[F] {'PASS 可出厂' if ok else 'FAIL 拒出厂'} 报告 → {cache}/qc_report.json")
    return ok


def main():
    # 位置参数与选项值分流:老写法按「非--元素个数」切位,`--to A` 的值 A 会滑进
    # 位置参数把 --to 挤出 opts(step_to 落默认 F 整链误跑,2026-09-09 实测踩坑;
    # 旧链 --from 同款静默失效,靠缓存兜底未暴露)
    args, opts, argv = [], [], sys.argv[1:]
    i = 0
    while i < len(argv):
        if argv[i].startswith('--'):
            opts.append(argv[i])
            if i + 1 < len(argv) and not argv[i + 1].startswith('--'):
                opts.append(argv[i + 1])  # 值跟旗标进 opts(消费端 opts[idx+1] 取值)
                i += 1
        else:
            args.append(argv[i])
        i += 1
    if len(args) < 3:
        sys.exit(__doc__)
    template_wav, text_file, dialect_id = args[0], args[1], args[2]
    step_from = opts[opts.index('--from') + 1] if '--from' in opts else 'A'
    step_to = opts[opts.index('--to') + 1] if '--to' in opts else 'F'
    force = '--force' in opts
    assert step_from in STEPS and step_to in STEPS

    cache = f'outputs/vc_cache/{os.path.splitext(os.path.basename(template_wav))[0]}_{dialect_id}'
    os.makedirs(cache, exist_ok=True)
    with open(text_file) as f:
        text = f.read().strip()

    def cached(name):
        path = os.path.join(cache, name)
        return None if (force or not os.path.exists(path)) else path

    run = lambda s: STEPS.index(step_from) <= STEPS.index(s) <= STEPS.index(step_to)

    tpl_y, _ = librosa.load(template_wav, sr=SR44)
    if run('A') and not cached('voice_pick.json'):
        step_a(template_wav, tpl_y, dialect_id, cache)
    if not cached('voice_pick.json'):
        sys.exit('选声记录缺失:先跑 A 步')
    api = json.load(open(cached('voice_pick.json')))['api']

    if run('B') and not cached('tpl_words.json'):
        step_b(template_wav, text, cache, 'tpl')
    if not cached('tpl_words.json'):
        sys.exit('模板标注缺失:先跑 B 步')

    if run('C') and not cached('gen.wav'):
        step_c(text, api, cache, json.load(open(cached('tpl_words.json'))), tpl_y)
    if not cached('gen_words.json'):
        sys.exit('方言版缺失:先跑 C 步')

    aligned = cached('aligned.wav')
    if run('D') and not aligned:
        aligned = step_d(cached('gen.wav'), tpl_y, json.load(open(cached('tpl_words.json'))),
                         json.load(open(cached('gen_words.json'))), cache)
    if not aligned:
        sys.exit('对齐版缺失:先跑 D 步')

    final = cached('final.wav') or (run('E') and step_e(aligned, os.path.join(cache, 'final.wav'), template_wav))
    if not final:
        sys.exit('成品缺失:先跑 E 步')

    if run('F'):
        ok = step_f(final, template_wav, cached('tpl_words.json'), aligned,
                    cached('gen_words.json'), cache, text_file)
        print(f"[完成] {'出厂:' + final if ok else '拒出厂,报告见上'}")
        sys.exit(0 if ok else 1)
    print(f"[完成] 至 {step_to} 步,产物在 {cache}/")


if __name__ == '__main__':
    main()
