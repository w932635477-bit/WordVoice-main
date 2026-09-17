#!/bin/bash
# 云上训练入口(官方 run_wordvoice.sh 的数据路径适配版,P1:零 python 逻辑改动,只改槽位/卡数)。
# 用法: bash run_cloud.sh smoke        # 冒烟:smoke_parquet 喂 stage4(100 句既当 train 又当 cv)
#       bash run_cloud.sh firsttrain   # 首训:切分数据走 stage0-3 + stage4(dev_cv2k=cv 槽,train_main=train-0 槽)
set -e
cd "$(dirname "$0")"
export PYTHONIOENCODING=UTF-8
export PYTHONPATH=CosyVoice:CosyVoice/third_party/Matcha-TTS:$PYTHONPATH

export CUDA_VISIBLE_DEVICES="0"
export TOKENIZERS_PARALLELISM=false

pdata_dir=datasets_processed/wordvoice-5a-zh
data_dir=datasets/wordvoice-5a-zh
wav_dir=datasets/wordvoice-5a-zh
pretrained_model_dir=checkpoints/Fun-CosyVoice3-0.5B

MODE=${1:-smoke}

if [ "$MODE" = "smoke" ]; then
    # ---- 冒烟:parquet 现成,直接 stage4 ----
    mkdir -p train_code/wordvoice/data
    cp ${pdata_dir}/smoke_parquet/data.list train_code/wordvoice/data/train.data.list
    cp ${pdata_dir}/smoke_parquet/data.list train_code/wordvoice/data/dev.data.list
    bash run_stage4.sh
    exit 0
fi

if [ "$MODE" = "firsttrain" ]; then
    # ---- 首训:stage0-3 数据准备(dev_cv2k / train_main 两个槽) ----
    for x in dev_cv2k train_main; do
        echo "🚀 处理 $x 数据(stage0-3)"
        mkdir -p $pdata_dir/$x
        python xxh_tools/data_tools/prepare_data.py --src_dir $data_dir/$x.jsonl --des_dir $pdata_dir/$x --wav_dir $wav_dir
        python xxh_tools/data_tools/extract_embedding.py --dir $pdata_dir/$x \
            --onnx_path $pretrained_model_dir/campplus.onnx
        python xxh_tools/data_tools/extract_speech_token.py --dir $pdata_dir/$x \
            --onnx_path $pretrained_model_dir/speech_tokenizer_v3.onnx
        mkdir -p $pdata_dir/$x/parquet
        python xxh_tools/data_tools/make_base_parquet.py --num_utts_per_parquet 800 \
            --num_processes 10 \
            --src_dir $pdata_dir/$x \
            --des_dir $pdata_dir/$x/parquet
    done
    mkdir -p train_code/wordvoice/data
    cp ${pdata_dir}/train_main/parquet/data.list train_code/wordvoice/data/train.data.list
    cp ${pdata_dir}/dev_cv2k/parquet/data.list train_code/wordvoice/data/dev.data.list
    bash run_stage4.sh
    exit 0
fi

echo "unknown mode: $MODE"; exit 1
