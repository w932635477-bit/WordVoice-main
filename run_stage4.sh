#!/bin/bash
# stage4:官方 run_wordvoice.sh 训练段原样照抄,单卡(P1:不改训练逻辑)。
set -e
cd "$(dirname "$0")"
export PYTHONIOENCODING=UTF-8
export PYTHONPATH=CosyVoice:CosyVoice/third_party/Matcha-TTS:$PYTHONPATH

export CUDA_VISIBLE_DEVICES="0"
export TOKENIZERS_PARALLELISM=false

pdata_dir=datasets_processed/wordvoice-5a-zh
pretrained_model_dir=checkpoints/Fun-CosyVoice3-0.5B

num_gpus=1
job_id=1998
dist_backend="nccl"
num_workers=12
prefetch=2
train_engine=torch_ddp

for model in llm; do
    torchrun --nnodes=1 --nproc_per_node=$num_gpus \
        --rdzv_id=$job_id --rdzv_backend="c10d" --rdzv_endpoint="localhost:1266" \
        CosyVoice/cosyvoice/bin/train.py \
        --train_engine $train_engine \
        --config train_code/wordvoice/config/wordvoice.yaml \
        --train_data train_code/wordvoice/data/train.data.list \
        --cv_data train_code/wordvoice/data/dev.data.list \
        --qwen_pretrain_path $pretrained_model_dir/CosyVoice-BlankEN \
        --onnx_path $pretrained_model_dir \
        --model $model \
        --checkpoint ${pretrained_model_dir}/${model}.pt \
        --model_dir train_results/exp/wordvoice_$model \
        --tensorboard_dir train_results/tensorboard/wordvoice_$model \
        --ddp.dist_backend $dist_backend \
        --num_workers ${num_workers} \
        --use_amp \
        --prefetch ${prefetch} \
        --pin_memory \
        --deepspeed_config train_code/wordvoice/config/ds_stage2.json \
        --deepspeed.save_states model+optimizer
done
