#!/bin/bash

# 设置 PYTHONPATH 确保可以正确导入项目包
export PYTHONPATH=$PYTHONPATH:.

# 基础分割训练脚本 (使用 ViT-Small, ~22M params, 适配 6GB 显存)
# 
# 参数说明:
# --backbone: 切换为 vit_small_patch16_384
# --decoder: 使用 Mask Transformer 解码器
# --dataset: 使用 dacl10k 数据集
# --batch-size: 建议设为 2 或 4 (vit_small 显存占用较低)
# --epochs: 训练轮数
# --amp: 开启混合精度训练，节省显存并加速
# --log-dir: 训练日志和权重保存路径

python segm/train/train.py \
    --backbone vit_small_patch16_384 \
    --decoder mask_transformer \
    --dataset dacl10k \
    --batch-size 2 \
    --epochs 100 \
    --learning-rate 0.001 \
    --log-dir logs/vit_small_base_training \
    --amp \
    --resume
