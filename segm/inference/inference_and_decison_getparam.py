import click
from torch import nn
from torchvision import models
from tqdm import tqdm
from pathlib import Path
from PIL import Image
import numpy as np
import torchvision.transforms.functional as F

import segm.utils.torch as ptu

from segm.data.utils import STATS
from segm.data.Kaggle import Kaggle_CATS_PATH
from segm.data.utils import dataset_cat_description

from segm.model.factory import load_model
from segm.model.utils import inference, inference_and_decision_new ,inference_and_decision
import pandas as pd

from segm.model.decision_network import DecisionNet,SimpleClassifier,SimpleClassifier1,ConvEnhancedClassifier
import torch
# 新增：导入计算参数/FLOPs的核心库
from thop import profile, clever_format

# 新增：定义统计模型参数的函数
def count_model_parameters(model):
    """
    统计模型总参数和可训练参数数量
    返回：(总参数原始值, 可训练参数原始值, 格式化总参数, 格式化可训练参数)
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # 格式化参数（修正：直接传数字，避免格式化异常）
    total_fmt = clever_format(total_params, "%.2f")
    trainable_fmt = clever_format(trainable_params, "%.2f")
    return total_params, trainable_params, total_fmt, trainable_fmt

# 新增：定义计算模型FLOPs的函数
def calculate_model_flops(model, input_shape, device):
    """
    计算模型FLOPs
    Args:
        model: 待统计模型
        input_shape: 输入张量形状 (batch_size, channel, H, W)
        device: 模型所在设备
    返回：(FLOPs原始值, 格式化FLOPs)
    """
    # 构造测试输入张量
    input_tensor = torch.randn(*input_shape).to(device)
    # 计算FLOPs（verbose=False关闭冗余日志）
    flops, _ = profile(model, inputs=(input_tensor,), verbose=False)
    # 格式化FLOPs
    flops_fmt = clever_format(flops, "%.2f")
    return flops, flops_fmt

@click.command()
@click.option("--model-path", default="vit_base_patch16_384_ConvEnhancedClassifier_cutfocal/checkpoint.pth", type=str)
@click.option("--model_dec_path", default="vit_base_patch16_384_ConvEnhancedClassifier/decision_checkpoint.pth", type=str)
@click.option("--input-dir", "-i", default="/home/pc/DATA/kaggle/images/validation/", type=str, help="folder with input images")
@click.option("--stats-file", "-s", default="1111111/decision_0709.csv", type=str, help="CSV file to save the statistics")
@click.option("--gpu/--cpu", default=True, is_flag=True)
def main(model_path,model_dec_path, input_dir, stats_file, gpu):
    ptu.set_gpu_mode(gpu)
    device = ptu.device  # 新增：获取设备（cuda/cpu）

    # 加载分割网络
    model_dir = Path(model_path).parent
    model, variant = load_model(model_path)
    model.to(ptu.device)
    model.eval()  # 新增：评估模式下统计更准确

    # 加载分类网络
    # model_dec = DecisionNet()
    # model_dec = SimpleClassifier1()
    model_dec = ConvEnhancedClassifier()
    model_dec.load_state_dict(torch.load(model_dec_path, map_location=device))  # 新增：map_location适配设备
    model_dec.to(device)
    model_dec.eval()  # 新增：评估模式下统计更准确

    # 新增：统计分割网络（model）的参数和FLOPs
    print("="*80)
    print("【分割网络（model）统计信息】")
    # 1. 统计参数
    seg_total_params, seg_trainable_params, seg_total_fmt, seg_trainable_fmt = count_model_parameters(model)
    print(f"总参数数量: {seg_total_fmt} (原始值: {seg_total_params})")
    print(f"可训练参数数量: {seg_trainable_fmt} (原始值: {seg_trainable_params})")
    # 2. 计算FLOPs（输入尺寸匹配vit_base_patch16_384的默认输入：384x384）
    seg_input_shape = (1, 3, 384, 384)  # batch=1, 3通道, 384x384（根据模型调整）
    seg_flops, seg_flops_fmt = calculate_model_flops(model, seg_input_shape, device)
    print(f"单张图片FLOPs: {seg_flops_fmt} (原始值: {seg_flops:.2f} FLOPs)")

    # 新增：统计分类网络（model_dec）的参数和FLOPs
    print("\n【分类网络（model_dec）统计信息】")
    # 1. 统计参数
    dec_total_params, dec_trainable_params, dec_total_fmt, dec_trainable_fmt = count_model_parameters(model_dec)
    print(f"总参数数量: {dec_total_fmt} (原始值: {dec_total_params})")
    print(f"可训练参数数量: {dec_trainable_fmt} (原始值: {dec_trainable_params})")
    # 2. 计算FLOPs（根据分类网络实际输入尺寸调整，以下为适配方案）
    # 若分类网络输入是6通道特征图（如注释中resnet18的conv1改为6通道），则输入形状为(1,6,H,W)
    # 若为普通3通道，改为(1,3,224,224)；若为特征向量，需匹配实际输入维度
    if isinstance(model_dec, ConvEnhancedClassifier) or "ConvEnhancedClassifier" in str(type(model_dec)):
        dec_input_shape = (1, 6, 224, 224)  # 适配6通道输入（根据实际情况调整）
    elif isinstance(model_dec, (SimpleClassifier, SimpleClassifier1, DecisionNet)):
        dec_input_shape = (1, 3, 224, 224)  # 普通分类器默认输入
    else:
        dec_input_shape = (1, 6, 224, 224)  # 兜底方案（可根据实际修改）
    dec_flops, dec_flops_fmt = calculate_model_flops(model_dec, dec_input_shape, device)
    print(f"单张图片FLOPs: {dec_flops_fmt} (原始值: {dec_flops:.2f} FLOPs)")
    print("="*80)

    # 新增：将模型统计信息保存到文本文件
    stats_dir = Path(stats_file).parent
    model_stats_file = stats_dir / "model_params_flops.txt"
    with open(model_stats_file, "w", encoding="utf-8") as f:
        f.write("=== 分割网络（model）统计信息 ===\n")
        f.write(f"总参数数量: {seg_total_fmt} (原始值: {seg_total_params})\n")
        f.write(f"可训练参数数量: {seg_trainable_fmt} (原始值: {seg_trainable_params})\n")
        f.write(f"单张图片FLOPs: {seg_flops_fmt} (原始值: {seg_flops:.2f} FLOPs)\n\n")
        f.write("=== 分类网络（model_dec）统计信息 ===\n")
        f.write(f"总参数数量: {dec_total_fmt} (原始值: {dec_total_params})\n")
        f.write(f"可训练参数数量: {dec_trainable_fmt} (原始值: {dec_trainable_params})\n")
        f.write(f"单张图片FLOPs: {dec_flops_fmt} (原始值: {dec_flops:.2f} FLOPs)\n")
    print(f"\n模型参数/FLOPs统计信息已保存到：{model_stats_file.absolute()}")

    # 原有逻辑：数据归一化配置
    normalization_name = variant["dataset_kwargs"]["normalization"]
    normalization = STATS[normalization_name]
    cat_names, cat_colors = dataset_cat_description(Kaggle_CATS_PATH)

    input_dir = Path(input_dir)
    output_dir = Path(stats_file).parent
    output_dir.mkdir(exist_ok=True)

    list_dir = list(input_dir.iterdir())

    stats = []  # 用于保存每个图片的统计信息
    for filename in tqdm(list_dir, ncols=80):
        pil_im = Image.open(filename).convert('RGB').copy()
        im = F.pil_to_tensor(pil_im).float() / 255
        im = F.normalize(im, normalization["mean"], normalization["std"])
        im = im.to(ptu.device).unsqueeze(0)

        im_meta = dict(flip=False)
        # logits, dec_result = inference_and_decision_new(
        logits, dec_result = inference_and_decision(
            model,
            model_dec,
            [im],
            [im_meta],
            ori_shape=im.shape[2:4],
            window_size=variant["inference_kwargs"]["window_size"],
            window_stride=variant["inference_kwargs"]["window_stride"],
            batch_size=2,
        )
        # _, dec_result = torch.max(dec_result, 1)
        seg_map = logits.argmax(0, keepdim=True) + 1  # 得到预测的类别
        seg_map = seg_map.cpu().numpy()
        # dec_result = dec_result.squeeze()

        # 检查每个类别是否存在
        row = {"filename": filename.stem}

        threshold = 150  # 钉死

        # 假设有 5 个类别
        for i in range(1, 5):
            # 统计类别 i 在 seg_map 中出现的次数
            count = np.count_nonzero(seg_map == i)
            # 如果类别出现次数超过阈值则标记为 1，否则为 0
            row[f'class{i}'] = 1 if count > threshold else 0

        # 处理 dec_result
        if isinstance(dec_result, torch.Tensor):
            dec_result = int(dec_result.cpu().numpy()[0])
        row['dec_result'] = dec_result

        stats.append(row)

    # 将统计信息保存为 CSV 文件
    df = pd.DataFrame(stats)
    print(f"\n推理结果将保存到：{stats_file}")
    df.to_csv(stats_file, index=False)
    print("所有任务完成！")

if __name__ == "__main__":
    main()
