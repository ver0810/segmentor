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
from segm.model.utils import inference, inference_and_decision_new, inference_and_decision
import pandas as pd

from segm.model.decision_network import DecisionNet, SimpleClassifier, SimpleClassifier1, ConvEnhancedClassifier
import torch

## 获得单张图片的预测结果并返回
def get_ClassName(image_path, model_path="vit_base_patch16_384_ConvEnhancedClassifier_cutfocal/checkpoint.pth",
                  model_dec_path="vit_base_patch16_384_ConvEnhancedClassifier/decision_checkpoint.pth",
                  gpu=True):
    ptu.set_gpu_mode(gpu)

    model_dir = Path(model_path).parent
    model, variant = load_model(model_path)
    model.to(ptu.device)

    model_dec = ConvEnhancedClassifier()
    model_dec.load_state_dict(torch.load(model_dec_path))
    model_dec.cuda()

    normalization_name = variant["dataset_kwargs"]["normalization"]
    normalization = STATS[normalization_name]
    cat_names, cat_colors = dataset_cat_description(Kaggle_CATS_PATH)

    image_path = Path(image_path)

    # 检查文件是否存在
    if not image_path.exists():
        print(f"错误: 文件 {image_path} 不存在!")
        return None

    pil_im = Image.open(image_path).convert('RGB').copy()
    im = F.pil_to_tensor(pil_im).float() / 255
    im = F.normalize(im, normalization["mean"], normalization["std"])
    im = im.to(ptu.device).unsqueeze(0)

    im_meta = dict(flip=False)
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
    seg_map = logits.argmax(0, keepdim=True) + 1  # 得到预测的类别
    seg_map = seg_map.cpu().numpy()

    # 构建结果字典
    result = {"filename": image_path.stem}

    threshold = 150  # 钉死

    # 假设有 5 个类别
    for i in range(1, 5):
        # 统计类别 i 在 seg_map 中出现的次数
        count = np.count_nonzero(seg_map == i)
        # 如果类别出现次数超过阈值则标记为 1，否则为 0
        result[f'class{i}'] = 1 if count > threshold else 0

    # 处理 dec_result
    if isinstance(dec_result, torch.Tensor):
        dec_result = int(dec_result.cpu().numpy()[0])
    result['dec_result'] = dec_result

    # # 打印结果（保留打印以便直观查看）
    # print("\n===== 预测结果 =====")
    # print(f"文件名: {result['filename']}")
    # print(f"决策结果: {result['dec_result']}")
    # print("类别检测结果:")
    # for i in range(1, 5):
    #     print(f"  - 类别 {i}: {'存在' if result[f'class{i}'] else '不存在'}")
    # print("===================\n")

    # 返回结果字典
    return result

@click.command()
@click.option("--model-path", default="vit_base_patch16_384_ConvEnhancedClassifier_cutfocal/checkpoint.pth", type=str)
@click.option("--model_dec_path", default="vit_base_patch16_384_ConvEnhancedClassifier/decision_checkpoint.pth", type=str)
@click.option("--image-path", "-i", required=True, type=str, help="输入图片路径")
@click.option("--gpu/--cpu", default=True, is_flag=True)
def main(model_path, model_dec_path, image_path, gpu):
    # 调用函数并接收返回结果
    result = get_ClassName(image_path, model_path, model_dec_path, gpu)
    # 可在此处对返回结果进行进一步处理（如果需要）
    # 例如：print("函数返回的结果:", result)

def print_one():
    print(1)

if __name__ == "__main__":
    main()
