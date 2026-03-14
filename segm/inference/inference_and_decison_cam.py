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
from segm.model.utils import inference, inference_and_decision ,generate_cam
import pandas as pd

from segm.model.decision_network import DecisionNet,SimpleClassifier,SimpleClassifier1,ConvEnhancedClassifier
import torch

from pytorch_grad_cam import GradCAM, HiResCAM, ScoreCAM, GradCAMPlusPlus, AblationCAM, XGradCAM, EigenCAM, FullGrad
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

## 获得预测的cvs文件

@click.command()
@click.option("--model-path", default="/home/pc/CODE/segmenter-master/vit_base_patch16_384_ConvEnhancedClassifier/checkpoint.pth", type=str)
@click.option("--input-dir", "-i", default="/home/pc/DATA/kaggle/images/validation/", type=str, help="folder with input images")
@click.option("--stats-file", "-s", default="/home/pc/DATA/kaggle/inference/cam8/", type=str, help="CSV file to save the statistics")
@click.option("--gpu/--cpu", default=True, is_flag=True)
def main(model_path, input_dir, stats_file, gpu):


    ptu.set_gpu_mode(gpu)

    model_dir = Path(model_path).parent
    model, variant = load_model(model_path)
    model.to(ptu.device)

    model_dec = ConvEnhancedClassifier()
    model_dec_path = '/home/pc/CODE/segmenter-master/vit_base_patch16_384_ConvEnhancedClassifier/decision_checkpoint.pth'
    model_dec.load_state_dict(torch.load(model_dec_path))
    model_dec.cuda()

    target_layers = [model_dec.conv_branch]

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
        cam_result = generate_cam(
            model,
            model_dec,
            [im],
            [im_meta],
            ori_shape=im.shape[2:4],
            window_size=variant["inference_kwargs"]["window_size"],
            window_stride=variant["inference_kwargs"]["window_stride"],
            batch_size=2,
            target_layers=target_layers
        )
        rgb_img = np.array(pil_im) / 255.0
        # if len(rgb_img.shape) == 3:  # 如果是 (1, height, width) 或 (channels, height, width) 格式
        #     rgb_img = np.squeeze(rgb_img)  # 压缩维度
        #
        # # 转换数据类型并归一化
        # rgb_img = rgb_img.astype(np.float32) / 255.0
        #
        # # 确保为二维数组后，扩展为单通道的三维数组
        # if len(rgb_img.shape) == 2:
        #     rgb_img = np.expand_dims(rgb_img, axis=2)  # 形状变为 (height, width, 1)

        # print(rgb_img.shape)
        # rgb_img = rgb_img.transpose(0,2,3,1)
        # rgb_img = np.squeeze(rgb_img)
        # rgb_img = im.cpu().numpy()
        # print(rgb_img.shape)
        # rgb_img = rgb_img.astype(np.float32) / 255.0
        normalized_cam = (cam_result - cam_result.min()) / (cam_result.max() - cam_result.min())
        visualization = show_cam_on_image(rgb_img, normalized_cam.cpu().numpy(), use_rgb=True,image_weight=0.8)

        file_save = stats_file + filename.name

        Image.fromarray(visualization).save(file_save, quality=95)











if __name__ == "__main__":
    main()

