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

## 获得预测的cvs文件

@click.command()
@click.option("--model-path", default="vit_base_patch16_384_ConvEnhancedClassifier_cutfocal/checkpoint.pth", type=str)
@click.option("--model_dec_path", default="vit_base_patch16_384_ConvEnhancedClassifier/decision_checkpoint.pth", type=str)
@click.option("--input-dir", "-i", default="/home/pc/DATA/kaggle/images/validation/", type=str, help="folder with input images")
@click.option("--stats-file", "-s", default="0709test/decision_0709.csv", type=str, help="CSV file to save the statistics")
@click.option("--gpu/--cpu", default=True, is_flag=True)
def main(model_path,model_dec_path, input_dir, stats_file, gpu):
    ptu.set_gpu_mode(gpu)

    model_dir = Path(model_path).parent
    model, variant = load_model(model_path)
    model.to(ptu.device)

    # model_dec = DecisionNet()
    # model_dec = SimpleClassifier1()
    model_dec = ConvEnhancedClassifier()
    model_dec.load_state_dict(torch.load(model_dec_path))
    model_dec.cuda()

    # model_dec = models.resnet18(pretrained=False)
    # model_dec.conv1 = nn.Conv2d(6, 64, kernel_size=7, stride=2, padding=3, bias=False) # 输入改称6通道
    # model_dec.fc = nn.Linear(model_dec.fc.in_features, 2)  # 2 分类输出
    # model_dec_path = '/home/pc/CODE/segmenter-master/vit_base_patch16_384_res18_cro_newway/decision_checkpoint.pth'
    # model_dec.load_state_dict(torch.load(model_dec_path))
    # model_dec.cuda()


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
    print(stats_file)
    df.to_csv(stats_file, index=False)

if __name__ == "__main__":
    main()

