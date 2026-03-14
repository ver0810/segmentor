import click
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
from segm.model.utils import inference
import pandas as pd

## 获得预测的cvs文件

@click.command()
@click.option("--model-path", default="/home/pc/CODE/segmenter-master/vit_base_patch16_384_cutmix12_new/checkpoint.pth", type=str)
@click.option("--input-dir", "-i", default="/home/pc/DATA/kaggle/images/validation/", type=str, help="folder with input images")
# @click.option("--stats-file", "-s", default="vit_base_patch16_384_cutmix12_new/segmentation_stats_threshold.csv", type=str, help="CSV file to save the statistics")
@click.option("--stats-file", "-s", default="0709test/yuzhi.csv", type=str, help="CSV file to save the statistics")
@click.option("--gpu/--cpu", default=True, is_flag=True)
def main(model_path, input_dir, stats_file, gpu):
    ptu.set_gpu_mode(gpu)

    model_dir = Path(model_path).parent
    model, variant = load_model(model_path)
    model.to(ptu.device)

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
        logits = inference(
            model,
            [im],
            [im_meta],
            ori_shape=im.shape[2:4],
            window_size=variant["inference_kwargs"]["window_size"],
            window_stride=variant["inference_kwargs"]["window_stride"],
            batch_size=2,
        )
        seg_map = logits.argmax(0, keepdim=True) + 1  # 得到预测的类别
        seg_map = seg_map.cpu().numpy()

        # # 检查每个类别是否存在
        row = {"filename": filename.stem}
        # for i in range(1, 5):  # 假设有5个类别
        #     row[f'class{i}'] = 1 if i in np.unique(seg_map.cpu().numpy()) else 0  # 如果类别出现过则标记为1，否则为0

        threshold = 150 # 钉死

        # 假设有 5 个类别
        for i in range(1, 5):
            # 统计类别 i 在 seg_map 中出现的次数
            count = np.count_nonzero(seg_map == i)
            # 如果类别出现次数超过阈值则标记为 1，否则为 0
            row[f'class{i}'] = 1 if count > threshold else 0

        stats.append(row)

    # 将统计信息保存为CSV文件
    df = pd.DataFrame(stats)
    df.to_csv(stats_file, index=False)

if __name__ == "__main__":
    main()
