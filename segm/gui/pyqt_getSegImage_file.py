import click
from tqdm import tqdm
from pathlib import Path
from PIL import Image
import numpy as np
import torchvision.transforms.functional as F

import segm.utils.torch as ptu

from segm.data.utils import STATS
from segm.data.ade20k import ADE20K_CATS_PATH
from segm.data.Kaggle import Kaggle_CATS_PATH
from segm.data.utils import dataset_cat_description, seg_to_rgb

from segm.model.factory import load_model
from segm.model.utils import inference


# 主要处理函数，现在可以被其他 Python 脚本导入和调用
def run_segmentation(input_dir = "/home/pc/DATA/kaggle/images/val_class4", output_dir = "0709test",model_path = "/home/pc/CODE/segmenter-master/vit_base_patch16_384_cutmix12_new/checkpoint.pth",  gpu=True):
    """
    对输入目录中的所有图像进行语义分割，并将结果保存到输出目录

    参数:
        model_path: 模型权重文件路径
        input_dir: 输入图像目录
        output_dir: 输出结果目录
        gpu: 是否使用 GPU
    """
    ptu.set_gpu_mode(gpu)

    model_dir = Path(model_path).parent
    model, variant = load_model(model_path)
    model.to(ptu.device)

    normalization_name = variant["dataset_kwargs"]["normalization"]
    normalization = STATS[normalization_name]
    cat_names, cat_colors = dataset_cat_description(Kaggle_CATS_PATH)

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    list_dir = list(input_dir.iterdir())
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
        seg_map = logits.argmax(0, keepdim=True) + 1
        seg_rgb = seg_to_rgb(seg_map, cat_colors)
        seg_rgb = (255 * seg_rgb.cpu().numpy()).astype(np.uint8)
        pil_seg = Image.fromarray(seg_rgb[0])

        pil_blend = Image.blend(pil_im, pil_seg, 0.5).convert("RGB")
        pil_blend.save(output_dir / filename.name)

    print(f"分割完成，结果保存在: {output_dir}")


# 命令行接口，保持原有功能不变
@click.command()
@click.option("--model-path", default="/home/pc/CODE/segmenter-master/vit_base_patch16_384_cutmix12_new/checkpoint.pth",
              type=str)
@click.option("--input-dir", "-i", default="/home/pc/DATA/kaggle/images/val_class4", type=str,
              help="folder with input images")
@click.option("--output-dir", "-o", default="0709test", type=str, help="folder with output images")
@click.option("--gpu/--cpu", default=True, is_flag=True)
def main(model_path, input_dir, output_dir, gpu):
    run_segmentation(model_path, input_dir, output_dir, gpu)


if __name__ == "__main__":
    main()
