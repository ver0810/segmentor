import click
from pathlib import Path
from PIL import Image
import numpy as np
import torchvision.transforms.functional as F

import segm.utils.torch as ptu

from segm.data.utils import STATS
from segm.data.Kaggle import Kaggle_CATS_PATH
from segm.data.utils import dataset_cat_description, seg_to_rgb

from segm.model.factory import load_model
from segm.model.utils import inference


# 主要处理函数，输入单张图片，返回处理后的图像对象
def run_segmentation(image_path,
                            model_path="/home/pc/CODE/segmenter-master/vit_base_patch16_384_cutmix12_new/checkpoint.pth",
                            gpu=True):
    """
    对单张输入图像进行语义分割，返回原始图像、分割结果和叠加图像

    参数:
        image_path: 输入图片路径
        model_path: 模型权重文件路径
        gpu: 是否使用 GPU

    返回:
        tuple: (原始图像PIL对象, 分割结果PIL对象, 叠加效果PIL对象)
              若出错则返回 (None, None, None)
    """
    ptu.set_gpu_mode(gpu)

    try:
        # 加载模型
        model, variant = load_model(model_path)
        model.to(ptu.device)

        # 配置 normalization 和类别信息
        normalization_name = variant["dataset_kwargs"]["normalization"]
        normalization = STATS[normalization_name]
        cat_names, cat_colors = dataset_cat_description(Kaggle_CATS_PATH)

        # 处理输入路径
        image_path = Path(image_path)

        # 检查图片文件是否存在
        if not image_path.exists():
            print(f"错误：图片文件 {image_path} 不存在！")
            return None, None, None

        # 加载并预处理图片
        pil_im = Image.open(image_path).convert('RGB').copy()
        im = F.pil_to_tensor(pil_im).float() / 255
        im = F.normalize(im, normalization["mean"], normalization["std"])
        im = im.to(ptu.device).unsqueeze(0)

        # 模型推理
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

        # 生成分割结果
        seg_map = logits.argmax(0, keepdim=True) + 1  # 类别索引从1开始
        seg_rgb = seg_to_rgb(seg_map, cat_colors)
        seg_rgb = (255 * seg_rgb.cpu().numpy()).astype(np.uint8)
        pil_seg = Image.fromarray(seg_rgb[0])

        # 生成叠加图像
        pil_blend = Image.blend(pil_im, pil_seg, 0.5).convert("RGB")

        return pil_im, pil_seg, pil_blend

    except Exception as e:
        print(f"处理图像时出错：{str(e)}")
        return None, None, None


# 命令行接口（用于测试，会显示图像）
@click.command()
@click.option("--model-path", default="/home/pc/CODE/segmenter-master/vit_base_patch16_384_cutmix12_new/checkpoint.pth",
              type=str)
@click.option("--image-path", "-i", required=True, type=str, help="path to input image")
@click.option("--gpu/--cpu", default=True, is_flag=True)
def main(model_path, image_path, gpu):
    # 调用处理函数
    orig_img, seg_img, blend_img = run_segmentation(image_path, model_path, gpu)

    # 显示结果（仅用于测试）
    if orig_img and seg_img and blend_img:
        print("成功处理图像，即将显示结果...")
        orig_img.show(title="原始图像")
        seg_img.show(title="分割结果")
        blend_img.show(title="叠加效果")
    else:
        print("图像处理失败")


if __name__ == "__main__":
    main()
