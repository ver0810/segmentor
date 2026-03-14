import numpy as np
from pathlib import Path
from PIL import Image, ImageOps, ImageFilter

import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as F

# Lazy import to avoid mmseg dependency when not needed
try:
    from mmseg.datasets.basesegdataset import DATASETS
except ImportError:
    DATASETS = None

import mmcv
from mmengine.config import Config

from segm.data.utils import STATS, IGNORE_LABEL
from segm.data import utils


class BaseMMSeg(Dataset):
    def __init__(
        self,
        image_size,
        crop_size,
        split,
        config_path,
        normalization,
        **kwargs,
    ):
        super().__init__()
        self.image_size = image_size
        self.crop_size = crop_size
        self.split = split
        self.normalization = STATS[normalization].copy()
        self.ignore_label = None
        for k, v in self.normalization.items():
            v = np.round(255 * np.array(v), 2)
            self.normalization[k] = tuple(v)
        print(f"Use normalization: {self.normalization}")

        config = Config.fromfile(config_path)

        self.ratio = config.max_ratio
        self.dataset = None
        self.config = self.update_default_config(config)
        if DATASETS is not None:
            self.dataset = DATASETS.build(getattr(self.config.data, f"{self.split}"))

    def update_default_config(self, config):

        train_splits = ["train", "trainval"]
        if self.split in train_splits:
            config_pipeline = getattr(config, f"train_pipeline")
            setattr(config, f"{self.split}_pipeline", config_pipeline)

        if self.image_size == self.crop_size:
            crop_keys = ["crop_size", "resize_side_division"]
            for key in crop_keys:
                if getattr(config, key, None) != self.crop_size:
                    print(
                        f"overriding {key}: {getattr(config, key, None)} -> {self.crop_size}"
                    )
                setattr(config, key, self.crop_size)

        return config

    def get_gt_seg_maps(self):
        """Get all ground truth segmentation maps."""
        gt_seg_maps = []
        # Limit to 1000 samples for quick testing
        max_samples = min(len(self), 1000)
        for i in range(max_samples):
            data_info = self.dataset.get_data_info(i)
            # mmseg 1.x style
            gt_path = data_info.get("seg_map_path", None)
            if gt_path:
                gt_seg_map = mmcv.imread(gt_path, flag="unchanged")
                gt_seg_maps.append(gt_seg_map)
        return gt_seg_maps

    def __len__(self):
        if self.dataset is None:
            return 0
        # Limit to 1000 samples for quick testing
        return min(len(self.dataset), 1000)

    def __getitem__(self, index):
        if self.dataset is None:
            raise RuntimeError("dataset not initialized")
        
        # Get data info directly to bypass pipeline issues
        data_info = self.dataset.get_data_info(index)
        img_path = data_info["img_path"]
        seg_path = data_info.get("seg_map_path", None)
        
        # Extract metadata for evaluation
        ori_filename = Path(img_path).name
        # Default to some shape if not found, but usually mmseg data_info has it
        ori_shape = data_info.get("ori_shape", (1600, 1600)) 

        im = Image.open(img_path).convert("RGB")
        # Resize to configured image_size to avoid OOM
        if isinstance(self.image_size, int):
            resize_size = (self.image_size, self.image_size)
        else:
            resize_size = self.image_size
        im = im.resize(resize_size, Image.BILINEAR)
        im = np.array(im)

        # handle grayscale images
        if len(im.shape) == 2:
            im = np.stack([im, im, im], axis=-1)

        if seg_path is not None:
            label = Image.open(seg_path)
            label = label.resize(resize_size, Image.NEAREST)
            label = np.array(label).astype(np.int64)
        else:
            # Fallback for test split without labels
            label = np.zeros(im.shape[:2], dtype=np.int64)

        # reduce zero label
        if self.reduce_zero_label:
            label[label == 0] = 255
            label = label - 1
            label[label == 254] = 255

        im = F.to_tensor(im)
        im = F.normalize(im, self.normalization["mean"], self.normalization["std"])

        im_metas = dict(
            ori_filename=ori_filename,
            ori_shape=ori_shape,
            flip=False,
            orientation=0,
        )

        return dict(im=im, label=label, im_metas=im_metas)

    def get_class_names(self):
        return self.names

    def get_class_colors(self):
        return self.colors

    def get_img_info(self, index):
        if self.dataset is None:
            return {}
        return self.dataset.get_img_info(index)

    def test_post_process(self, labels):
        # increase label by 1. to match withvoc annotation
        return labels + 1
