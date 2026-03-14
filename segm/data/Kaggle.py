from pathlib import Path

# Lazy import to avoid mmseg dependency when not needed
try:
    from mmseg.datasets import DATASETS
except ImportError:
    DATASETS = None

from segm.data.base import BaseMMSeg
from segm.data import utils
from segm.core.config import dataset_dir


Kaggle_CONFIG_PATH = Path(__file__).parent / "config" / "Kaggle.py"
Kaggle_CATS_PATH = Path(__file__).parent / "config" / "Kaggle.yml"


class KaggleSegmentation(BaseMMSeg):
    def __init__(self, image_size, crop_size, split, **kwargs):
        super().__init__(
            image_size,
            crop_size,
            split,
            Kaggle_CONFIG_PATH,  # 数据集具体config
            **kwargs,
        )
        self.names, self.colors = utils.dataset_cat_description(Kaggle_CATS_PATH)
        self.n_cls = 6
        self.ignore_label = 0
        self.reduce_zero_label = True

    def update_default_config(self, config):
        root_dir = dataset_dir()
        path = Path(root_dir) / "kaggle"
        config.data_root = path
        if self.split == "train":
            config.data.train.data_root = path
        elif self.split == "trainval":
            config.data.trainval.data_root = path
        elif self.split == "val":
            config.data.val.data_root = path
        elif self.split == "test":
            config.data.test.data_root = path
        config = super().update_default_config(config)
        return config

    def test_post_process(self, labels):
        return labels + 1
