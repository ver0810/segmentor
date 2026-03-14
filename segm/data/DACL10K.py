from pathlib import Path
import numpy as np

# Import mmseg datasets registry and base class
from mmseg.datasets.basesegdataset import DATASETS, BaseSegDataset

from segm.data.base import BaseMMSeg
from segm.data import utils
from segm.core.config import dataset_dir


DACL10K_CONFIG_PATH = Path(__file__).parent / "config" / "DACL10K.py"
DACL10K_CATS_PATH = Path(__file__).parent / "config" / "DACL10K.yml"


# Register custom DACL10K Dataset with mmseg
@DATASETS.register_module()
class DACL10KDataset(BaseSegDataset):
    """DACL-10K dataset for bridge damage segmentation.

    19 classes: 13 damage classes + 6 object classes
    """

    def __init__(self, **kwargs):
        # Load class info from yaml
        self.names, self.colors = utils.dataset_cat_description(DACL10K_CATS_PATH)

        # Create metainfo
        metainfo = dict(
            classes=tuple(self.names), palette=[tuple(c) for c in self.colors.values()]
        )

        super().__init__(
            metainfo=metainfo, img_suffix=".jpg", seg_map_suffix=".png", **kwargs
        )


class DACL10KSegmentation(BaseMMSeg):
    def __init__(self, image_size, crop_size, split, **kwargs):
        super().__init__(
            image_size,
            crop_size,
            split,
            DACL10K_CONFIG_PATH,  # DACL10K config
            **kwargs,
        )
        self.names, self.colors = utils.dataset_cat_description(DACL10K_CATS_PATH)
        self.n_cls = 20  # 19 classes + background
        self.ignore_label = 0
        self.reduce_zero_label = True

    @property
    def unwrapped(self):
        return self

    def update_default_config(self, config):
        root_dir = dataset_dir()
        path = Path(root_dir) / "DACL10K"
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
