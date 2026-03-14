import sys
from pathlib import Path
import torch
import yaml
import argparse

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

import segm.utils.torch as ptu
from segm.utils import distributed
from segm.model.factory import create_segmenter
from segm.data.factory import create_dataset
from segm.engine import evaluate
from segm import config

def main():
    # 1. Setup GPU
    ptu.set_gpu_mode(True)
    # Mock distributed init if not already set
    import os
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '12345'
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend='nccl', rank=0, world_size=1)

    # 2. Load Config
    cfg = config.load_config()
    model_cfg = cfg["model"]["vit_base_patch16_224"]
    
    im_size = 224
    crop_size = 224
    window_size = 224
    window_stride = 224

    model_cfg["image_size"] = (crop_size, crop_size)
    model_cfg["backbone"] = "vit_base_patch16_224"
    model_cfg["decoder"] = {"name": "linear", "n_cls": 20}
    model_cfg["n_cls"] = 20
    model_cfg["normalization"] = "kaggle"
    model_cfg["dropout"] = 0.0
    model_cfg["drop_path_rate"] = 0.1

    # 3. Create Dataset (Validation split)
    dataset_kwargs = dict(
        dataset="dacl10k",
        image_size=im_size,
        crop_size=crop_size,
        batch_size=1,
        normalization="kaggle",
        split="val",
        num_workers=0,
    )
    val_loader = create_dataset(dataset_kwargs)
    print(f"Testing with {len(val_loader.dataset)} samples...")

    # 4. Create Model
    model = create_segmenter(model_cfg)
    model.to(ptu.device)
    model.eval()

    # 5. Run Evaluation
    val_seg_gt = val_loader.dataset.get_gt_seg_maps()
    print("Running evaluate()...")
    
    amp_autocast = torch.cuda.amp.autocast

    eval_logger = evaluate(
        model,
        val_loader,
        val_seg_gt,
        window_size,
        window_stride,
        amp_autocast,
    )
    
    print("\nEvaluation Successful!")
    print("Stats:", eval_logger.meters)

if __name__ == "__main__":
    main()
