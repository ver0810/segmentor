# DACL-10K dataset settings
# 19 classes: 13 damage classes + 6 object classes
import os

dataset_type = "DACL10KDataset"

# Image normalization (ImageNet stats)
img_norm_cfg = dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], to_rgb=True)

img_size = (1600, 256)
crop_size = (256, 256)
max_ratio = 6.25

# Minimal pipeline for testing - avoid mmcv 2.x API issues
train_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations", with_seg=True),
]

val_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations", with_seg=True),
]

test_pipeline = [
    dict(type="LoadImageFromFile"),
]

data = dict(
    samples_per_gpu=4,
    workers_per_gpu=os.cpu_count(),
    train=dict(
        type=dataset_type,
        data_root="~/DATA/DACL10K",
        data_prefix=dict(img_path="images/train", seg_map_path="annotations/train"),
        reduce_zero_label=True,
        pipeline=train_pipeline,
    ),
    trainval=dict(
        type=dataset_type,
        data_root="~/DATA/DACL10K",
        data_prefix=dict(
            img_path="images/validation", seg_map_path="annotations/validation"
        ),
        reduce_zero_label=True,
        pipeline=train_pipeline,
    ),
    val=dict(
        type=dataset_type,
        data_root="~/DATA/DACL10K",
        data_prefix=dict(
            img_path="images/validation", seg_map_path="annotations/validation"
        ),
        reduce_zero_label=True,
        pipeline=val_pipeline,
    ),
    test=dict(
        type=dataset_type,
        data_root="~/DATA/DACL10K",
        data_prefix=dict(img_path="images/testdev", seg_map_path="annotations/testdev"),
        reduce_zero_label=True,
        pipeline=test_pipeline,
    ),
)
