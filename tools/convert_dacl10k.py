#!/usr/bin/env python3
"""
DACL-10K JSON to PNG Mask Converter

Converts DACL-10K polygon annotations (JSON) to semantic segmentation masks (PNG).

Usage:
    python convert_dacl10k.py --input Dataset/dacl10k_v2_devphase --output ~/DATA/DACL10K
"""

import argparse
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm
import multiprocessing as mp


# DACL-10K Class mapping
CLASS_NAME_TO_ID = {
    "background": 0,
    # Damage classes
    "Crack": 1,
    "ACrack": 2,
    "Wetspot": 3,
    "Efflorescence": 4,
    "Rust": 5,
    "Rockpocket": 6,
    "Hollowareas": 7,
    "Cavity": 8,
    "Spalling": 9,
    "Graffiti": 10,
    "Weathering": 11,
    "Restformwork": 12,
    "ExposedRebars": 13,
    # Object classes
    "Bearing": 14,
    "EJoint": 15,
    "Drainage": 16,
    "PEquipment": 17,
    "JTape": 18,
    "WConccor": 19,
}


def convert_json_to_mask(json_path, output_dir):
    """Convert a single JSON annotation file to PNG mask."""
    with open(json_path, "r") as f:
        annotation = json.load(f)

    height = annotation["imageHeight"]
    width = annotation["imageWidth"]

    # Create empty mask (background = 0)
    mask = np.zeros((height, width), dtype=np.uint8)

    # Draw each polygon
    for shape in annotation.get("shapes", []):
        label = shape["label"]
        points = shape["points"]

        if label not in CLASS_NAME_TO_ID:
            print(f"Warning: Unknown class '{label}' in {json_path}")
            continue

        class_id = CLASS_NAME_TO_ID[label]

        # Create polygon mask
        polygon = np.array(points, dtype=np.int32)

        # Fill polygon
        import cv2

        cv2.fillPoly(mask, [polygon], class_id)

    # Save mask
    image_name = annotation.get("imageName", Path(json_path).stem + ".jpg")
    mask_name = Path(image_name).stem + ".png"

    output_path = Path(output_dir) / mask_name
    output_path.parent.mkdir(parents=True, exist_ok=True)

    Image.fromarray(mask).save(output_path)

    return output_path


def process_split(split_name, input_dir, output_dir):
    """Process a single split (train/validation/testdev)."""
    json_dir = Path(input_dir) / "annotations" / split_name
    img_dir = Path(input_dir) / "images" / split_name
    output_ann_dir = Path(output_dir) / "annotations" / split_name
    output_img_dir = Path(output_dir) / "images" / split_name

    # Create output directories
    output_ann_dir.mkdir(parents=True, exist_ok=True)
    output_img_dir.mkdir(parents=True, exist_ok=True)

    # Find all JSON files
    json_files = list(json_dir.glob("*.json"))
    print(f"Processing {split_name}: {len(json_files)} annotations")

    for json_file in tqdm(json_files, desc=split_name):
        # Convert JSON to mask
        mask_path = convert_json_to_mask(json_file, output_ann_dir)

        # Copy image
        image_name = json_file.stem + ".jpg"
        src_img = img_dir / image_name
        if src_img.exists():
            dst_img = output_img_dir / image_name
            if not dst_img.exists():
                import shutil

                shutil.copy(src_img, dst_img)


def main():
    parser = argparse.ArgumentParser(
        description="Convert DACL-10K to segmentation format"
    )
    parser.add_argument(
        "--input", type=str, required=True, help="Input DACL-10K directory"
    )
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "validation", "testdev"],
        help="Splits to process",
    )
    args = parser.parse_args()

    for split in args.splits:
        print(f"\n{'=' * 50}")
        print(f"Processing {split}...")
        print(f"{'=' * 50}")
        process_split(split, args.input, args.output)

    print("\nDone! Dataset converted successfully.")
    print(f"Output directory: {args.output}")
    print(f"\nDirectory structure created:")
    print(f"{args.output}/")
    print(f"├── images/")
    print(f"│   ├── training/")
    print(f"│   ├── validation/")
    print(f"│   └── testdev/")
    print(f"└── annotations/")
    print(f"    ├── training/")
    print(f"    ├── validation/")
    print(f"    └── testdev/")


if __name__ == "__main__":
    main()
