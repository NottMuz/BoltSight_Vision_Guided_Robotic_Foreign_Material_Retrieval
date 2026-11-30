"""Extract HOG features from BoltSight appearance crops."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


IMAGE_SIZE = 64

# OpenCV uses (width, height) for these sizes.
HOG = cv2.HOGDescriptor(
    (IMAGE_SIZE, IMAGE_SIZE),  # Input window
    (16, 16),                  # Block size
    (8, 8),                    # Block stride
    (8, 8),                    # Cell size
    9,                         # Gradient orientation bins
)


def prepare_hog_image(crop):
    """Convert an OpenCV BGR crop into a proportional 64 x 64 grayscale image."""
    if crop is None or crop.size == 0:
        raise ValueError("Cannot extract HOG from an empty crop")
    if crop.dtype != np.uint8 or crop.ndim != 3 or crop.shape[2] != 3:
        raise ValueError("Expected an 8-bit BGR crop from OpenCV")

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape

    scale = IMAGE_SIZE / max(height, width)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (new_width, new_height), interpolation=interpolation)

    extra_x = IMAGE_SIZE - new_width
    extra_y = IMAGE_SIZE - new_height
    left = extra_x // 2
    top = extra_y // 2

    # Extend the edge pixels to avoid drawing a hard black border around the crop.
    return cv2.copyMakeBorder(
        resized,
        top, extra_y - top,
        left, extra_x - left,
        cv2.BORDER_REPLICATE,
    )


def extract_hog(crop):
    """Return one flat feature vector. Use this for both training and prediction."""
    return HOG.compute(prepare_hog_image(crop)).ravel()


def export_features(crops_dir):
    manifest_path = crops_dir / "manifest.csv"
    with manifest_path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError(f"No crops listed in {manifest_path}")

    features = np.empty((len(rows), HOG.getDescriptorSize()), dtype=np.float32)
    for index, row in enumerate(rows):
        crop_path = crops_dir / row["crop"]
        crop = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
        if crop is None:
            raise ValueError(f"Could not read crop: {crop_path}")
        features[index] = extract_hog(crop)

    output = crops_dir / "hog_features.npz"
    np.savez_compressed(
        output,
        X=features,
        label=np.array([row["label"] for row in rows]),
        split=np.array([row["split"] for row in rows]),
        source_image=np.array([row["source_image"] for row in rows]),
        crop=np.array([row["crop"] for row in rows]),
    )

    print(f"Saved {output}")
    print(f"Feature matrix: {features.shape[0]} crops x {features.shape[1]} features")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("crops_dir", type=Path, help="Folder containing manifest.csv")
    args = parser.parse_args()
    export_features(args.crops_dir)