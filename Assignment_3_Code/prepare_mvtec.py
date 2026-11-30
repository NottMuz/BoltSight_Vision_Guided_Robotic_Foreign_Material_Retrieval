"""Export labeled appearance crops from a locally extracted MVTec Screws dataset."""

import argparse
import csv
import json
import shutil
from collections import defaultdict
from math import cos, sin
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from rgb_crops import crop_rgb


SPLITS = ("train", "val", "test")
OTHER_CATEGORY_IDS = {7, 9, 10, 11}


def find_dataset_root(dataset):
    if not dataset.is_dir():
        raise ValueError(f"Dataset folder does not exist: {dataset}")

    matches = list(dataset.rglob("mvtec_screws_train.json"))
    if len(matches) != 1:
        raise ValueError(
            f"Expected one mvtec_screws_train.json under {dataset}, "
            f"found {len(matches)}. Check the extracted folder and JSON filenames."
        )

    root = matches[0].parent
    for split in SPLITS:
        annotations = root / f"mvtec_screws_{split}.json"
        if not annotations.is_file():
            raise ValueError(f"Missing annotation file: {annotations}")

    if not (root / "images").is_dir():
        raise ValueError(f"Missing images folder: {root / 'images'}")

    return root


def write_split(root, output, split, writer):
    annotations = root / f"mvtec_screws_{split}.json"
    data = json.loads(annotations.read_text(encoding="utf-8-sig"))

    by_image = defaultdict(list)
    for ann in data["annotations"]:
        by_image[ann["image_id"]].append(ann)

    count = 0
    for image in data["images"]:
        name = image["file_name"]
        image_path = root / "images" / name
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Could not read image: {image_path}")

        for ann in by_image[image["id"]]:
            category = ann["category_id"]
            if category not in range(1, 14):
                raise ValueError(f"Unknown MVTec category ID: {category}")
            label = "other" if category in OTHER_CATEGORY_IDS else "screw_or_bolt"

            # Convert the rotated annotation to an upright crop of the original image.
            row, col, width, height, phi = ann["bbox"]
            half_w = (abs(cos(phi)) * width + abs(sin(phi)) * height) / 2
            half_h = (abs(sin(phi)) * width + abs(cos(phi)) * height) / 2
            crop = crop_rgb(frame, col - half_w, row - half_h,
                            col + half_w, row + half_h)

            filename = f"{Path(name).stem}_{ann['id']}.jpg"
            relative = Path(split) / label / filename
            destination = output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(destination), crop, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"Could not write crop: {destination}")

            writer.writerow([split, name, ann["id"], category, label, relative.as_posix()])
            count += 1

    print(f"{split}: {count} crops", flush=True)


def export(dataset, output):
    root = find_dataset_root(dataset)

    # Use a fresh folder so this run cannot mix with an earlier partial export.
    output.mkdir(parents=True, exist_ok=False)
    print(f"Writing crops to {output}", flush=True)

    for path in root.iterdir():
        if path.is_file() and path.name.lower().startswith(("readme", "license", "licence")):
            shutil.copyfile(path, output / path.name)

    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "source_image", "annotation_id", "category_id", "label", "crop"])

        for split in SPLITS:
            write_split(root, output, split, writer)

    print(f"Saved crops and manifest.csv in {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.dataset, args.output)