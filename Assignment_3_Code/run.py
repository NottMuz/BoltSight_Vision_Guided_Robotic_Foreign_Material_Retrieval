"""Read selected files and save intermediate images for inspection."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
from segmentation import segment_frame

# Settings to adjust between runs
IMAGE_NAME = "c_4_Color.png"
SHARPENING_GAIN = 8.0

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE = PROJECT_ROOT / "Bolt Images" / "from_Intel_Camera" / IMAGE_NAME


def read_images(inputs):
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    for source in inputs:
        if source.is_dir():
            paths = sorted(p for p in source.iterdir() if p.suffix.lower() in extensions and p.is_file())
            if not paths:
                raise ValueError(f"No images in {source}")
        else:
            paths = [source]
        for path in paths:
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Cannot read image: {path}")
            yield path.stem, frame


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="*", default=[DEFAULT_IMAGE])
    parser.add_argument("--low", type=int, default=60)
    parser.add_argument("--high", type=int, default=150)
    parser.add_argument("--close-size", type=int, default=3)
    parser.add_argument("--gain", type=float, default=SHARPENING_GAIN)
    parser.add_argument("--min-area", type=int, default=80)
    args = parser.parse_args()
    Path("outputs").mkdir(exist_ok=True)
    run_dir = Path("outputs") / datetime.now().strftime("run-%Y-%m-%d_%H-%M-%S-%f")
    run_dir.mkdir()
    for index, (name, frame) in enumerate(read_images(args.inputs), 1):
        stages, candidates = segment_frame(frame, low=args.low, high=args.high,
                                          close_size=args.close_size, gain=args.gain,
                                          min_area=args.min_area)
        dest = run_dir / f"{index:03d}-{name}"
        dest.mkdir()
        for step, (label, image) in enumerate(stages.items(), 1):
            save_image(dest / f"{step:02d}-{label}.png", image)
        for number, candidate in enumerate(candidates, 1):
            save_image(dest / f"candidate-{number}.png", candidate.mask)
        records = [dict(candidate=i, shaft=c.shaft) for i, c in enumerate(candidates, 1)]
        (dest / "orientation.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"{dest} | {len(candidates)} candidate(s)")


if __name__ == "__main__":
    main()
