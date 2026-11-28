"""Read selected files and save intermediate images for inspection."""
import argparse
from pathlib import Path
from tempfile import mkdtemp

import cv2
from segmentation import segment_frame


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
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--low", type=int, default=40)
    parser.add_argument("--high", type=int, default=100)
    parser.add_argument("--close-size", type=int, default=3)
    parser.add_argument("--gain", type=float, default=0.5)
    parser.add_argument("--min-area", type=int, default=80)
    args = parser.parse_args()
    Path("outputs").mkdir(exist_ok=True)
    run_dir = Path(mkdtemp(prefix="run-", dir="outputs"))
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
        print(f"{dest} | {len(candidates)} candidate(s)")


if __name__ == "__main__":
    main()
