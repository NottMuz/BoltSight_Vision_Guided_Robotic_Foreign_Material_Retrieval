"""Read selected files and save intermediate images for inspection."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import cv2
from segmentation import segment_frame

# Settings to adjust between runs
IMAGE_NAME = "c_12_Color.png"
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


def paper_measurement(shaft, calibration):
    if shaft is None or calibration is None:
        return None
    pixels = np.asarray(shaft["points_uv"], dtype=float)
    corners = np.asarray(calibration["corners_uv_ABCD"], dtype=np.float32)
    if any(cv2.pointPolygonTest(corners, tuple(point), False) < 0 for point in pixels):
        return None
    matrix = np.asarray(calibration["H_pixel_to_paper_mm"], dtype=float)
    xy = cv2.perspectiveTransform(pixels.reshape(-1, 1, 2), matrix).reshape(2, 2)
    dx, dy = xy[1] - xy[0]
    angle = float(np.degrees(np.arctan2(dy, dx)) % 180)
    return {"points_xy_mm": xy.tolist(), "angle_deg": angle}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="*", default=[DEFAULT_IMAGE])
    parser.add_argument("--low", type=int, default=33)
    parser.add_argument("--high", type=int, default=150)
    parser.add_argument("--close-size", type=int, default=3)
    parser.add_argument("--gain", type=float, default=SHARPENING_GAIN)
    parser.add_argument("--min-area", type=int, default=80)
    args = parser.parse_args()
    calibration_path = Path(__file__).with_name("plane_calibration.json")
    calibration = None
    if calibration_path.is_file():
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    else:
        print("Image angles only: plane_calibration.json is missing.")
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
        active = calibration
        if active and list(frame.shape[1::-1]) != active["image_size_wh"]:
            print(f"{name}: image dimensions differ from calibration; reporting image angles only.")
            active = None
        records = []
        for number, candidate in enumerate(candidates, 1):
            paper = paper_measurement(candidate.shaft, active)
            records.append(dict(candidate=number, shaft=candidate.shaft, paper=paper))
            if paper:
                print(f"Candidate {number}: image {candidate.shaft['angle_deg']:.1f} deg"
                      f" | paper {paper['angle_deg']:.1f} deg")
        (dest / "orientation.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(f"{dest} | {len(candidates)} candidate(s)")


if __name__ == "__main__":
    main()
