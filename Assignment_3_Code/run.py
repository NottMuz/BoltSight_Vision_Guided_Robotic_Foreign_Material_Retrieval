"""Run BoltSight on saved images or a live RealSense color stream."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from rgb_crops import crop_rgb
from segmentation import segment_frame


# Settings to adjust between runs
INPUT_SOURCE = "realsense"  # "realsense" or "files"
IMAGE_NAME = "c_7_Color.png"
SHARPENING_GAIN = 8.0
USE_PAPER_CALIBRATION_LIVE = False

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
DEFAULT_IMAGE = PROJECT_ROOT / "Bolt Images" / "from_Intel_Camera" / IMAGE_NAME
MODEL_PATH = CODE_DIR / "models" / "bolt_hog_svm.xml"
PRESET_PATH = PROJECT_ROOT / "Depth Camera" / "depth_Camera_Config1.json"


def read_images(inputs):
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    for source in inputs:
        if source.is_dir():
            paths = sorted(
                path for path in source.iterdir()
                if path.is_file() and path.suffix.lower() in extensions
            )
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

    pixels = np.asarray(shaft["points_uv"], dtype=np.float64)
    corners = np.asarray(calibration["corners_uv_ABCD"], dtype=np.float32)
    extrapolated = any(
        cv2.pointPolygonTest(corners, tuple(point), False) < 0
        for point in pixels
    )

    matrix = np.asarray(calibration["H_pixel_to_paper_mm"], dtype=np.float64)
    xy = cv2.perspectiveTransform(pixels.reshape(-1, 1, 2), matrix).reshape(2, 2)
    dx, dy = xy[1] - xy[0]

    return {
        "points_xy_mm": xy.tolist(),
        "angle_deg": float(np.degrees(np.arctan2(dy, dx)) % 180),
        "extrapolated": extrapolated,
    }


def process_frame(frame, args, svm, calibration, dest=None):
    """Return an annotated frame and candidate records. Save stages if dest is set."""
    stages, candidates = segment_frame(
        frame,
        low=args.low,
        high=args.high,
        close_size=args.close_size,
        gain=args.gain,
        min_area=args.min_area,
    )

    if dest is not None:
        for step, (label, image) in enumerate(stages.items(), 1):
            save_image(dest / f"{step:02d}-{label}.png", image)

    if calibration and list(frame.shape[1::-1]) != calibration["image_size_wh"]:
        calibration = None

    if svm is not None:
        from hog_features import extract_hog

    overlay = frame.copy()
    records = []

    for number, candidate in enumerate(candidates, 1):
        x, y, w, h = cv2.boundingRect(candidate.contour)
        crop = crop_rgb(frame, x, y, x + w, y + h)

        if dest is not None:
            save_image(dest / f"candidate-{number}.png", candidate.mask)
            save_image(dest / f"candidate-{number}-rgb.png", crop)

        shaft = candidate.shaft
        paper = paper_measurement(shaft, calibration)
        record = {"candidate": number, "shaft": shaft, "paper": paper}

        label = "candidate"
        color = (255, 200, 0)
        if svm is not None:
            sample = extract_hog(crop).reshape(1, -1).astype(np.float32)
            _, prediction = svm.predict(sample)
            is_bolt = int(prediction.item()) == 1
            label = "screw_or_bolt" if is_bolt else "other"
            color = (0, 200, 0) if is_bolt else (0, 140, 255)
            record["predicted_class"] = label

        angle_text = "no shaft fit"
        summary = [f"Candidate {number}", label]

        if shaft is not None:
            a, b = np.rint(shaft["points_uv"]).astype(int)
            cv2.line(overlay, tuple(a), tuple(b), (255, 255, 0), 2)
            angle_text = f"image {shaft['angle_deg']:.1f} deg"
            summary.append(angle_text)
            if paper is not None:
                angle_text = f"paper {paper['angle_deg']:.1f} deg"
                if paper["extrapolated"]:
                    angle_text += " (extrap.)"
                summary.append(angle_text)
        else:
            summary.append(angle_text)

        cv2.rectangle(overlay, (x, y), (x + w - 1, y + h - 1), color, 2)
        cv2.putText(
            overlay, f"{number}: {label} | {angle_text}",
            (x, max(22, y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, color, 2, cv2.LINE_AA,
        )

        records.append(record)
        if dest is not None:
            print(" | ".join(summary))

    return overlay, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="*")
    parser.add_argument("--source", choices=("files", "realsense"))
    parser.add_argument("--classify", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--low", type=int, default=33)
    parser.add_argument("--high", type=int, default=150)
    parser.add_argument("--close-size", type=int, default=5)
    parser.add_argument("--gain", type=float, default=SHARPENING_GAIN)
    parser.add_argument("--min-area", type=int, default=80)
    args = parser.parse_args()

    # An explicit image path selects file mode, even if INPUT_SOURCE is "realsense".
    source = args.source or ("files" if args.inputs else INPUT_SOURCE)
    if source == "realsense" and args.inputs:
        parser.error("Use --source files when providing image paths.")

    classify = args.classify if args.classify is not None else source == "realsense"
    svm = None
    if classify:
        if not MODEL_PATH.is_file():
            parser.error(f"Could not find the trained SVM: {MODEL_PATH}")
        svm = cv2.ml.SVM_load(str(MODEL_PATH))

    calibration = None
    if source == "files" or USE_PAPER_CALIBRATION_LIVE:
        calibration_path = CODE_DIR / "plane_calibration.json"
        if calibration_path.is_file():
            calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        else:
            print("Image angles only: plane_calibration.json is missing.")

    if source == "realsense":
        from live_camera import run_live

        def annotate(frame):
            return process_frame(frame, args, svm, calibration)

        run_live(PRESET_PATH, annotate)
        return

    run_dir = Path("outputs") / datetime.now().strftime("run-%Y-%m-%d_%H-%M-%S-%f")
    run_dir.mkdir(parents=True)

    for index, (name, frame) in enumerate(read_images(args.inputs or [DEFAULT_IMAGE]), 1):
        dest = run_dir / f"{index:03d}-{name}"
        dest.mkdir()
        if calibration and list(frame.shape[1::-1]) != calibration["image_size_wh"]:
            print(f"{name}: image dimensions differ from calibration; using image angles.")

        overlay, records = process_frame(frame, args, svm, calibration, dest)
        if svm is not None:
            save_image(dest / "classification.png", overlay)

        (dest / "orientation.json").write_text(
            json.dumps(records, indent=2), encoding="utf-8"
        )
        print(f"{dest.resolve()} | {len(records)} candidate(s)")


if __name__ == "__main__":
    main()