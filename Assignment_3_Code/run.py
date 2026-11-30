"""Segment saved images, measure shaft orientation, and optionally classify candidates."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from rgb_crops import crop_rgb
from segmentation import segment_frame


# Settings to adjust between runs
IMAGE_NAME = "c_13_Color.png"
SHARPENING_GAIN = 8.0

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
DEFAULT_IMAGE = PROJECT_ROOT / "Bolt Images" / "from_Intel_Camera" / IMAGE_NAME
MODEL_PATH = CODE_DIR / "models" / "bolt_hog_svm.xml"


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

    pixels = np.asarray(shaft["points_uv"], dtype=float)
    corners = np.asarray(calibration["corners_uv_ABCD"], dtype=np.float32)
    extrapolated = any(
        cv2.pointPolygonTest(corners, tuple(point), False) < 0
        for point in pixels
    )

    matrix = np.asarray(calibration["H_pixel_to_paper_mm"], dtype=float)
    xy = cv2.perspectiveTransform(pixels.reshape(-1, 1, 2), matrix).reshape(2, 2)
    dx, dy = xy[1] - xy[0]
    angle = float(np.degrees(np.arctan2(dy, dx)) % 180)

    return {
        "points_xy_mm": xy.tolist(),
        "angle_deg": angle,
        "extrapolated": extrapolated,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="*", default=[DEFAULT_IMAGE])
    parser.add_argument("--low", type=int, default=33)
    parser.add_argument("--high", type=int, default=150)
    parser.add_argument("--close-size", type=int, default=5)
    parser.add_argument("--gain", type=float, default=SHARPENING_GAIN)
    parser.add_argument("--min-area", type=int, default=80)
    parser.add_argument("--classify", action="store_true", help="Classify each candidate crop")
    args = parser.parse_args()

    svm = None
    if args.classify:
        if not MODEL_PATH.is_file():
            parser.error(f"Could not find the trained SVM: {MODEL_PATH}")

        from hog_features import extract_hog

        svm = cv2.ml.SVM_load(str(MODEL_PATH))

    calibration_path = CODE_DIR / "plane_calibration.json"
    calibration = None
    if calibration_path.is_file():
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    else:
        print("Image angles only: plane_calibration.json is missing.")

    run_dir = Path("outputs") / datetime.now().strftime("run-%Y-%m-%d_%H-%M-%S-%f")
    run_dir.mkdir(parents=True)

    for index, (name, frame) in enumerate(read_images(args.inputs), 1):
        stages, candidates = segment_frame(
            frame,
            low=args.low,
            high=args.high,
            close_size=args.close_size,
            gain=args.gain,
            min_area=args.min_area,
        )

        dest = run_dir / f"{index:03d}-{name}"
        dest.mkdir()

        for step, (label, image) in enumerate(stages.items(), 1):
            save_image(dest / f"{step:02d}-{label}.png", image)

        active = calibration
        if active and list(frame.shape[1::-1]) != active["image_size_wh"]:
            print(f"{name}: image dimensions differ from calibration; reporting image angles only.")
            active = None

        records = []
        if svm is not None:
            classification_overlay = frame.copy()

        for number, candidate in enumerate(candidates, 1):
            save_image(dest / f"candidate-{number}.png", candidate.mask)

            # The contour locates the object. HOG uses the original camera pixels.
            x, y, w, h = cv2.boundingRect(candidate.contour)
            crop = crop_rgb(frame, x, y, x + w, y + h)
            save_image(dest / f"candidate-{number}-rgb.png", crop)

            paper = paper_measurement(candidate.shaft, active)
            record = {
                "candidate": number,
                "shaft": candidate.shaft,
                "paper": paper,
            }
            summary = [f"Candidate {number}"]

            if svm is not None:
                sample = extract_hog(crop).reshape(1, -1).astype(np.float32)
                _, prediction = svm.predict(sample)

                # train_svm.py assigned 1 to screw_or_bolt and 0 to other.
                is_bolt = int(prediction.item()) == 1
                predicted_class = "screw_or_bolt" if is_bolt else "other"
                record["predicted_class"] = predicted_class
                summary.append(predicted_class)

                color = (0, 200, 0) if is_bolt else (0, 140, 255)
                cv2.rectangle(
                    classification_overlay,
                    (x, y),
                    (x + w - 1, y + h - 1),
                    color,
                    2,
                )
                cv2.putText(
                    classification_overlay,
                    f"{number}: {predicted_class}",
                    (x, max(18, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                    cv2.LINE_AA,
                )

            if candidate.shaft is None:
                summary.append("no shaft fit")
            else:
                summary.append(f"image {candidate.shaft['angle_deg']:.1f} deg")
                if paper is None:
                    summary.append("paper calibration unavailable")
                else:
                    region = "extrapolated" if paper["extrapolated"] else "inside grid"
                    summary.append(f"paper {paper['angle_deg']:.1f} deg ({region})")

            records.append(record)
            print(" | ".join(summary))

        if svm is not None:
            save_image(dest / "classification.png", classification_overlay)

        (dest / "orientation.json").write_text(
            json.dumps(records, indent=2),
            encoding="utf-8",
        )
        print(f"{dest} | {len(candidates)} candidate(s)")


if __name__ == "__main__":
    main()