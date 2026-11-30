"""Calculate the BoltSight color-pixel to paper-millimetre homography."""
import json
from pathlib import Path

import cv2
import numpy as np

# Rows correspond to A, B, C, D. Use the native 1920 x 1080 color frame.
PIXELS = np.float32([(447, 595), (1607, 595), (1396, 74), (655, 86)])
PAPER_MM = np.float32([(0, 0), (156, 0), (156, 145), (0, 145)])

# Optional independent check: enter the pixel you measure at 8 squares
# right and 7 squares up from A, for example as a tuple (u, v).
CHECK_PIXEL = (1020, 303)


def transform_point(matrix, point):
    pixel = np.asarray(point, dtype=float).reshape(1, 1, 2)
    return cv2.perspectiveTransform(pixel, matrix)[0, 0]


def main():
    matrix = cv2.getPerspectiveTransform(PIXELS, PAPER_MM)
    path = Path(__file__).with_name("plane_calibration.json")
    calibration = {
        "image_size_wh": [1920, 1080],
        "corners_uv_ABCD": PIXELS.tolist(),
        "corners_xy_mm_ABCD": PAPER_MM.tolist(),
        "H_pixel_to_paper_mm": matrix.tolist(),
    }
    path.write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    print(f"Saved {path}")
    print(matrix)
    for name, pixel in zip("ABCD", PIXELS):
        x, y = transform_point(matrix, pixel)
        print(f"{name}: ({x:.2f}, {y:.2f}) mm")

    if CHECK_PIXEL is not None:
        measured = transform_point(matrix, CHECK_PIXEL)
        expected = np.array([8 * 156 / 16, 7 * 145 / 15])
        print(f"Check point in mm: {measured.round(2)}; expected {expected.round(2)}")
        print(f"Position error: {np.linalg.norm(measured - expected):.2f} mm")


if __name__ == "__main__":
    main()
