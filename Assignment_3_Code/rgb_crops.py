"""Crop an upright box from an original OpenCV color image."""
from math import ceil, floor


def crop_rgb(frame, left, top, right, bottom):
    height, width = frame.shape[:2]
    pad = ceil(0.10 * max(right - left, bottom - top))
    x0, x1 = max(0, floor(left) - pad), min(width, ceil(right) + pad)
    y0, y1 = max(0, floor(top) - pad), min(height, ceil(bottom) + pad)
    if x0 >= x1 or y0 >= y1:
        raise ValueError("Crop has no overlap with image")
    return frame[y0:y1, x0:x1]
