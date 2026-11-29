"""Segment one uint8 BGR frame. All distances and areas are in pixels."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Candidate:
    contour: np.ndarray
    mask: np.ndarray


def segment_frame(frame, *, low=40, high=100, close_size=3, gain=0.5, min_area=80):
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected an 8-bit BGR colour frame")
    if not 0 <= low < high or close_size < 1 or close_size % 2 == 0:
        raise ValueError("Use increasing nonnegative thresholds and a positive odd closing size")
    if gain < 0 or min_area < 1:
        raise ValueError("Use nonnegative gain and positive minimum area")

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    denoised = cv2.medianBlur(gray, 7)
    blurred = cv2.GaussianBlur(denoised, (0, 0), 1.2)
    sharp = cv2.addWeighted(denoised, 1 + gain, blurred, -gain, 0)
    edges = cv2.Canny(sharp, low, high)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    # Flood the outside from a padded border. Only enclosed background stays zero.
    outside = cv2.copyMakeBorder(closed, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(outside, None, (0, 0), 255)
    inside = outside[1:-1, 1:-1] == 0
    outlines, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    overlay = frame.copy()
    combined = np.zeros_like(gray)
    for contour in outlines:
        if cv2.contourArea(contour) < min_area:
            continue
        mask = np.zeros_like(gray)
        cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
        if np.count_nonzero(inside & (mask != 0)) < min_area:
            continue
        candidates.append(Candidate(contour, mask))
        combined |= mask
        cv2.drawContours(overlay, [contour], -1, (0, 220, 0), 2)
        x, y, _, _ = cv2.boundingRect(contour)
        cv2.putText(overlay, str(len(candidates)), (x, max(15, y)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 220, 0), 1, cv2.LINE_AA)
    stages = dict(
        gray=gray,
        denoised=denoised,
        sharpened=sharp,
        edges=edges,
        closed=closed,
        filled=combined,
        overlay=overlay,
    )
    return stages, candidates
