"""Segment one uint8 BGR frame. All distances and areas are in pixels."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Candidate:
    contour: np.ndarray
    mask: np.ndarray
    shaft: dict = None


def fit_shaft(mask):
    """Return two image points and clockwise axial angle, or None for a weak fit."""
    rows, cols = np.nonzero(mask)
    if len(rows) < 12:
        return None
    points = np.column_stack((cols, rows))
    center = points.mean(axis=0)
    values, axes = np.linalg.eigh(np.cov(points.T))
    if values[1] < 2 * values[0]:
        return None
    axis = axes[:, 1]
    normal = axes[:, 0]
    along = (points - center) @ axis
    across = (points - center) @ normal
    # Sample narrow cross-sectional strips, discarding the extreme ends.
    span = np.ptp(along)
    stations = np.linspace(along.min() + .08 * span, along.max() - .08 * span, 25)
    widths = []
    midpoints = []
    for station in stations:
        strip = across[np.abs(along - station) <= max(1., span / 100)]
        if strip.size < 2:
            widths.append(np.nan)
            midpoints.append(center)
            continue
        left, right = strip.min(), strip.max()
        widths.append(right - left + 1)
        midpoints.append(center + station * axis + (left + right) / 2 * normal)
    widths = np.asarray(widths)
    valid = widths[np.isfinite(widths)]
    if valid.size < 8:
        return None
    typical = np.median(valid)
    consistent = np.abs(widths - typical) <= max(2., .22 * typical)
    # A contiguous run avoids fitting across a head or an interrupted shaft.
    indices = np.flatnonzero(consistent)
    if not indices.size:
        return None
    runs = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
    run = max(runs, key=len)
    if len(run) < 8 or np.ptp(stations[run]) < typical:
        return None
    samples = np.asarray(midpoints)[run]
    origin = samples.mean(axis=0)
    _, _, directions = np.linalg.svd(samples - origin, full_matrices=False)
    direction = directions[0]
    positions = (samples - origin) @ direction
    endpoints = origin + np.outer([positions.min(), positions.max()], direction)
    angle = float(np.degrees(np.arctan2(direction[1], direction[0])) % 180)
    return dict(points_uv=endpoints.tolist(), angle_deg=angle)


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
    shaft_overlay = frame.copy()
    combined = np.zeros_like(gray)
    for contour in outlines:
        if cv2.contourArea(contour) < min_area:
            continue
        mask = np.zeros_like(gray)
        cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
        if np.count_nonzero(inside & (mask != 0)) < min_area:
            continue
        shaft = fit_shaft(mask)
        candidates.append(Candidate(contour, mask, shaft))
        x, y, _, _ = cv2.boundingRect(contour)
        label = f"{len(candidates)}: no fit"
        if shaft is not None:
            a, b = np.rint(shaft["points_uv"]).astype(int)
            cv2.line(shaft_overlay, tuple(a), tuple(b), (0, 220, 0), 2, cv2.LINE_AA)
            label = f"{len(candidates)}: {shaft['angle_deg']:.1f} deg"
        cv2.putText(shaft_overlay, label, (x, max(16, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 40, 200), 1, cv2.LINE_AA)
        combined |= mask
        cv2.drawContours(overlay, [contour], -1, (0, 220, 0), 2)
        x, y, _, _ = cv2.boundingRect(contour)
        cv2.putText(overlay, str(len(candidates)), (x, max(15, y)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 220, 0), 1, cv2.LINE_AA)
    stages = dict(gray=gray, denoised=denoised, sharpened=sharp, edges=edges, closed=closed,
                  filled=combined, overlay=overlay, shaft_centerlines=shaft_overlay)
    return stages, candidates
