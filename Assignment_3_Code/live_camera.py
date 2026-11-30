"""Load a D435i camera preset and display annotated live RGB frames."""

from time import perf_counter

import cv2
import numpy as np


WIDTH = 1920
HEIGHT = 1080
CAMERA_FPS = 30
WINDOW = "BoltSight Live | Q or Esc to quit"


def run_live(preset_path, annotate):
    """Pass each live BGR frame to annotate() and display its returned overlay."""
    import pyrealsense2 as rs

    if not preset_path.is_file():
        raise FileNotFoundError(f"Camera preset missing: {preset_path}")

    preset_text = preset_path.read_text(encoding="utf-8-sig")

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(
        rs.stream.color,
        WIDTH,
        HEIGHT,
        rs.format.bgr8,
        CAMERA_FPS,
    )

    try:
        profile = config.resolve(rs.pipeline_wrapper(pipeline))
    except RuntimeError as exc:
        raise RuntimeError(
            f"Could not resolve a RealSense RGB stream at {WIDTH}x{HEIGHT}, "
            f"{CAMERA_FPS} FPS. Close RealSense Viewer and check the USB "
            f"connection and supported color profiles. SDK message: {exc}"
        ) from exc

    device = profile.get_device()
    name = device.get_info(rs.camera_info.name)
    serial = device.get_info(rs.camera_info.serial_number)
    config.enable_device(serial)

    advanced = rs.rs400_advanced_mode(device)
    if not advanced.is_enabled():
        raise RuntimeError(
            f"Advanced Mode is disabled on {name}. Enable it in RealSense "
            "Viewer, wait for the camera to reconnect, close Viewer, and rerun."
        )

    try:
        advanced.load_json(preset_text)
    except RuntimeError as exc:
        raise RuntimeError(
            f"{name} could not load {preset_path.name}. SDK message: {exc}"
        ) from exc

    print(f"Loaded preset: {preset_path}")
    print(f"Camera: {name} | serial {serial}")

    try:
        pipeline.start(config)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Preset loaded, but RGB streaming could not start. SDK message: {exc}"
        ) from exc

    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1120, 630)

        print(f"Live RGB: {WIDTH}x{HEIGHT} at {CAMERA_FPS} FPS requested.")
        print("Click the preview and press Q or Esc to quit.")

        previous = perf_counter()
        fps = None

        while True:
            frames = pipeline.wait_for_frames(5000)
            color = frames.get_color_frame()
            if not color:
                continue

            frame = np.asanyarray(color.get_data())
            overlay, records = annotate(frame)

            # Smooth the displayed FPS so it is readable during the live demo.
            now = perf_counter()
            instant_fps = 1.0 / max(now - previous, 1e-6)
            fps = instant_fps if fps is None else 0.9 * fps + 0.1 * instant_fps
            previous = now

            cv2.putText(
                overlay,
                f"{fps:.1f} processed FPS | {len(records)} candidates",
                (15, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(WINDOW, overlay)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break

            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()