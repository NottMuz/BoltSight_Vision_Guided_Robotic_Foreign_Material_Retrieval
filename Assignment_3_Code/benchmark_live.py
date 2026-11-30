"""Compare BoltSight live processing with HOG/SVM classification off and on."""

import csv
from datetime import datetime
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np

from live_camera import run_live
from run import MODEL_PATH, PRESET_PATH, process_frame


PAIRS = 5
WARMUP_FRAMES = 30
MEASURED_FRAMES = 300

# Match the settings used in your still-image and live experiments.
SETTINGS = SimpleNamespace(
    low=33,
    high=150,
    close_size=5,
    gain=8.0,
    min_area=80,
)


class BenchmarkComplete(Exception):
    """Signal that all trials finished so run_live can close the camera."""


def plot_results(summaries, destination):
    import matplotlib.pyplot as plt

    metrics = [
        ("median_ms", "Median processing time (ms)"),
        ("p95_ms", "95th-percentile processing time (ms)"),
        ("processed_fps", "Observed throughput (frames/s)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (metric, title) in zip(axes, metrics):
        for pair in range(1, PAIRS + 1):
            rows = {r["mode"]: r for r in summaries if r["pair"] == pair}
            ax.plot(
                [0, 1], [rows["off"][metric], rows["on"][metric]],
                marker="o", label=f"Pair {pair}",
            )
        ax.set_xticks([0, 1], ["SVM off", "SVM on"])
        ax.set_ylabel(title)
        ax.set_xlim(-0.2, 1.2)
        ax.grid(axis="y", alpha=0.3)

    axes[-1].legend(fontsize=8)
    fig.suptitle("BoltSight live runtime at 1920 × 1080")
    fig.tight_layout()
    fig.savefig(destination, dpi=200)
    plt.close(fig)


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model missing: {MODEL_PATH}")
    svm = cv2.ml.SVM_load(str(MODEL_PATH))

    # Alternating the order reduces the chance that one mode always benefits
    # from running first or always encounters a warmer computer.
    schedule = []
    for pair in range(1, PAIRS + 1):
        order = ("off", "on") if pair % 2 else ("on", "off")
        schedule.extend((pair, mode) for mode in order)

    output = (
        Path(__file__).resolve().parent / "outputs"
        / datetime.now().strftime("benchmark-%Y-%m-%d_%H-%M-%S-%f")
    )
    output.mkdir(parents=True)
    print(f"Saving benchmark results to {output}", flush=True)

    summaries = []
    trial_index = 0
    frames_seen = 0
    timings = []
    counts = []
    trial_start = None

    with (
        (output / "frames.csv").open("w", newline="", encoding="utf-8") as frame_file,
        (output / "trials.csv").open("w", newline="", encoding="utf-8") as trial_file,
    ):
        frame_writer = csv.writer(frame_file)
        frame_writer.writerow(["pair", "mode", "frame", "processing_ms", "candidates"])

        fields = [
            "pair", "mode", "frames", "median_ms", "p95_ms",
            "mean_candidates", "processed_fps",
        ]
        trial_writer = csv.DictWriter(trial_file, fieldnames=fields)
        trial_writer.writeheader()

        def benchmark_frame(frame):
            nonlocal trial_index, frames_seen, trial_start

            # Callback entry is a consistent boundary between processed frames.
            # This includes preview work and camera waits in the throughput metric.
            arrival = perf_counter()

            if len(timings) == MEASURED_FRAMES:
                pair, mode = schedule[trial_index]
                summary = {
                    "pair": pair,
                    "mode": mode,
                    "frames": len(timings),
                    "median_ms": float(np.median(timings)),
                    "p95_ms": float(np.percentile(timings, 95)),
                    "mean_candidates": float(np.mean(counts)),
                    "processed_fps": len(timings) / (arrival - trial_start),
                }

                # Write between trials, outside the measured interval.
                for i, (ms, count) in enumerate(zip(timings, counts), 1):
                    frame_writer.writerow([pair, mode, i, ms, count])
                trial_writer.writerow(summary)
                frame_file.flush()
                trial_file.flush()
                summaries.append(summary)

                print(
                    f"Pair {pair} | SVM {mode} | "
                    f"median {summary['median_ms']:.1f} ms | "
                    f"p95 {summary['p95_ms']:.1f} ms | "
                    f"{summary['processed_fps']:.1f} FPS",
                    flush=True,
                )

                trial_index += 1
                if trial_index == len(schedule):
                    raise BenchmarkComplete

                timings.clear()
                counts.clear()
                frames_seen = 0
                trial_start = None

            pair, mode = schedule[trial_index]
            if frames_seen == 0:
                print(f"Starting pair {pair}, SVM {mode}", flush=True)

            measuring = frames_seen >= WARMUP_FRAMES
            if measuring and trial_start is None:
                trial_start = arrival

            model = svm if mode == "on" else None
            start = perf_counter()
            overlay, records = process_frame(frame, SETTINGS, model, calibration=None)
            elapsed_ms = (perf_counter() - start) * 1000

            if measuring:
                timings.append(elapsed_ms)
                counts.append(len(records))

            frames_seen += 1
            return overlay, records

        try:
            run_live(PRESET_PATH, benchmark_frame)
        except BenchmarkComplete:
            pass

    if len(summaries) == len(schedule):
        plot_results(summaries, output / "runtime_comparison.png")
        print(f"Complete: {output}", flush=True)
    else:
        print(f"Stopped early. Saved {len(summaries)} complete trials in {output}.")


if __name__ == "__main__":
    main()