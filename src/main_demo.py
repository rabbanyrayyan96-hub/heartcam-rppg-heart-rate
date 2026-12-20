"""HeartCam demo: webcam/video ROI tracking, Green/CHROM/POS rPPG, BPM smoothing, live waveform, and plots."""

import argparse
from collections import deque
from pathlib import Path
import time
from typing import Dict, Optional, Sequence

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluate import _iter_video_frames_ffmpeg
from src.face_roi import FaceROIDetector
from src.rppg_methods import SUPPORTED_METHODS, extract_rppg_signal
from src.signal_processing import process_rppg_signal

METHOD_COLORS = {
    "green": "#16a34a",
    "chrom": "#ea580c",
    "pos": "#2563eb",
}

METHOD_BGR = {
    "green": (80, 220, 80),
    "chrom": (40, 140, 255),
    "pos": (255, 160, 40),
}


def draw_live_waveform(
    frame: np.ndarray,
    signal_vals: np.ndarray,
    label: str,
    color_bgr: tuple[int, int, int] = (80, 220, 80),
) -> None:
    """Draw a semi-transparent live rPPG waveform HUD in the bottom-right corner."""
    if signal_vals.size < 4:
        return
    h, w = frame.shape[:2]
    box_w = min(260, w - 32)
    box_h = 88
    x0 = w - box_w - 16
    y0 = h - box_h - 36
    if x0 < 0 or y0 < 0:
        return

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (20, 20, 25), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x0 + box_w, y0 + box_h), (120, 120, 130), 1)

    tail = signal_vals[-min(150, signal_vals.size) :]
    vmin, vmax = float(np.min(tail)), float(np.max(tail))
    span = max(vmax - vmin, 1e-6)
    xs = np.linspace(x0 + 8, x0 + box_w - 8, tail.size).astype(np.int32)
    ys = (y0 + box_h - 10 - ((tail - vmin) / span) * (box_h - 30)).astype(np.int32)
    pts = np.column_stack([xs, ys]).reshape(-1, 1, 2)
    cv2.polylines(frame, [pts], isClosed=False, color=color_bgr, thickness=2, lineType=cv2.LINE_AA)

    cv2.putText(
        frame,
        f"Live rPPG ({label.upper()})",
        (x0 + 8, y0 + 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )


def save_analysis_plots(
    result: dict,
    fps: float,
    output_dir: Path,
    prefix: str = "rppg_green",
    method_label: str = "Green",
) -> Path:
    """Save raw vs filtered rPPG signal and FFT power spectrum as PNG."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / f"{prefix}_analysis.png"

    raw = result["raw"]
    filtered = result["filtered"]
    freqs = result["freqs"]
    power = result["power"]
    bpm = float(result["bpm"])

    t = np.arange(len(raw)) / fps

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)

    axes[0].plot(t, raw - np.mean(raw), color="#94a3b8", alpha=0.8, label=f"Raw {method_label} (zero-mean)")
    axes[0].plot(
        t,
        filtered,
        color=METHOD_COLORS.get(method_label.lower(), "#16a34a"),
        linewidth=1.6,
        label="Bandpass Filtered (0.7–4.0 Hz)",
    )
    axes[0].set_title(f"HeartCam rPPG Signal ({method_label}) — Estimated HR: {bpm:.1f} BPM")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)

    mask = (freqs >= 0.5) & (freqs <= 4.5)
    if np.any(mask):
        bpm_axis = freqs[mask] * 60.0
        axes[1].plot(bpm_axis, power[mask], color="#2563eb", linewidth=1.6)
        if bpm > 0:
            axes[1].axvline(bpm, color="#dc2626", linestyle="--", label=f"Peak: {bpm:.1f} BPM")
            axes[1].legend(loc="upper right")
    axes[1].set_title("FFT Power Spectrum")
    axes[1].set_xlabel("Heart Rate (BPM)")
    axes[1].set_ylabel("Power")
    axes[1].grid(True, alpha=0.3)

    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def save_comparison_plots(
    results: Dict[str, dict],
    fps: float,
    output_dir: Path,
    prefix: str = "rppg_comparison",
) -> Path:
    """Save side-by-side waveform and FFT spectrum comparison for Green, CHROM, and POS."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / f"{prefix}_analysis.png"

    methods = [m for m in SUPPORTED_METHODS if m in results]
    n_rows = len(methods)
    fig, axes = plt.subplots(n_rows, 2, figsize=(13, 3.2 * n_rows), constrained_layout=True)
    if n_rows == 1:
        axes = np.array([axes])

    for idx, method in enumerate(methods):
        res = results[method]
        filtered = res["filtered"]
        freqs = res["freqs"]
        power = res["power"]
        bpm = float(res["bpm"])
        t = np.arange(len(filtered)) / fps
        color = METHOD_COLORS.get(method, "#16a34a")

        axes[idx, 0].plot(t, filtered, color=color, linewidth=1.5)
        axes[idx, 0].set_title(f"{method.upper()} — Filtered rPPG ({bpm:.1f} BPM)")
        axes[idx, 0].set_xlabel("Time (s)")
        axes[idx, 0].set_ylabel("Amplitude")
        axes[idx, 0].grid(True, alpha=0.3)

        mask = (freqs >= 0.5) & (freqs <= 4.5)
        if np.any(mask):
            bpm_axis = freqs[mask] * 60.0
            axes[idx, 1].plot(bpm_axis, power[mask], color=color, linewidth=1.5)
            if bpm > 0:
                axes[idx, 1].axvline(bpm, color="#dc2626", linestyle="--", label=f"Peak: {bpm:.1f} BPM")
                axes[idx, 1].legend(loc="upper right")
        axes[idx, 1].set_title(f"{method.upper()} — FFT Power Spectrum")
        axes[idx, 1].set_xlabel("Heart Rate (BPM)")
        axes[idx, 1].set_ylabel("Power")
        axes[idx, 1].grid(True, alpha=0.3)

    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def run_demo(
    source: str = "0",
    method: str = "all",
    window_sec: float = 10.0,
    max_duration: Optional[float] = None,
    output_dir: Path = Path("outputs"),
    no_display: bool = False,
) -> None:
    """Run HeartCam rPPG demo on webcam index or video file."""
    import shutil

    is_avi_file = (
        not source.isdigit()
        and Path(source).suffix.lower() == ".avi"
        and shutil.which("ffmpeg") is not None
        and shutil.which("ffprobe") is not None
    )

    cap = None
    ffmpeg_iter = None
    if is_avi_file:
        ffmpeg_iter, fps = _iter_video_frames_ffmpeg(Path(source))
    else:
        cap_source: int | str = int(source) if source.isdigit() else source
        cap = cv2.VideoCapture(cap_source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1.0 or fps > 120.0:
            fps = 30.0

    active_methods: Sequence[str] = (
        SUPPORTED_METHODS if method.lower() == "all" else (method.lower(),)
    )

    detector = FaceROIDetector()
    max_samples = max(30, int(window_sec * fps))
    min_samples = max(30, int(4.0 * fps))
    rgb_buffer: deque[np.ndarray] = deque(maxlen=max_samples)
    bpm_history: Dict[str, deque[float]] = {m: deque(maxlen=7) for m in SUPPORTED_METHODS}

    last_results: Dict[str, dict] = {}
    last_snapshot: Optional[np.ndarray] = None
    start_time = time.time()
    frame_count = 0

    try:
        while True:
            if ffmpeg_iter is not None:
                try:
                    frame = next(ffmpeg_iter)
                except StopIteration:
                    break
            else:
                assert cap is not None
                ret, frame = cap.read()
                if not ret:
                    break
            frame_count += 1

            face_box = detector.detect_face(frame)
            roi_boxes = detector.get_roi_boxes(face_box) if face_box else None

            if roi_boxes is not None:
                rgb_mean = detector.extract_rgb_mean(frame, roi_boxes)
                if rgb_mean is not None:
                    rgb_buffer.append(rgb_mean)

            if len(rgb_buffer) >= min_samples:
                rgb_arr = np.array(rgb_buffer)
                last_results = {}
                for m in active_methods:
                    sig = extract_rppg_signal(rgb_arr, method=m, fps=fps)
                    res = process_rppg_signal(sig, fps=fps)
                    if res["bpm"] > 0:
                        bpm_history[m].append(float(res["bpm"]))
                        res["smooth_bpm"] = float(np.median(bpm_history[m]))
                    else:
                        res["smooth_bpm"] = 0.0
                    last_results[m] = res

            display = detector.draw_overlays(frame.copy(), face_box, roi_boxes)
            elapsed = max(1e-3, time.time() - start_time)
            live_fps = frame_count / elapsed

            if last_results:
                y_pos = 32
                for m in active_methods:
                    bpm_val = float(last_results[m].get("smooth_bpm", last_results[m]["bpm"]))
                    cv2.putText(
                        display,
                        f"{m.upper():5s}: {bpm_val:5.1f} BPM",
                        (16, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        METHOD_BGR.get(m, (0, 255, 255)),
                        2,
                        cv2.LINE_AA,
                    )
                    y_pos += 30

                wave_method = "pos" if "pos" in last_results else next(iter(last_results))
                draw_live_waveform(
                    display,
                    last_results[wave_method]["filtered"],
                    label=wave_method,
                    color_bgr=METHOD_BGR.get(wave_method, (80, 220, 80)),
                )
            else:
                cv2.putText(
                    display,
                    f"Collecting signal... ({len(rgb_buffer)}/{min_samples})",
                    (16, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.putText(
                display,
                f"FPS: {live_fps:.1f} | [1]Green [2]CHROM [3]POS [4]All [s]Save [q]Quit",
                (16, display.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            last_snapshot = display

            if not no_display:
                cv2.imshow("HeartCam - rPPG (Green / CHROM / POS)", display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("1"):
                    active_methods = ("green",)
                elif key == ord("2"):
                    active_methods = ("chrom",)
                elif key == ord("3"):
                    active_methods = ("pos",)
                elif key == ord("4"):
                    active_methods = SUPPORTED_METHODS
                elif key == ord("s") and last_results:
                    output_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(output_dir / "roi_snapshot.png"), display)
                    if len(last_results) > 1:
                        plot_path = save_comparison_plots(last_results, fps, output_dir)
                    else:
                        only_m = next(iter(last_results))
                        plot_path = save_analysis_plots(
                            last_results[only_m],
                            fps,
                            output_dir,
                            prefix=f"rppg_{only_m}",
                            method_label=only_m.upper(),
                        )
                    print(f"Saved snapshot and plot to {plot_path}")

            if max_duration is not None and (time.time() - start_time) >= max_duration:
                break
    finally:
        if cap is not None:
            cap.release()
        if not no_display:
            cv2.destroyAllWindows()

    if last_results:
        output_dir.mkdir(parents=True, exist_ok=True)
        if last_snapshot is not None:
            cv2.imwrite(str(output_dir / "roi_snapshot.png"), last_snapshot)
        if len(last_results) > 1:
            plot_path = save_comparison_plots(last_results, fps, output_dir)
        else:
            only_m = next(iter(last_results))
            plot_path = save_analysis_plots(
                last_results[only_m],
                fps,
                output_dir,
                prefix=f"rppg_{only_m}",
                method_label=only_m.upper(),
            )
        for m, res in last_results.items():
            bpm_out = float(res.get("smooth_bpm", res["bpm"]))
            print(f"Estimated BPM ({m.upper()}): {bpm_out:.1f}")
        print(f"Saved analysis plot: {plot_path}")
    else:
        print("Not enough face frames collected to estimate BPM.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HeartCam rPPG Demo (Green, CHROM, POS)")
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam index (e.g. 0) or path to video file",
    )
    parser.add_argument(
        "--method",
        default="all",
        choices=["green", "chrom", "pos", "all"],
        help="rPPG method to run (default: all)",
    )
    parser.add_argument(
        "--window",
        type=float,
        default=10.0,
        help="Sliding window length in seconds (default: 10.0)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional max capture duration in seconds",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory to save snapshot and matplotlib plots",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without OpenCV GUI window",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_demo(
        source=args.source,
        method=args.method,
        window_sec=args.window,
        max_duration=args.duration,
        output_dir=args.output_dir,
        no_display=args.no_display,
    )
