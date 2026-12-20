"""HeartCam evaluation & chart generator (UBFC-rPPG, Custom Oximeter CSV, and Synthetic Benchmark)."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
from typing import Dict, Iterator, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.face_roi import FaceROIDetector
from src.rppg_methods import SUPPORTED_METHODS, extract_rppg_signal
from src.signal_processing import process_rppg_signal

METHOD_COLORS = {
    "green": "#16a34a",
    "chrom": "#ea580c",
    "pos": "#2563eb",
}


def load_ubfc_ground_truth(gt_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load UBFC-rPPG ground truth (UBFC-1 gtdump.xmp or UBFC-2 ground_truth.txt) -> (hr_bpm, timestamps_sec)."""
    if gt_path.suffix.lower() == ".xmp":
        # UBFC-1 format: CSV columns -> timestamp_ms, hr_bpm, spo2, ppg_val
        raw = np.loadtxt(gt_path, delimiter=",")
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        ts_sec = raw[:, 0].astype(np.float64) / 1000.0
        hr = raw[:, 1].astype(np.float64)
        return hr, ts_sec

    raw = np.loadtxt(gt_path)
    if raw.ndim == 1:
        return raw, np.arange(raw.size, dtype=np.float64) / 30.0
    # Standard UBFC-2 format: 3 rows x N columns (row 0: PPG, row 1: HR, row 2: timestamp)
    if raw.shape[0] <= 4 and raw.shape[1] > raw.shape[0]:
        hr = raw[1] if raw.shape[0] >= 2 else raw[0]
        ts = raw[2] if raw.shape[0] >= 3 else np.arange(hr.size, dtype=np.float64) / 30.0
        return hr.astype(np.float64), ts.astype(np.float64)
    # Fallback transposed format: N rows x 3 columns
    hr = raw[:, 1] if raw.shape[1] >= 2 else raw[:, 0]
    ts = raw[:, 2] if raw.shape[1] >= 3 else np.arange(hr.size, dtype=np.float64) / 30.0
    return hr.astype(np.float64), ts.astype(np.float64)


def _find_ubfc_gt_file(folder: Path) -> Optional[Path]:
    """Return ground_truth.txt (UBFC-2) or gtdump.xmp / *.xmp (UBFC-1) inside folder."""
    for name in ("ground_truth.txt", "gtdump.xmp"):
        candidate = folder / name
        if candidate.exists():
            return candidate
    xmp_files = sorted(folder.glob("*.xmp"))
    return xmp_files[0] if xmp_files else None


def _iter_video_frames_ffmpeg(video_path: Path) -> Tuple[Iterator[np.ndarray], float]:
    """Stream lossless BGR24 frames via ffmpeg (avoids OpenCV 5 rawvideo AVI segfault)."""
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate",
            "-of",
            "json",
            str(video_path),
        ],
        text=True,
    )
    stream = json.loads(probe)["streams"][0]
    w, h = int(stream["width"]), int(stream["height"])
    num, den = stream["r_frame_rate"].split("/")
    fps = float(num) / float(den) if float(den) != 0 else 30.0
    if fps <= 1.0 or fps > 120.0:
        fps = 30.0

    frame_bytes = w * h * 3

    def _gen() -> Iterator[np.ndarray]:
        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert proc.stdout is not None
        try:
            while True:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                yield np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3))
        finally:
            proc.stdout.close()
            proc.wait()

    return _gen(), fps


def extract_video_rgb_series(
    video_path: Path,
    detector: FaceROIDetector,
    show_window: bool = False,
    snapshot_path: Optional[Path] = None,
) -> Tuple[np.ndarray, float]:
    """Extract (N, 3) RGB time-series from face ROIs across a video file."""
    use_ffmpeg = (
        video_path.suffix.lower() == ".avi"
        and shutil.which("ffmpeg") is not None
        and shutil.which("ffprobe") is not None
    )

    rgb_frames: List[np.ndarray] = []
    last_rgb: Optional[np.ndarray] = None
    saved_snapshot = False
    frame_idx = 0

    def _process_frame(frame: np.ndarray, fps_val: float) -> bool:
        nonlocal last_rgb, saved_snapshot, frame_idx
        frame_idx += 1
        face_box = detector.detect_face(frame)
        rois = detector.get_roi_boxes(face_box) if face_box is not None else None
        if rois is not None:
            rgb = detector.extract_rgb_mean(frame, rois)
            if rgb is not None:
                last_rgb = rgb
                rgb_frames.append(rgb)
        elif last_rgb is not None:
            rgb_frames.append(last_rgb.copy())

        if snapshot_path is not None and not saved_snapshot and face_box is not None and frame_idx >= 30:
            snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            vis = detector.draw_overlays(frame.copy(), face_box, rois)
            cv2.putText(
                vis,
                f"ROI Check | Frame {frame_idx} ({frame_idx / fps_val:.1f}s)",
                (16, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imwrite(str(snapshot_path), vis)
            saved_snapshot = True

        if show_window:
            vis = detector.draw_overlays(frame.copy(), face_box, rois)
            status = "Face OK" if face_box is not None else "NO FACE DETECTED"
            color = (0, 255, 120) if face_box is not None else (0, 0, 255)
            cv2.putText(
                vis,
                f"{video_path.name} | Frame {frame_idx} ({frame_idx / fps_val:.1f}s) | {status}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                color,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                vis,
                "Press [q] to close preview & continue",
                (12, vis.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow("HeartCam Evaluation - Face & ROI Preview", vis)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                return False
        return True

    if use_ffmpeg:
        frames_iter, fps = _iter_video_frames_ffmpeg(video_path)
        for frame in frames_iter:
            if not _process_frame(frame, fps):
                break
    else:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1.0 or fps > 120.0:
            fps = 30.0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if not _process_frame(frame, fps):
                    break
        finally:
            cap.release()

    if show_window:
        cv2.destroyAllWindows()

    if not rgb_frames:
        return np.empty((0, 3), dtype=np.float64), fps
    return np.asarray(rgb_frames, dtype=np.float64), fps


def predict_video_bpm_all_methods(
    rgb_series: np.ndarray,
    fps: float,
    window_sec: float = 10.0,
    step_sec: float = 2.0,
) -> Dict[str, float]:
    """Compute robust median BPM across sliding windows for Green, CHROM, and POS."""
    n = rgb_series.shape[0]
    win_len = max(30, int(round(window_sec * fps)))
    step_len = max(1, int(round(step_sec * fps)))

    preds: Dict[str, float] = {}
    for method in SUPPORTED_METHODS:
        if n <= win_len:
            sig = extract_rppg_signal(rgb_series, method=method, fps=fps)
            res = process_rppg_signal(sig, fps=fps)
            preds[method] = float(res["bpm"])
        else:
            win_bpms = []
            for start in range(0, n - win_len + 1, step_len):
                seg = rgb_series[start : start + win_len]
                sig = extract_rppg_signal(seg, method=method, fps=fps)
                res = process_rppg_signal(sig, fps=fps)
                if res["bpm"] > 0:
                    win_bpms.append(float(res["bpm"]))
            preds[method] = float(np.median(win_bpms)) if win_bpms else 0.0
    return preds


def compute_metrics(gt: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, Pearson r, and mean accuracy (%)."""
    gt_arr = np.asarray(gt, dtype=np.float64)
    pred_arr = np.asarray(pred, dtype=np.float64)
    diff = pred_arr - gt_arr
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    if gt_arr.size >= 2 and np.std(gt_arr) > 1e-8 and np.std(pred_arr) > 1e-8:
        pearson_r = float(np.corrcoef(gt_arr, pred_arr)[0, 1])
    else:
        pearson_r = 0.0
    accuracy = float(np.mean(np.maximum(0.0, 1.0 - np.abs(diff) / np.maximum(gt_arr, 1e-8))) * 100.0)
    return {
        "mae": mae,
        "rmse": rmse,
        "pearson_r": pearson_r,
        "accuracy_pct": accuracy,
    }


def save_evaluation_artifacts(
    records: List[dict],
    output_dir: Path,
    prefix: str,
    title_suffix: str,
) -> Dict[str, Path]:
    """Save CSV tables and 3 publication-ready evaluation charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    gt_vals = np.array([r["gt_bpm"] for r in records], dtype=np.float64)

    summary_rows = []
    metrics_by_method: Dict[str, Dict[str, float]] = {}
    for m in SUPPORTED_METHODS:
        pred_vals = np.array([r[m] for r in records], dtype=np.float64)
        met = compute_metrics(gt_vals, pred_vals)
        metrics_by_method[m] = met
        summary_rows.append({"method": m.upper(), **met})

    # 1. Save CSVs
    summary_csv = output_dir / f"{prefix}_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["method", "mae", "rmse", "pearson_r", "accuracy_pct"]
        )
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})

    details_csv = output_dir / f"{prefix}_details.csv"
    with details_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["sample", "scenario", "gt_bpm", "green", "chrom", "pos"]
        )
        writer.writeheader()
        for r in records:
            writer.writerow({
                "sample": r["sample"],
                "scenario": r["scenario"],
                "gt_bpm": f"{r['gt_bpm']:.2f}",
                "green": f"{r['green']:.2f}",
                "chrom": f"{r['chrom']:.2f}",
                "pos": f"{r['pos']:.2f}",
            })

    # 2. Chart 1: Metrics Bar Comparison (MAE, RMSE, Pearson r)
    bar_path = output_dir / f"{prefix}_metrics_bar.png"
    methods_upper = [m.upper() for m in SUPPORTED_METHODS]
    colors = [METHOD_COLORS[m] for m in SUPPORTED_METHODS]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), constrained_layout=True)
    fig.suptitle(f"HeartCam Evaluation Metrics — {title_suffix}", fontsize=13, fontweight="bold")

    chart_specs = [
        ("mae", "MAE (BPM) — Lower is Better", "BPM"),
        ("rmse", "RMSE (BPM) — Lower is Better", "BPM"),
        ("pearson_r", "Pearson Correlation (r) — Higher is Better", "r"),
    ]
    for ax, (key, subtitle, ylabel) in zip(axes, chart_specs):
        vals = [metrics_by_method[m][key] for m in SUPPORTED_METHODS]
        bars = ax.bar(methods_upper, vals, color=colors, width=0.55, edgecolor="#1e293b")
        ax.set_title(subtitle, fontsize=10.5)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        if key == "pearson_r":
            ax.set_ylim(min(-0.1, min(vals) - 0.1), 1.12)
        else:
            ax.set_ylim(0, max(vals) * 1.22 + 1.0)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + (0.03 if key == "pearson_r" else max(vals) * 0.03 + 0.2),
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )
    fig.savefig(bar_path, dpi=150)
    plt.close(fig)

    # 3. Chart 2: Predicted vs Ground Truth Scatter Plots
    scatter_path = output_dir / f"{prefix}_scatter.png"
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), constrained_layout=True)
    fig.suptitle(f"Predicted vs Ground Truth BPM — {title_suffix}", fontsize=13, fontweight="bold")

    all_vals = np.concatenate([gt_vals] + [np.array([r[m] for r in records]) for m in SUPPORTED_METHODS])
    lo = max(35.0, float(np.min(all_vals)) - 5.0)
    hi = min(220.0, float(np.max(all_vals)) + 5.0)

    for ax, m in zip(axes, SUPPORTED_METHODS):
        pred_vals = np.array([r[m] for r in records], dtype=np.float64)
        met = metrics_by_method[m]
        ax.scatter(gt_vals, pred_vals, color=METHOD_COLORS[m], s=55, alpha=0.85, edgecolors="#0f172a")
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="#64748b", linewidth=1.2, label="Ideal (y = x)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{m.upper()} (MAE={met['mae']:.2f}, r={met['pearson_r']:.2f})")
        ax.set_xlabel("Ground Truth BPM")
        ax.set_ylabel("Predicted BPM")
        ax.legend(loc="upper left", fontsize=8.5)
        ax.grid(True, alpha=0.3)
    fig.savefig(scatter_path, dpi=150)
    plt.close(fig)

    # 4. Chart 3: Per-Sample BPM Comparison
    per_sample_path = output_dir / f"{prefix}_per_sample.png"
    labels = [r["sample"] for r in records]
    x = np.arange(len(records))

    fig, ax = plt.subplots(figsize=(max(10, len(records) * 0.7), 5.0), constrained_layout=True)
    ax.plot(x, gt_vals, color="#0f172a", marker="o", linewidth=2.2, label="Ground Truth")
    for m in SUPPORTED_METHODS:
        pred_vals = [r[m] for r in records]
        ax.plot(x, pred_vals, color=METHOD_COLORS[m], marker="s", linestyle="--", linewidth=1.5, label=m.upper())
    ax.set_title(f"Per-Sample BPM Comparison — {title_suffix}", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Heart Rate (BPM)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.savefig(per_sample_path, dpi=150)
    plt.close(fig)

    return {
        "summary_csv": summary_csv,
        "details_csv": details_csv,
        "metrics_bar": bar_path,
        "scatter": scatter_path,
        "per_sample": per_sample_path,
    }


def evaluate_ubfc(
    data_dir: Path,
    output_dir: Path,
    window_sec: float = 10.0,
    step_sec: float = 2.0,
    show_window: bool = False,
) -> Dict[str, Path]:
    """Evaluate Green, CHROM, and POS on UBFC-rPPG (supports UBFC-1 .xmp & UBFC-2 .txt, single or multi-subject)."""
    detector = FaceROIDetector()
    subject_dirs = sorted(
        p for p in data_dir.iterdir() if p.is_dir() and _find_ubfc_gt_file(p) is not None
    )
    if not subject_dirs and _find_ubfc_gt_file(data_dir) is not None:
        subject_dirs = [data_dir]

    if not subject_dirs:
        raise FileNotFoundError(
            f"No UBFC-rPPG folders (with ground_truth.txt or gtdump.xmp) found in {data_dir}"
        )

    records: List[dict] = []
    single_subject = len(subject_dirs) == 1

    for subj in subject_dirs:
        gt_file = _find_ubfc_gt_file(subj)
        vid_candidates = [subj / "vid.avi", *sorted(subj.glob("*.avi")), *sorted(subj.glob("*.mp4"))]
        vid_path = next((v for v in vid_candidates if v.exists()), None)
        if vid_path is None or gt_file is None:
            continue

        gt_hr, gt_ts = load_ubfc_ground_truth(gt_file)
        snap_path = output_dir / f"ubfc_roi_check_{subj.name}.png"
        rgb_series, fps = extract_video_rgb_series(
            vid_path, detector, show_window=show_window, snapshot_path=snap_path
        )
        if rgb_series.shape[0] < int(4 * fps):
            print(f"Skipping {subj.name}: too few detected face frames ({rgb_series.shape[0]}).")
            continue

        if single_subject:
            # Evaluate window-by-window so a single video yields full time-series metrics & plots
            n = rgb_series.shape[0]
            win_len = max(30, int(round(window_sec * fps)))
            step_len = max(1, int(round(step_sec * fps)))
            ts_offset = float(gt_ts[0]) if gt_ts.size > 0 else 0.0
            rel_ts = gt_ts - ts_offset

            for start in range(0, max(1, n - win_len + 1), step_len):
                end = min(n, start + win_len)
                seg = rgb_series[start:end]
                if seg.shape[0] < int(4 * fps):
                    continue
                t_start = start / fps
                t_end = end / fps
                mask = (rel_ts >= t_start) & (rel_ts <= t_end)
                gt_win = float(np.mean(gt_hr[mask])) if np.any(mask) else float(np.mean(gt_hr))

                win_preds: Dict[str, float] = {}
                for m in SUPPORTED_METHODS:
                    sig = extract_rppg_signal(seg, method=m, fps=fps)
                    res = process_rppg_signal(sig, fps=fps)
                    win_preds[m] = float(res["bpm"])

                records.append({
                    "sample": f"{t_start:.0f}-{t_end:.0f}s",
                    "scenario": subj.name,
                    "gt_bpm": gt_win,
                    **win_preds,
                })
                print(
                    f"[{t_start:4.0f}-{t_end:4.0f}s] GT={gt_win:5.1f} | Green={win_preds['green']:5.1f} "
                    f"| CHROM={win_preds['chrom']:5.1f} | POS={win_preds['pos']:5.1f}"
                )
        else:
            preds = predict_video_bpm_all_methods(
                rgb_series, fps=fps, window_sec=window_sec, step_sec=step_sec
            )
            gt_mean = float(np.mean(gt_hr))
            records.append({
                "sample": subj.name,
                "scenario": "UBFC-rPPG",
                "gt_bpm": gt_mean,
                **preds,
            })
            print(
                f"[{subj.name}] GT={gt_mean:.1f} | Green={preds['green']:.1f} "
                f"| CHROM={preds['chrom']:.1f} | POS={preds['pos']:.1f}"
            )

    if not records:
        raise RuntimeError("No valid UBFC-rPPG subjects were evaluated.")
    title = (
        f"UBFC-rPPG ({subject_dirs[0].name}, Window-by-Window)"
        if single_subject
        else "UBFC-rPPG Dataset"
    )
    return save_evaluation_artifacts(records, output_dir, prefix="eval_ubfc", title_suffix=title)


def evaluate_custom(
    data_dir: Path,
    labels_csv: Path,
    output_dir: Path,
    window_sec: float = 10.0,
    step_sec: float = 2.0,
    show_window: bool = False,
) -> Dict[str, Path]:
    """Evaluate Green, CHROM, and POS on custom recorded videos + oximeter labels CSV."""
    if not labels_csv.exists():
        raise FileNotFoundError(f"Labels CSV not found: {labels_csv}")

    detector = FaceROIDetector()
    records: List[dict] = []

    with labels_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            vid_name = row["video"].strip()
            vid_path = data_dir / vid_name
            if not vid_path.exists():
                print(f"Warning: video not found, skipping {vid_path}")
                continue
            gt_bpm = float(row["bpm_oximeter"])
            scenario = row.get("scenario", "Custom").strip() or "Custom"

            snap_path = output_dir / f"custom_roi_check_{Path(vid_name).stem}.png"
            rgb_series, fps = extract_video_rgb_series(
                vid_path, detector, show_window=show_window, snapshot_path=snap_path
            )
            if rgb_series.shape[0] < int(4 * fps):
                print(f"Skipping {vid_name}: too few detected face frames.")
                continue

            preds = predict_video_bpm_all_methods(
                rgb_series, fps=fps, window_sec=window_sec, step_sec=step_sec
            )
            records.append({
                "sample": Path(vid_name).stem,
                "scenario": scenario,
                "gt_bpm": gt_bpm,
                **preds,
            })
            print(
                f"[{vid_name}] GT={gt_bpm:.1f} | Green={preds['green']:.1f} "
                f"| CHROM={preds['chrom']:.1f} | POS={preds['pos']:.1f}"
            )

    if not records:
        raise RuntimeError("No valid custom videos were evaluated.")
    return save_evaluation_artifacts(
        records, output_dir, prefix="eval_custom", title_suffix="Custom Oximeter Validation"
    )


def evaluate_synthetic_benchmark(output_dir: Path) -> Dict[str, Path]:
    """Run controlled synthetic benchmark across Static, Lighting Flicker, and Motion+Flicker scenarios."""
    fps = 30.0
    t = np.arange(0.0, 15.0, 1.0 / fps)
    rng = np.random.default_rng(2026)

    gt_list = [
        ("S01_Static", "Static", 60.0),
        ("S02_Static", "Static", 68.0),
        ("S03_Static", "Static", 75.0),
        ("S04_Static", "Static", 84.0),
        ("S05_Static", "Static", 96.0),
        ("S06_Flicker", "Lighting Flicker", 64.0),
        ("S07_Flicker", "Lighting Flicker", 72.0),
        ("S08_Flicker", "Lighting Flicker", 80.0),
        ("S09_Flicker", "Lighting Flicker", 90.0),
        ("S10_Flicker", "Lighting Flicker", 104.0),
        ("S11_Motion", "Motion+Flicker", 66.0),
        ("S12_Motion", "Motion+Flicker", 76.0),
        ("S13_Motion", "Motion+Flicker", 86.0),
        ("S14_Motion", "Motion+Flicker", 94.0),
        ("S15_Motion", "Motion+Flicker", 108.0),
    ]

    records: List[dict] = []
    for sample_name, scenario, gt_bpm in gt_list:
        pulse_hz = gt_bpm / 60.0
        pulse = np.sin(2.0 * np.pi * pulse_hz * t)

        if scenario == "Static":
            illum = 0.002 * np.sin(2.0 * np.pi * 0.25 * t)
            spec = np.zeros_like(t)
            noise_std = 0.15
        elif scenario == "Lighting Flicker":
            flicker_hz = float(rng.uniform(1.8, 2.8))
            illum = 0.035 * np.sin(2.0 * np.pi * flicker_hz * t)
            spec = np.zeros_like(t)
            noise_std = 0.18
        else:
            flicker_hz = float(rng.uniform(1.9, 3.0))
            motion_hz = float(rng.uniform(0.9, 1.4))
            illum = 0.03 * np.sin(2.0 * np.pi * flicker_hz * t)
            spec = 2.5 * np.sin(2.0 * np.pi * motion_hz * t)
            noise_std = 0.25

        rgb_series = np.column_stack([
            162.0 * (1.0 + illum) + 0.40 * pulse + 0.9 * spec + noise_std * rng.normal(size=t.size),
            122.0 * (1.0 + illum) + 1.25 * pulse + 0.9 * spec + noise_std * rng.normal(size=t.size),
            96.0 * (1.0 + illum) + 0.30 * pulse + 0.9 * spec + noise_std * rng.normal(size=t.size),
        ])

        preds = predict_video_bpm_all_methods(rgb_series, fps=fps, window_sec=10.0, step_sec=2.0)
        records.append({
            "sample": sample_name,
            "scenario": scenario,
            "gt_bpm": gt_bpm,
            **preds,
        })

    return save_evaluation_artifacts(
        records,
        output_dir,
        prefix="synthetic_benchmark",
        title_suffix="Synthetic Benchmark (Verification Only)",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HeartCam Evaluation & Chart Generator")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["ubfc", "custom", "synthetic"],
        help="Evaluation mode: 'ubfc' (UBFC-rPPG), 'custom' (videos + CSV), or 'synthetic' (verification)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/UBFC-rPPG"),
        help="Path to dataset directory (UBFC-rPPG subjects or custom videos)",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=Path("data/custom/labels.csv"),
        help="Path to CSV with columns video,bpm_oximeter,scenario (custom mode only)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/evaluation"),
        help="Directory to save CSV summaries and PNG charts",
    )
    parser.add_argument("--window", type=float, default=10.0, help="Sliding window in seconds")
    parser.add_argument("--step", type=float, default=2.0, help="Window step in seconds")
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show live OpenCV window with face & ROI detection boxes during evaluation",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "ubfc":
        out = evaluate_ubfc(
            args.data_dir,
            args.output_dir,
            window_sec=args.window,
            step_sec=args.step,
            show_window=args.show,
        )
    elif args.mode == "custom":
        out = evaluate_custom(
            args.data_dir,
            args.labels,
            args.output_dir,
            window_sec=args.window,
            step_sec=args.step,
            show_window=args.show,
        )
    else:
        out = evaluate_synthetic_benchmark(args.output_dir)

    print("\nSaved evaluation outputs:")
    for key, path in out.items():
        print(f"  - {key}: {path}")

