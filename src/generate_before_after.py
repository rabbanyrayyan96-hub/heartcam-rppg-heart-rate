"""Generate Before-After pipeline and 3-method comparison figures from UBFC-rPPG video."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cv2

from src.evaluate import _iter_video_frames_ffmpeg, load_ubfc_ground_truth
from src.face_roi import FaceROIDetector
from src.rppg_methods import extract_rppg_signal
from src.signal_processing import process_rppg_signal


def generate_before_after_figures(
    video_path: Path = Path("data/UBFC-rPPG/vid.avi"),
    gt_path: Path = Path("data/UBFC-rPPG/gtdump.xmp"),
    output_dir: Path = Path("outputs"),
    start_sec: float = 26.0,
    end_sec: float = 36.0,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    detector = FaceROIDetector()
    gt_hr, gt_ts = load_ubfc_ground_truth(gt_path)
    rel_ts = gt_ts - float(gt_ts[0])

    frames_iter, fps = _iter_video_frames_ffmpeg(video_path)
    start_idx = int(round(start_sec * fps))
    end_idx = int(round(end_sec * fps))
    sample_frame_idx = (start_idx + end_idx) // 2

    raw_sample_frame = None
    roi_sample_frame = None
    sample_rgb_val = None
    rgb_seg = []
    last_rgb = None

    for idx, frame in enumerate(frames_iter):
        if idx < start_idx:
            continue
        if idx >= end_idx:
            break

        face_box = detector.detect_face(frame)
        rois = detector.get_roi_boxes(face_box) if face_box is not None else None
        if rois is not None:
            rgb = detector.extract_rgb_mean(frame, rois)
            if rgb is not None:
                last_rgb = rgb
                rgb_seg.append(rgb)
                if idx == sample_frame_idx or raw_sample_frame is None:
                    raw_sample_frame = frame.copy()
                    roi_sample_frame = detector.draw_overlays(frame.copy(), face_box, rois)
                    sample_rgb_val = rgb.copy()
        elif last_rgb is not None:
            rgb_seg.append(last_rgb.copy())

    rgb_arr = np.asarray(rgb_seg, dtype=np.float64)
    t = np.arange(rgb_arr.shape[0]) / fps + start_sec
    mask_gt = (rel_ts >= start_sec) & (rel_ts <= end_sec)
    gt_mean = float(np.mean(gt_hr[mask_gt])) if np.any(mask_gt) else float(np.mean(gt_hr))

    results = {}
    for m in ("green", "chrom", "pos"):
        raw_sig = extract_rppg_signal(rgb_arr, method=m, fps=fps)
        results[m] = process_rppg_signal(raw_sig, fps=fps)

    # --- Figure 1: Opsi 3 (Complete 4-Panel Before -> After Pipeline) ---
    fig1_path = output_dir / "before_after_pipeline.png"
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), constrained_layout=True)
    fig.suptitle(
        f"Transformasi Before–After Pipeline HeartCam (UBFC-rPPG, Jendela {start_sec:.0f}–{end_sec:.0f} s | GT Oksimeter: {gt_mean:.1f} BPM)",
        fontsize=12.5,
        fontweight="bold",
    )

    # (a) Before: Raw frame
    axes[0, 0].imshow(cv2.cvtColor(raw_sample_frame, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("(a) BEFORE — Citra Frame Video Mentah (BGR)", fontsize=10.5, fontweight="bold")
    axes[0, 0].axis("off")

    # (b) After Preprocessing: YuNet Face + 3 Skin ROIs
    axes[0, 1].imshow(cv2.cvtColor(roi_sample_frame, cv2.COLOR_BGR2RGB))
    rgb_txt = f"Mean ROI RGB = ({sample_rgb_val[0]:.1f}, {sample_rgb_val[1]:.1f}, {sample_rgb_val[2]:.1f})"
    axes[0, 1].set_title(f"(b) AFTER Preprocessing — YuNet & 3 ROI Kulit\n{rgb_txt}", fontsize=10.0, fontweight="bold")
    axes[0, 1].axis("off")

    # (c) Before Filter: Raw RGB / Green amplitude time-series
    raw_g = rgb_arr[:, 1]
    axes[1, 0].plot(t, raw_g, color="#475569", linewidth=1.5, label="Sinyal Mentah Kanal Hijau G(t)")
    axes[1, 0].set_title(
        "(c) BEFORE Filter — Deret Amplitudo Warna Mentah\n(Masih memiliki DC offset ~120–140, drift cahaya, & noise)",
        fontsize=10.0,
        fontweight="bold",
    )
    axes[1, 0].set_xlabel("Waktu (detik)")
    axes[1, 0].set_ylabel("Intensitas Piksel (Amplitudo)")
    axes[1, 0].legend(loc="upper right", fontsize=8.5)
    axes[1, 0].grid(True, alpha=0.3)

    # (d) After Filter: Clean POS rPPG waveform
    pos_res = results["pos"]
    axes[1, 1].plot(
        t,
        pos_res["filtered"],
        color="#2563eb",
        linewidth=1.7,
        label=f"POS + Detrend + Bandpass 0.7–4.0 Hz (Est: {pos_res['bpm']:.1f} BPM)",
    )
    axes[1, 1].axhline(0.0, color="#94a3b8", linestyle="--", linewidth=0.9)
    axes[1, 1].set_title(
        f"(d) AFTER Ekstraksi POS & Bandpass Filter\n(Gelombang pulsa bersih berpusat di 0 | GT: {gt_mean:.1f} BPM)",
        fontsize=10.0,
        fontweight="bold",
    )
    axes[1, 1].set_xlabel("Waktu (detik)")
    axes[1, 1].set_ylabel("Amplitudo Terfilter")
    axes[1, 1].legend(loc="upper right", fontsize=8.5)
    axes[1, 1].grid(True, alpha=0.3)

    fig.savefig(fig1_path, dpi=180)
    plt.close(fig)

    # --- Figure 2: Before-After Filter Comparison for Green vs CHROM vs POS ---
    fig2_path = output_dir / "before_after_methods.png"
    fig, axes = plt.subplots(3, 2, figsize=(12.5, 8.8), constrained_layout=True)
    fig.suptitle(
        f"Perbandingan Sinyal Before vs After Filter: Green, CHROM, dan POS (Jendela {start_sec:.0f}–{end_sec:.0f} s | GT: {gt_mean:.1f} BPM)",
        fontsize=12.5,
        fontweight="bold",
    )

    specs = [
        ("green", "GREEN", "#16a34a"),
        ("chrom", "CHROM", "#ea580c"),
        ("pos", "POS", "#2563eb"),
    ]
    for row_idx, (key, label, color) in enumerate(specs):
        res = results[key]
        raw_sig = res["raw"]
        filt_sig = res["filtered"]
        bpm_est = float(res["bpm"])
        err = abs(bpm_est - gt_mean)

        axes[row_idx, 0].plot(t, raw_sig, color="#64748b", linewidth=1.3)
        axes[row_idx, 0].set_title(f"{label} — BEFORE Filter (Sinyal Mentah)", fontsize=10.0, fontweight="bold")
        axes[row_idx, 0].set_xlabel("Waktu (detik)")
        axes[row_idx, 0].set_ylabel("Amplitudo")
        axes[row_idx, 0].grid(True, alpha=0.3)

        axes[row_idx, 1].plot(t, filt_sig, color=color, linewidth=1.6)
        axes[row_idx, 1].axhline(0.0, color="#94a3b8", linestyle="--", linewidth=0.8)
        axes[row_idx, 1].set_title(
            f"{label} — AFTER Detrend + Bandpass | Est: {bpm_est:.1f} BPM (Error: {err:.1f} BPM)",
            fontsize=10.0,
            fontweight="bold",
        )
        axes[row_idx, 1].set_xlabel("Waktu (detik)")
        axes[row_idx, 1].set_ylabel("Amplitudo Terfilter")
        axes[row_idx, 1].grid(True, alpha=0.3)

    fig.savefig(fig2_path, dpi=180)
    plt.close(fig)

    print(f"Generated: {fig1_path}")
    print(f"Generated: {fig2_path}")
    print(f"GT ({start_sec:.0f}-{end_sec:.0f}s): {gt_mean:.2f} BPM | " +
          " | ".join(f"{m.upper()}: {results[m]['bpm']:.2f} BPM" for m in ("green", "chrom", "pos")))
    return fig1_path, fig2_path


if __name__ == "__main__":
    generate_before_after_figures()

