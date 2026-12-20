"""Record HeartCam rPPG visual demo output to demo/heartcam_demo.mp4 and demo/heartcam_demo.gif."""

from collections import deque
from pathlib import Path
import subprocess
import numpy as np
import cv2

from src.evaluate import _iter_video_frames_ffmpeg
from src.face_roi import FaceROIDetector
from src.main_demo import METHOD_BGR, draw_live_waveform
from src.rppg_methods import SUPPORTED_METHODS, extract_rppg_signal
from src.signal_processing import process_rppg_signal


def record_demo(
    video_path: Path = Path("data/UBFC-rPPG/vid.avi"),
    out_dir: Path = Path("demo"),
    duration_sec: float = 16.0,
    window_sec: float = 10.0,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_avi = out_dir / "_tmp_demo.avi"
    mp4_path = out_dir / "heartcam_demo.mp4"
    gif_path = out_dir / "heartcam_demo.gif"

    detector = FaceROIDetector()
    frames_iter, fps = _iter_video_frames_ffmpeg(video_path)
    max_frames = int(round(duration_sec * fps))
    max_samples = max(30, int(window_sec * fps))
    min_samples = max(30, int(4.0 * fps))

    rgb_buffer: deque[np.ndarray] = deque(maxlen=max_samples)
    bpm_history = {m: deque(maxlen=7) for m in SUPPORTED_METHODS}
    last_results = {}
    writer = None

    try:
        for idx, frame in enumerate(frames_iter):
            if idx >= max_frames:
                break

            if writer is None:
                h, w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                writer = cv2.VideoWriter(str(raw_avi), fourcc, fps, (w, h))

            face_box = detector.detect_face(frame)
            roi_boxes = detector.get_roi_boxes(face_box) if face_box else None

            if roi_boxes is not None:
                rgb_mean = detector.extract_rgb_mean(frame, roi_boxes)
                if rgb_mean is not None:
                    rgb_buffer.append(rgb_mean)

            if len(rgb_buffer) >= min_samples:
                rgb_arr = np.array(rgb_buffer)
                last_results = {}
                for m in SUPPORTED_METHODS:
                    sig = extract_rppg_signal(rgb_arr, method=m, fps=fps)
                    res = process_rppg_signal(sig, fps=fps)
                    if res["bpm"] > 0:
                        bpm_history[m].append(float(res["bpm"]))
                        res["smooth_bpm"] = float(np.median(bpm_history[m]))
                    else:
                        res["smooth_bpm"] = 0.0
                    last_results[m] = res

            display = detector.draw_overlays(frame.copy(), face_box, roi_boxes)

            # Semi-transparent top-left HUD card for readability
            hud = display.copy()
            cv2.rectangle(hud, (10, 8), (235, 108), (18, 20, 26), -1)
            cv2.addWeighted(hud, 0.65, display, 0.35, 0, display)

            if last_results:
                y_pos = 34
                for m in SUPPORTED_METHODS:
                    bpm_val = float(last_results[m].get("smooth_bpm", last_results[m]["bpm"]))
                    cv2.putText(
                        display,
                        f"{m.upper():5s}: {bpm_val:5.1f} BPM",
                        (18, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.68,
                        METHOD_BGR.get(m, (0, 255, 255)),
                        2,
                        cv2.LINE_AA,
                    )
                    y_pos += 28
                draw_live_waveform(
                    display,
                    last_results["pos"]["filtered"],
                    label="pos",
                    color_bgr=METHOD_BGR["pos"],
                )
            else:
                cv2.putText(
                    display,
                    "HeartCam rPPG",
                    (18, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    display,
                    f"Collecting ({len(rgb_buffer)}/{min_samples})",
                    (18, 68),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (230, 230, 230),
                    1,
                    cv2.LINE_AA,
                )

            cv2.putText(
                display,
                f"HeartCam Demo (UBFC-rPPG) | t = {idx / fps:4.1f}s | Green / CHROM / POS",
                (14, display.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            writer.write(display)
    finally:
        if writer is not None:
            writer.release()

    # Convert to web-ready H.264 MP4
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(raw_avi),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "23",
            "-movflags",
            "+faststart",
            str(mp4_path),
        ],
        check=True,
    )

    # Generate crisp, lightweight animated GIF for GitHub README autoplay (from t=3s onward)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            "2.5",
            "-i",
            str(mp4_path),
            "-vf",
            "fps=10,scale=560:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer",
            "-loop",
            "0",
            str(gif_path),
        ],
        check=True,
    )

    raw_avi.unlink(missing_ok=True)
    print(f"Saved MP4: {mp4_path} ({mp4_path.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"Saved GIF: {gif_path} ({gif_path.stat().st_size / 1024 / 1024:.2f} MB)")
    return mp4_path, gif_path


if __name__ == "__main__":
    record_demo()

