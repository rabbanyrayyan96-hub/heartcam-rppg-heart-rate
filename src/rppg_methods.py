"""rPPG signal extraction methods: Green (baseline), CHROM, and POS."""

from typing import Tuple

import numpy as np

from src.signal_processing import bandpass_filter

SUPPORTED_METHODS: Tuple[str, ...] = ("green", "chrom", "pos")


def _validate_rgb_buffer(rgb_buffer: np.ndarray) -> np.ndarray:
    """Validate and cast an (N, 3) RGB time-series array."""
    rgb = np.asarray(rgb_buffer, dtype=np.float64)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) RGB array, got shape {rgb.shape}")
    return rgb


def extract_green_signal(rgb_buffer: np.ndarray) -> np.ndarray:
    """Extract raw Green channel signal from an (N, 3) RGB buffer."""
    rgb = _validate_rgb_buffer(rgb_buffer)
    return rgb[:, 1]


def extract_chrom_signal(
    rgb_buffer: np.ndarray,
    fps: float = 30.0,
    low_hz: float = 0.7,
    high_hz: float = 4.0,
) -> np.ndarray:
    """Extract rPPG signal using the Chrominance-based (CHROM) method (De Haan & Jeanne, 2013)."""
    rgb = _validate_rgb_buffer(rgb_buffer)
    eps = 1e-8
    mean_rgb = np.mean(rgb, axis=0, keepdims=True)
    rgb_norm = rgb / (mean_rgb + eps)

    r_n, g_n, b_n = rgb_norm[:, 0], rgb_norm[:, 1], rgb_norm[:, 2]
    x_sig = 3.0 * r_n - 2.0 * g_n
    y_sig = 1.5 * r_n + g_n - 1.5 * b_n

    x_f = bandpass_filter(x_sig, fps=fps, low_hz=low_hz, high_hz=high_hz)
    y_f = bandpass_filter(y_sig, fps=fps, low_hz=low_hz, high_hz=high_hz)

    alpha = np.std(x_f) / (np.std(y_f) + eps)
    return x_f - alpha * y_f


def extract_pos_signal(
    rgb_buffer: np.ndarray,
    fps: float = 30.0,
    window_sec: float = 1.6,
) -> np.ndarray:
    """Extract rPPG signal using Plane-Orthogonal-to-Skin (POS) (Wang et al., 2017)."""
    rgb = _validate_rgb_buffer(rgb_buffer)
    n_frames = rgb.shape[0]
    eps = 1e-8

    win_len = max(2, int(round(window_sec * fps)))
    if n_frames <= win_len:
        c_n = rgb / (np.mean(rgb, axis=0, keepdims=True) + eps)
        s1 = c_n[:, 1] - c_n[:, 2]
        s2 = c_n[:, 1] + c_n[:, 2] - 2.0 * c_n[:, 0]
        alpha = np.std(s1) / (np.std(s2) + eps)
        h = s1 + alpha * s2
        return h - np.mean(h)

    h_total = np.zeros(n_frames, dtype=np.float64)
    for start in range(n_frames - win_len + 1):
        end = start + win_len
        segment = rgb[start:end]
        c_n = segment / (np.mean(segment, axis=0, keepdims=True) + eps)
        s1 = c_n[:, 1] - c_n[:, 2]
        s2 = c_n[:, 1] + c_n[:, 2] - 2.0 * c_n[:, 0]
        alpha = np.std(s1) / (np.std(s2) + eps)
        h_seg = s1 + alpha * s2
        h_total[start:end] += h_seg - np.mean(h_seg)

    return h_total


def extract_rppg_signal(
    rgb_buffer: np.ndarray,
    method: str = "pos",
    fps: float = 30.0,
) -> np.ndarray:
    """Dispatch rPPG signal extraction by method name ('green', 'chrom', 'pos')."""
    name = method.lower()
    if name == "green":
        return extract_green_signal(rgb_buffer)
    if name == "chrom":
        return extract_chrom_signal(rgb_buffer, fps=fps)
    if name == "pos":
        return extract_pos_signal(rgb_buffer, fps=fps)
    raise ValueError(
        f"Unknown rPPG method '{method}'. Supported methods: {SUPPORTED_METHODS}"
    )
