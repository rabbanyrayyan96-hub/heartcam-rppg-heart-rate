"""Signal processing utilities: detrending, Butterworth bandpass filter, and FFT BPM estimation."""

from typing import Dict

import numpy as np
from scipy import signal


def detrend_signal(raw_signal: np.ndarray) -> np.ndarray:
    """Remove linear trend and zero-center the signal."""
    arr = np.asarray(raw_signal, dtype=np.float64)
    if arr.size < 2:
        return arr - np.mean(arr)
    return signal.detrend(arr, type="linear")


def bandpass_filter(
    raw_signal: np.ndarray,
    fps: float,
    low_hz: float = 0.7,
    high_hz: float = 4.0,
    order: int = 3,
) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass filter for physiological HR range."""
    arr = np.asarray(raw_signal, dtype=np.float64)
    nyq = 0.5 * fps
    if nyq <= low_hz:
        return arr

    low = max(1e-4, low_hz / nyq)
    high = min(0.99, high_hz / nyq)
    if low >= high:
        return arr

    b, a = signal.butter(order, [low, high], btype="bandpass")
    padlen = 3 * max(len(a), len(b))
    if arr.size <= padlen:
        return arr
    return signal.filtfilt(b, a, arr)


def estimate_bpm_fft(
    filtered_signal: np.ndarray,
    fps: float,
    low_hz: float = 0.7,
    high_hz: float = 4.0,
) -> Dict[str, np.ndarray | float]:
    """Compute dominant heart rate (BPM) via Hann-windowed FFT."""
    arr = np.asarray(filtered_signal, dtype=np.float64)
    n = arr.size
    if n < 2:
        return {"bpm": 0.0, "freqs": np.array([]), "power": np.array([])}

    windowed = arr * np.hanning(n)
    fft_vals = np.fft.rfft(windowed)
    freqs = np.fft.rfftfreq(n, d=1.0 / fps)
    power = np.abs(fft_vals) ** 2

    mask = (freqs >= low_hz) & (freqs <= high_hz)
    if not np.any(mask):
        return {"bpm": 0.0, "freqs": freqs, "power": power}

    valid_freqs = freqs[mask]
    valid_power = power[mask]
    peak_idx = int(np.argmax(valid_power))
    peak_freq = float(valid_freqs[peak_idx])

    return {
        "bpm": peak_freq * 60.0,
        "freqs": freqs,
        "power": power,
        "peak_freq": peak_freq,
    }


def process_rppg_signal(
    raw_signal: np.ndarray,
    fps: float,
    low_hz: float = 0.7,
    high_hz: float = 4.0,
) -> Dict[str, np.ndarray | float]:
    """Run full signal processing pipeline: detrend -> bandpass -> FFT."""
    detrended = detrend_signal(raw_signal)
    filtered = bandpass_filter(detrended, fps=fps, low_hz=low_hz, high_hz=high_hz)
    fft_res = estimate_bpm_fft(filtered, fps=fps, low_hz=low_hz, high_hz=high_hz)
    return {
        "raw": np.asarray(raw_signal, dtype=np.float64),
        "detrended": detrended,
        "filtered": filtered,
        **fft_res,
    }

