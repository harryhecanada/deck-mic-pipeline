from __future__ import annotations

import numpy as np

SAMPLE_RATE: int = 16_000
N_FFT: int = 512
HOP_LENGTH: int = 160
N_MELS: int = 40
F_MIN: float = 80.0
F_MAX: float = 7600.0
NUM_CHANNELS: int = 5

_N_BINS: int = N_FFT // 2 + 1
_EPS: float = 1e-6


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * float(np.log10(1.0 + hz / 700.0))


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    f_min: float = F_MIN,
    f_max: float = F_MAX,
) -> np.ndarray:
    """Build HTK triangular mel filterbank matching `crates/deck-wake/src/features.rs`."""
    n_bins = n_fft // 2 + 1
    mel_min = _hz_to_mel(f_min)
    mel_max = _hz_to_mel(f_max)
    mel_points = [
        _mel_to_hz(mel_min + (i / (n_mels + 1)) * (mel_max - mel_min))
        for i in range(n_mels + 2)
    ]

    bin_hz = sample_rate / float(n_fft)
    freqs = np.arange(n_bins, dtype=np.float32) * bin_hz
    filters = np.zeros((n_mels, n_bins), dtype=np.float32)

    for m in range(n_mels):
        f_left, f_center, f_right = mel_points[m], mel_points[m + 1], mel_points[m + 2]
        if f_center > f_left:
            rise = (freqs >= f_left) & (freqs <= f_center)
            filters[m, rise] = (freqs[rise] - f_left) / (f_center - f_left)
        if f_right > f_center:
            fall = (freqs > f_center) & (freqs <= f_right)
            filters[m, fall] = (f_right - freqs[fall]) / (f_right - f_center)

    return filters


_WINDOW = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(N_FFT, dtype=np.float32) / N_FFT))).astype(
    np.float32
)
_MEL_FILTERS = build_mel_filterbank()


def extract_dual_channel_features(stereo_16k: np.ndarray) -> np.ndarray:
    """Extract `[5, N_MELS, T]` features from stereo 16 kHz audio of shape `(N, 2)`.

    Channel order: `[left_log_mel, right_log_mel, ILD, cos(IPD), sin(IPD)]`.
    Matches `crates/deck-wake/src/features.rs` exactly.
    """
    if stereo_16k.ndim != 2 or stereo_16k.shape[1] != 2:
        raise ValueError(f"expected stereo shape (N, 2), got {stereo_16k.shape}")

    n_samples = stereo_16k.shape[0]
    if n_samples < N_FFT:
        return np.zeros((NUM_CHANNELS, N_MELS, 0), dtype=np.float32)

    n_frames = (n_samples - N_FFT) // HOP_LENGTH + 1
    out = np.zeros((NUM_CHANNELS, N_MELS, n_frames), dtype=np.float32)

    for f in range(n_frames):
        start = f * HOP_LENGTH
        seg_l = stereo_16k[start : start + N_FFT, 0].astype(np.float32) * _WINDOW
        seg_r = stereo_16k[start : start + N_FFT, 1].astype(np.float32) * _WINDOW

        xl = np.fft.rfft(seg_l, n=N_FFT)
        xr = np.fft.rfft(seg_r, n=N_FFT)

        pow_l = _MEL_FILTERS @ (xl.real**2 + xl.imag**2).astype(np.float32)
        pow_r = _MEL_FILTERS @ (xr.real**2 + xr.imag**2).astype(np.float32)
        cross = xl * np.conj(xr)
        cross_re = _MEL_FILTERS @ cross.real.astype(np.float32)
        cross_im = _MEL_FILTERS @ cross.imag.astype(np.float32)

        log_l = np.log(pow_l + _EPS)
        log_r = np.log(pow_r + _EPS)
        ild = log_l - log_r
        cross_mag = np.sqrt(cross_re**2 + cross_im**2) + _EPS

        out[0, :, f] = log_l
        out[1, :, f] = log_r
        out[2, :, f] = ild
        out[3, :, f] = cross_re / cross_mag
        out[4, :, f] = cross_im / cross_mag

    return out
