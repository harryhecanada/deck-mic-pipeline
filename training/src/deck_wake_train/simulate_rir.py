from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import ArrayPlacement, deck_mic_positions, source_position


@dataclass(frozen=True)
class RoomScenario:
    dims_m: tuple[float, float, float]
    rt60_s: float
    distance_m: float
    azimuth_deg: float
    snr_db: float


def sample_random_scenario(rng: np.random.Generator) -> RoomScenario:
    room_x = float(rng.uniform(3.0, 7.0))
    room_y = float(rng.uniform(3.0, 7.0))
    room_z = float(rng.uniform(2.4, 3.2))
    rt60_s = float(rng.uniform(0.2, 0.7))
    distance_m = float(rng.uniform(1.0, 5.0))
    azimuth_deg = float(rng.uniform(-75.0, 75.0))
    snr_db = float(rng.uniform(0.0, 25.0))
    return RoomScenario(
        dims_m=(room_x, room_y, room_z),
        rt60_s=rt60_s,
        distance_m=distance_m,
        azimuth_deg=azimuth_deg,
        snr_db=snr_db,
    )


def simulate_far_field_stereo(
    mono_16k: np.ndarray,
    scenario: RoomScenario,
    sample_rate: int = 16_000,
    noise_16k: np.ndarray | None = None,
) -> np.ndarray:
    """Convolve mono audio with a 2-mic Steam Deck room impulse response.

    Returns float32 array of shape (N, 2) ordered [left, right].
    """
    import pyroomacoustics as pra

    dims = list(scenario.dims_m)
    e_absorption, max_order = pra.inverse_sabine(scenario.rt60_s, dims)
    room = pra.ShoeBox(
        dims,
        fs=sample_rate,
        materials=pra.Material(e_absorption),
        max_order=min(max_order, 12),
    )

    placement = ArrayPlacement(center=(0.5 * dims[0], 0.25 * dims[1], 0.8))
    mics = deck_mic_positions(placement)
    src = source_position(placement, scenario.distance_m, scenario.azimuth_deg)
    src = np.clip(src, [0.2, 0.2, 0.3], [dims[0] - 0.2, dims[1] - 0.2, dims[2] - 0.2])

    room.add_source(src, signal=mono_16k.astype(np.float64))
    room.add_microphone_array(pra.MicrophoneArray(mics, fs=sample_rate))
    room.simulate()

    stereo = room.mic_array.signals[:, : len(mono_16k)].T.astype(np.float32)

    if noise_16k is not None and len(noise_16k) >= len(stereo):
        n_seg = noise_16k[: len(stereo)]
        if n_seg.ndim == 1:
            n_seg = np.stack([n_seg, n_seg], axis=-1)
        sig_pow = float(np.mean(stereo**2)) + 1e-8
        noise_pow = float(np.mean(n_seg**2)) + 1e-8
        target_noise_pow = sig_pow / (10.0 ** (scenario.snr_db / 10.0))
        stereo = stereo + n_seg.astype(np.float32) * np.sqrt(target_noise_pow / noise_pow)

    peak = float(np.max(np.abs(stereo)))
    if peak > 0.99:
        stereo = stereo * (0.99 / peak)
    return stereo
