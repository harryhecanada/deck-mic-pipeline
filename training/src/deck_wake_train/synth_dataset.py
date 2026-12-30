from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .features import SAMPLE_RATE
from .simulate_rir import sample_random_scenario, simulate_far_field_stereo

DEFAULT_WAKE_PHRASES = "画画,花花,huahua"
DEFAULT_ADV_PHRASES = "哈哈,说话,电话,放花,花,画,hey"
DEFAULT_VOICES = (
    "zh-CN-XiaoxiaoNeural",
    "zh-CN-YunxiNeural",
    "zh-CN-YunjianNeural",
    "zh-CN-XiaoyiNeural",
    "en-US-AriaNeural",
    "en-US-GuyNeural",
)


def mix_with_ambient(
    stereo: np.ndarray,
    ambient: np.ndarray,
    snr_db: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Mix a stereo `(N, 2)` signal with ambient noise at the requested SNR (dB).

    `ambient` may be 1D `(M,)` or 2D `(M, 2)` float audio. Longer ambient clips are
    randomly sliced; shorter clips are tiled to match `stereo`.
    """
    sig = np.asarray(stereo, dtype=np.float32)
    if sig.ndim != 2 or sig.shape[1] != 2:
        raise ValueError(f"expected stereo signal of shape (N, 2), got {sig.shape}")
    if sig.shape[0] == 0:
        return sig.copy()

    amb = np.asarray(ambient, dtype=np.float32)
    if amb.ndim == 1:
        amb = np.stack([amb, amb], axis=-1)
    elif amb.ndim != 2 or amb.shape[1] != 2:
        if amb.shape[1] == 1:
            amb = np.repeat(amb, 2, axis=1)
        else:
            amb = amb[:, :2]
    if amb.shape[0] == 0:
        return sig.copy()

    n = sig.shape[0]
    if amb.shape[0] < n:
        reps = (n + amb.shape[0] - 1) // amb.shape[0]
        amb_seg = np.tile(amb, (reps, 1))[:n]
    elif amb.shape[0] > n:
        gen = rng if rng is not None else np.random.default_rng()
        start = int(gen.integers(0, amb.shape[0] - n + 1))
        amb_seg = amb[start : start + n]
    else:
        amb_seg = amb

    sig_pow = float(np.mean(sig**2))
    noise_pow = float(np.mean(amb_seg**2))
    if sig_pow <= 1e-12 or noise_pow <= 1e-12:
        return sig.copy()

    target_noise_pow = sig_pow / (10.0 ** (float(snr_db) / 10.0))
    scale = float(np.sqrt(target_noise_pow / noise_pow))
    mixed = sig + amb_seg * scale

    peak = float(np.max(np.abs(mixed)))
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


def _ensure_edge_tts() -> Any:
    try:
        import edge_tts  # type: ignore

        return edge_tts
    except ImportError as exc:
        raise RuntimeError(
            "edge-tts is required to synthesize clips. Install it with `pip install edge-tts`."
        ) from exc


def _decode_to_mono_16k(audio_path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode TTS audio file to mono 16 kHz float32 numpy array."""
    import soundfile as sf  # type: ignore

    try:
        audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        if sr != sample_rate:
            from scipy.signal import resample_poly  # type: ignore

            mono = resample_poly(mono, sample_rate, sr).astype(np.float32)
        return mono
    except Exception:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_tmp = Path(tmp.name)
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(audio_path),
                    "-ac",
                    "1",
                    "-ar",
                    str(sample_rate),
                    str(wav_tmp),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            audio, _sr = sf.read(str(wav_tmp), dtype="float32", always_2d=True)
            return audio.mean(axis=1)
        finally:
            wav_tmp.unlink(missing_ok=True)


async def _synthesize_edge_tts(
    phrase: str,
    voice: str,
    out_mp3: Path,
    rate: str = "+0%",
    max_attempts: int = 3,
    backoff_s: float = 0.5,
) -> None:
    edge_tts = _ensure_edge_tts()
    for attempt in range(1, max_attempts + 1):
        try:
            communicate = edge_tts.Communicate(phrase, voice=voice, rate=rate)
            await communicate.save(str(out_mp3))
            return
        except Exception:
            if attempt >= max_attempts:
                raise
            await asyncio.sleep(backoff_s * attempt)


def _load_ambient_paths(ambient_dir: Path | None) -> list[Path]:
    if ambient_dir is None or not ambient_dir.exists():
        return []
    return sorted(ambient_dir.glob("*.wav"))


def _is_cjk_char(ch: str) -> bool:
    return (
        "\u3400" <= ch <= "\u4dbf"
        or "\u4e00" <= ch <= "\u9fff"
        or "\uf900" <= ch <= "\ufaff"
    )


def _voices_for_phrase(phrase: str, voices: list[str]) -> list[str]:
    """Select compatible TTS voices for `phrase` based on script (CJK vs non-CJK)."""
    if not voices:
        return []
    has_cjk = any(_is_cjk_char(ch) for ch in phrase)
    if has_cjk:
        zh_voices = [v for v in voices if v.lower().startswith("zh-")]
        return zh_voices or list(voices)
    non_zh_voices = [v for v in voices if not v.lower().startswith("zh-")]
    return non_zh_voices or list(voices)


def generate_synthetic_dataset(
    out_dir: Path,
    wake_phrases: list[str],
    adv_phrases: list[str],
    voices: list[str] | None = None,
    count_per_phrase: int = 10,
    ambient_dir: Path | None = None,
    snr_min_db: float = -5.0,
    snr_max_db: float = 20.0,
    seed: int = 42,
) -> dict[str, int]:
    _ensure_edge_tts()
    import soundfile as sf  # type: ignore

    rng = np.random.default_rng(seed)
    voice_list = voices or list(DEFAULT_VOICES)
    ambient_paths = _load_ambient_paths(ambient_dir)

    wake_dir = out_dir / "wake_synth"
    hard_neg_dir = out_dir / "hard_neg_synth"
    wake_dir.mkdir(parents=True, exist_ok=True)
    hard_neg_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    manifest_records: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as existing_f:
            for line in existing_f:
                line = line.strip()
                if not line:
                    continue
                try:
                    existing_rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(existing_rec, dict):
                    wav_key = existing_rec.get("wav")
                    if isinstance(wav_key, str):
                        manifest_records[wav_key] = existing_rec

    counts = {"wake_synth": 0, "hard_neg_synth": 0}
    specs = (
        ("wake_synth", wake_dir, wake_phrases),
        ("hard_neg_synth", hard_neg_dir, adv_phrases),
    )

    with tempfile.TemporaryDirectory() as tmp_root:
        tmp_dir = Path(tmp_root)
        for bucket, bucket_dir, phrases in specs:
            for p_idx, phrase in enumerate(phrases):
                phrase = phrase.strip()
                if not phrase:
                    continue
                phrase_voices = _voices_for_phrase(phrase, voice_list)
                for i in range(count_per_phrase):
                    voice = phrase_voices[(p_idx + i) % len(phrase_voices)]
                    rate_pct = int(rng.integers(-15, 20))
                    rate_str = f"{rate_pct:+d}%"
                    mp3_path = tmp_dir / f"{bucket}_{p_idx}_{i}.mp3"
                    asyncio.run(_synthesize_edge_tts(phrase, voice, mp3_path, rate=rate_str))
                    mono = _decode_to_mono_16k(mp3_path, sample_rate=SAMPLE_RATE)

                    scenario = sample_random_scenario(rng)
                    stereo = simulate_far_field_stereo(mono, scenario, sample_rate=SAMPLE_RATE)

                    snr_db = float(rng.uniform(snr_min_db, snr_max_db))
                    ambient_name: str | None = None
                    if ambient_paths:
                        amb_path = ambient_paths[int(rng.integers(0, len(ambient_paths)))]
                        ambient_name = amb_path.name
                        amb_audio, amb_sr = sf.read(str(amb_path), dtype="float32", always_2d=True)
                        if amb_sr == SAMPLE_RATE:
                            stereo = mix_with_ambient(stereo, amb_audio, snr_db=snr_db, rng=rng)

                    out_name = f"{bucket}_{p_idx:02d}_{i:04d}.wav"
                    out_wav = bucket_dir / out_name
                    sf.write(str(out_wav), stereo, SAMPLE_RATE, subtype="PCM_16")
                    counts[bucket] += 1

                    wav_rel = f"{bucket}/{out_name}"
                    manifest_records[wav_rel] = {
                        "wav": wav_rel,
                        "bucket": bucket,
                        "phrase": phrase,
                        "voice": voice,
                        "rate": rate_str,
                        "snr_db": round(snr_db, 2),
                        "ambient": ambient_name,
                        "distance_m": round(scenario.distance_m, 2),
                        "azimuth_deg": round(scenario.azimuth_deg, 1),
                        "rt60_s": round(scenario.rt60_s, 3),
                    }

    tmp_manifest = manifest_path.with_suffix(".jsonl.tmp")
    with tmp_manifest.open("w", encoding="utf-8") as mf:
        for rec in manifest_records.values():
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_manifest.replace(manifest_path)

    return counts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate hybrid RIR+ambient synthetic wake dataset via edge-tts")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--wake-phrases", type=str, default=DEFAULT_WAKE_PHRASES)
    parser.add_argument("--adv-phrases", type=str, default=DEFAULT_ADV_PHRASES)
    parser.add_argument("--voices", type=str, default=",".join(DEFAULT_VOICES))
    parser.add_argument("--count-per-phrase", type=int, default=10)
    parser.add_argument("--ambient-dir", type=Path, default=None)
    parser.add_argument("--snr-min", type=float, default=-5.0)
    parser.add_argument("--snr-max", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    counts = generate_synthetic_dataset(
        out_dir=args.out_dir,
        wake_phrases=[p.strip() for p in args.wake_phrases.split(",") if p.strip()],
        adv_phrases=[p.strip() for p in args.adv_phrases.split(",") if p.strip()],
        voices=[v.strip() for v in args.voices.split(",") if v.strip()],
        count_per_phrase=args.count_per_phrase,
        ambient_dir=args.ambient_dir,
        snr_min_db=args.snr_min,
        snr_max_db=args.snr_max,
        seed=args.seed,
    )
    print(json.dumps({"summary": counts}))


if __name__ == "__main__":
    main()
