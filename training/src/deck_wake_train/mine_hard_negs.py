from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from .classify import extract_timestamp_ms

DEFAULT_SAMPLE_RATE = 16_000
DEFAULT_HOP_LENGTH = 160
DEFAULT_WINDOW_FRAMES = 98
DEFAULT_HOP_FRAMES = 8  # 8 * 160 / 16000 = 80 ms
EXCLUDED_MINE_DIRS = frozenset(
    {"wake", "wake_synth", "hard_neg_mined", "hard_neg_synth", "ambiguous"}
)


def _discover_wav_files(input_dir: Path, out_dir: Path | None = None) -> list[Path]:
    """Recursively find WAV files under `input_dir`, skipping excluded and output buckets."""
    out_resolved = out_dir.resolve() if out_dir is not None else None
    wavs: list[Path] = []
    for root, dirnames, filenames in os.walk(input_dir, followlinks=False):
        root_path = Path(root)
        if out_resolved is not None and root_path.resolve() == out_resolved:
            dirnames[:] = []
            continue

        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d.lower() in EXCLUDED_MINE_DIRS or d.startswith("."):
                continue
            if out_resolved is not None and (root_path / d).resolve() == out_resolved:
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            wav_path = root_path / fname
            if wav_path.suffix.lower() == ".wav":
                wavs.append(wav_path)
    return sorted(wavs)


def _is_masked(wav_path: Path, input_dir: Path, masked: set[str]) -> bool:
    rel = wav_path.relative_to(input_dir).as_posix()
    return wav_path.name in masked or rel in masked


def _output_clip_name(wav_path: Path, input_dir: Path, hit_idx: int, start_frame: int) -> str:
    rel = wav_path.relative_to(input_dir).as_posix()
    if wav_path.parent != input_dir:
        digest = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:6]
        return f"{wav_path.stem}_{digest}_hn_{hit_idx:03d}_f{start_frame}.wav"
    return f"{wav_path.stem}_hn_{hit_idx:03d}_f{start_frame}.wav"


def _softmax_wake_prob(logits: Any) -> float:
    l0 = float(logits[0])
    l1 = float(logits[1])
    m = max(l0, l1)
    e0 = math.exp(l0 - m)
    e1 = math.exp(l1 - m)
    return e1 / (e0 + e1)


def find_hard_negative_windows(
    probs: list[float],
    hop_frames: int = DEFAULT_HOP_FRAMES,
    threshold: float = 0.15,
    min_gap_ms: float = 500.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    hop_length: int = DEFAULT_HOP_LENGTH,
) -> list[tuple[int, float]]:
    """Select `(start_frame, score)` windows exceeding `threshold` with refractory gap.

    Returns non-overlapping triggers spaced by at least `min_gap_ms`.
    """
    hop_ms = (hop_frames * hop_length / float(sample_rate)) * 1000.0
    min_gap_steps = max(1, int(math.ceil(min_gap_ms / hop_ms))) if hop_ms > 0 else 1

    hits: list[tuple[int, float]] = []
    last_step = -min_gap_steps
    for step_idx, p in enumerate(probs):
        if p <= threshold:
            continue
        if step_idx - last_step < min_gap_steps:
            continue
        hits.append((step_idx * hop_frames, float(p)))
        last_step = step_idx
    return hits


def _load_masked_filenames(labels_path: Path | None) -> set[str]:
    masked: set[str] = set()
    if labels_path is None or not labels_path.exists():
        return masked
    with labels_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            wav_name = rec.get("wav") or rec.get("filename")
            if not isinstance(wav_name, str):
                continue
            if rec.get("label") == "wake" or rec.get("quarantined") is True:
                masked.add(wav_name)
    return masked


def _ensure_onnxruntime() -> Any:
    try:
        import onnxruntime as ort  # type: ignore

        return ort
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is required for hard-negative mining. Install it with `pip install onnxruntime`."
        ) from exc


def mine_hard_negatives(
    onnx_path: Path,
    input_dir: Path,
    out_dir: Path,
    labels_path: Path | None = None,
    threshold: float = 0.15,
    min_gap_ms: float = 500.0,
    window_frames: int = DEFAULT_WINDOW_FRAMES,
    hop_frames: int = DEFAULT_HOP_FRAMES,
) -> dict[str, int]:
    import numpy as np
    import soundfile as sf  # type: ignore

    from .features import HOP_LENGTH, SAMPLE_RATE, extract_dual_channel_features

    ort = _ensure_onnxruntime()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    masked = _load_masked_filenames(labels_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    mined_jsonl = out_dir / "mined.jsonl"

    wavs = _discover_wav_files(input_dir, out_dir=out_dir)
    counts = {"scanned": 0, "skipped": 0, "mined": 0}
    win_samples = (window_frames - 1) * HOP_LENGTH + 512

    with mined_jsonl.open("w", encoding="utf-8") as mf:
        for wav_path in wavs:
            if _is_masked(wav_path, input_dir, masked):
                counts["skipped"] += 1
                continue

            audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
            if sr != SAMPLE_RATE:
                counts["skipped"] += 1
                continue
            if audio.shape[1] == 1:
                audio = np.repeat(audio, 2, axis=1)
            elif audio.shape[1] > 2:
                audio = audio[:, :2]

            feats = extract_dual_channel_features(audio)
            total_frames = feats.shape[2]
            if total_frames < window_frames:
                counts["skipped"] += 1
                continue

            probs: list[float] = []
            for start in range(0, total_frames - window_frames + 1, hop_frames):
                chunk = feats[None, :, :, start : start + window_frames].astype(np.float32)
                logits = session.run(None, {input_name: chunk})[0][0]
                probs.append(_softmax_wake_prob(logits))

            hits = find_hard_negative_windows(
                probs,
                hop_frames=hop_frames,
                threshold=threshold,
                min_gap_ms=min_gap_ms,
            )
            counts["scanned"] += 1

            base_ts = extract_timestamp_ms(wav_path.name)
            for hit_idx, (start_frame, score) in enumerate(hits):
                start_sample = start_frame * HOP_LENGTH
                end_sample = min(audio.shape[0], start_sample + win_samples)
                seg = audio[start_sample:end_sample]
                if seg.shape[0] < win_samples:
                    pad = np.zeros((win_samples - seg.shape[0], 2), dtype=np.float32)
                    seg = np.concatenate([seg, pad], axis=0)

                out_name = _output_clip_name(wav_path, input_dir, hit_idx, start_frame)
                sf.write(str(out_dir / out_name), seg, SAMPLE_RATE, subtype="PCM_16")
                counts["mined"] += 1

                rec = {
                    "wav": out_name,
                    "source_wav": wav_path.relative_to(input_dir).as_posix(),
                    "start_frame": start_frame,
                    "start_ms": round(start_frame * HOP_LENGTH / SAMPLE_RATE * 1000.0, 1),
                    "p_wake": round(score, 4),
                    "source_timestamp_ms": base_ts,
                }
                mf.write(json.dumps(rec) + "\n")

    return counts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mine hard-negative stereo windows using an ONNX wake model")
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=None, help="labels.jsonl to exclude wake & quarantined clips")
    parser.add_argument("--threshold", type=float, default=0.15)
    parser.add_argument("--min-gap-ms", type=float, default=500.0)
    parser.add_argument("--window-frames", type=int, default=DEFAULT_WINDOW_FRAMES)
    parser.add_argument("--hop-frames", type=int, default=DEFAULT_HOP_FRAMES)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    counts = mine_hard_negatives(
        onnx_path=args.onnx,
        input_dir=args.input_dir,
        out_dir=args.out_dir,
        labels_path=args.labels,
        threshold=args.threshold,
        min_gap_ms=args.min_gap_ms,
        window_frames=args.window_frames,
        hop_frames=args.hop_frames,
    )
    print(json.dumps({"summary": counts}))


if __name__ == "__main__":
    main()
