from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from .classify import extract_timestamp_ms

DEFAULT_SAMPLE_RATE = 16_000
DEFAULT_HOP_LENGTH = 160
DEFAULT_WINDOW_FRAMES = 98
DEFAULT_HOP_FRAMES = 8  # 8 * 160 / 16000 = 80 ms


def _softmax_wake_prob(logits: Any) -> float:
    l0 = float(logits[0])
    l1 = float(logits[1])
    m = max(l0, l1)
    e0 = math.exp(l0 - m)
    e1 = math.exp(l1 - m)
    return e1 / (e0 + e1)


def default_thresholds(start: float = 0.10, stop: float = 0.95, step: float = 0.05) -> list[float]:
    vals: list[float] = []
    cur = start
    while cur <= stop + 1e-9:
        vals.append(round(cur, 2))
        cur += step
    return vals


def count_triggers(
    probs: list[float],
    threshold: float,
    patience: int = 2,
    cooldown_steps: int = 19,
) -> int:
    """Count wake triggers applying consecutive-frame patience and cooldown."""
    consec = 0
    cooldown = 0
    triggers = 0
    for p in probs:
        if cooldown > 0:
            cooldown -= 1
            consec = 0
            continue
        if p >= threshold:
            consec += 1
            if consec >= patience:
                triggers += 1
                consec = 0
                cooldown = cooldown_steps
        else:
            consec = 0
    return triggers


def evaluate_stream_scores(
    streams: list[dict[str, Any]],
    thresholds: list[float] | None = None,
    patience: int = 2,
    cooldown_ms: float = 1500.0,
    hop_frames: int = DEFAULT_HOP_FRAMES,
    hop_length: int = DEFAULT_HOP_LENGTH,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> list[dict[str, Any]]:
    """Sweep thresholds over precomputed streaming frame probabilities.

    Each entry in `streams` expects: `{"label": str, "probs": list[float], "duration_s": float}`.
    """
    sweep = thresholds or default_thresholds()
    hop_ms = (hop_frames * hop_length / float(sample_rate)) * 1000.0
    cooldown_steps = int(math.ceil(cooldown_ms / hop_ms)) if hop_ms > 0 else 0

    neg_duration_s = sum(float(s.get("duration_s", 0.0)) for s in streams if s.get("label") != "wake")
    total_hours = neg_duration_s / 3600.0

    rows: list[dict[str, Any]] = []
    for thr in sweep:
        tp = 0
        fn = 0
        fp = 0
        for item in streams:
            probs = item.get("probs", [])
            hits = count_triggers(
                probs,
                threshold=thr,
                patience=patience,
                cooldown_steps=cooldown_steps,
            )
            if item.get("label") == "wake":
                if hits > 0:
                    tp += 1
                else:
                    fn += 1
            else:
                fp += hits

        wake_total = tp + fn
        frr = (fn / wake_total) if wake_total > 0 else 0.0
        fa_per_hr = (fp / total_hours) if total_hours > 0 else 0.0
        rows.append(
            {
                "threshold": round(float(thr), 2),
                "frr": round(frr, 4),
                "fa_per_hr": round(fa_per_hr, 2),
                "tp": tp,
                "fn": fn,
                "fp": fp,
                "total_hours": round(total_hours, 4),
            }
        )
    return rows


def check_parity(
    onnx_path: Path,
    checkpoint_path: Path | None = None,
    window_frames: int = DEFAULT_WINDOW_FRAMES,
) -> float:
    """Compute max absolute logit difference between PyTorch `DualMicWakeNet` and ONNX Runtime."""
    import numpy as np
    import onnxruntime as ort  # type: ignore
    import torch

    from .model import DualMicWakeNet

    model = DualMicWakeNet()
    if checkpoint_path is not None:
        state = torch.load(str(checkpoint_path), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
    model.eval()

    rng = np.random.default_rng(0)
    sample = rng.standard_normal((1, 5, 40, window_frames)).astype(np.float32)

    with torch.no_grad():
        pt_logits = model(torch.from_numpy(sample)).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_logits = session.run(None, {input_name: sample})[0]
    return float(np.max(np.abs(pt_logits - ort_logits)))


def _collect_eval_clips(
    data_dir: Path | None,
    labels_path: Path | None,
    wav_dir: Path | None,
) -> list[tuple[Path, str]]:
    clips: list[tuple[Path, str]] = []
    quarantined: set[str] = set()
    if labels_path and labels_path.exists():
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
                if isinstance(wav_name, str) and rec.get("quarantined") is True:
                    quarantined.add(wav_name)

    if data_dir is not None:
        for folder in ("neg", "hard_neg", "wake"):
            sub = data_dir / folder
            if not sub.exists():
                continue
            for wav in sorted(sub.glob("*.wav")):
                if wav.name in quarantined:
                    continue
                clips.append((wav, folder))
    elif wav_dir is not None:
        for wav in sorted(wav_dir.glob("*.wav")):
            if wav.name in quarantined:
                continue
            clips.append((wav, "neg"))

    clips.sort(key=lambda item: (extract_timestamp_ms(item[0].name) or 0.0, item[0].name))
    return clips


def run_streaming_eval(
    onnx_path: Path,
    data_dir: Path | None = None,
    labels_path: Path | None = None,
    wav_dir: Path | None = None,
    patience: int = 2,
    cooldown_ms: float = 1500.0,
    window_frames: int = DEFAULT_WINDOW_FRAMES,
    hop_frames: int = DEFAULT_HOP_FRAMES,
    gain: float = 1.0,
    normalize: bool = True,
    norm_target_rms: float | None = None,
    norm_floor_rms: float | None = None,
    return_streams: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import numpy as np
    import onnxruntime as ort  # type: ignore
    import soundfile as sf  # type: ignore

    from .features import (
        HOP_LENGTH,
        N_FFT,
        NORM_FLOOR_RMS,
        NORM_TARGET_RMS,
        SAMPLE_RATE,
        extract_dual_channel_features,
    )

    target_rms = NORM_TARGET_RMS if norm_target_rms is None else float(norm_target_rms)
    floor_rms = NORM_FLOOR_RMS if norm_floor_rms is None else float(norm_floor_rms)
    window_samples = (window_frames - 1) * HOP_LENGTH + N_FFT
    hop_samples = hop_frames * HOP_LENGTH

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    clips = _collect_eval_clips(data_dir, labels_path, wav_dir)
    streams: list[dict[str, Any]] = []
    for wav_path, label in clips:
        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        if sr != SAMPLE_RATE:
            continue
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        elif audio.shape[1] > 2:
            audio = audio[:, :2]

        if gain != 1.0:
            audio = audio * np.float32(gain)

        n_samples = audio.shape[0]
        probs: list[float] = []
        if n_samples < window_samples:
            pad = np.zeros((window_samples - n_samples, 2), dtype=np.float32)
            chunk_audio = np.concatenate([audio, pad], axis=0)
            feats = extract_dual_channel_features(
                chunk_audio,
                normalize=normalize,
                target_rms=target_rms,
                floor_rms=floor_rms,
            )
            logits = session.run(None, {input_name: feats[None, ...].astype(np.float32)})[0][0]
            probs.append(_softmax_wake_prob(logits))
        else:
            for start in range(0, n_samples - window_samples + 1, hop_samples):
                chunk_audio = audio[start : start + window_samples]
                feats = extract_dual_channel_features(
                    chunk_audio,
                    normalize=normalize,
                    target_rms=target_rms,
                    floor_rms=floor_rms,
                )
                logits = session.run(None, {input_name: feats[None, ...].astype(np.float32)})[0][0]
                probs.append(_softmax_wake_prob(logits))

        duration_s = n_samples / float(SAMPLE_RATE)
        streams.append(
            {
                "wav": wav_path.name,
                "label": label,
                "probs": probs,
                "max_prob": round(max(probs) if probs else 0.0, 4),
                "duration_s": round(duration_s, 4),
            }
        )

    rows = evaluate_stream_scores(
        streams,
        patience=patience,
        cooldown_ms=cooldown_ms,
        hop_frames=hop_frames,
    )
    if return_streams:
        return rows, streams
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Streaming threshold sweep & ONNX parity evaluator")
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--wav-dir", type=Path, default=None)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--cooldown-ms", type=float, default=1500.0)
    parser.add_argument("--window-frames", type=int, default=DEFAULT_WINDOW_FRAMES)
    parser.add_argument("--hop-frames", type=int, default=DEFAULT_HOP_FRAMES)
    parser.add_argument("--gain", type=float, default=1.0)
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--details", action="store_true", help="Include per-clip max_prob in output JSON")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--parity-checkpoint", type=Path, default=None)
    parser.add_argument("--check-parity", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    payload: dict[str, Any] = {}
    if args.check_parity or args.parity_checkpoint is not None:
        max_diff = check_parity(
            onnx_path=args.onnx,
            checkpoint_path=args.parity_checkpoint,
            window_frames=args.window_frames,
        )
        payload["parity_max_abs_diff"] = max_diff
        print(json.dumps({"parity_max_abs_diff": max_diff}))

    if args.data_dir is not None or args.wav_dir is not None:
        result = run_streaming_eval(
            onnx_path=args.onnx,
            data_dir=args.data_dir,
            labels_path=args.labels,
            wav_dir=args.wav_dir,
            patience=args.patience,
            cooldown_ms=args.cooldown_ms,
            window_frames=args.window_frames,
            hop_frames=args.hop_frames,
            gain=args.gain,
            normalize=not args.no_normalize,
            return_streams=args.details,
        )
        if args.details:
            rows, streams = result  # type: ignore[misc]
            payload["clips"] = [
                {"wav": s["wav"], "label": s["label"], "max_prob": s["max_prob"], "duration_s": s["duration_s"]}
                for s in streams
            ]
        else:
            rows = result  # type: ignore[assignment]
        payload["sweep"] = rows
        print(f"{'thr':>5} {'frr':>8} {'fa/hr':>8} {'tp':>5} {'fn':>5} {'fp':>5} {'hours':>8}")
        for r in rows:
            print(
                f"{r['threshold']:>5.2f} {r['frr']:>8.4f} {r['fa_per_hr']:>8.2f} "
                f"{r['tp']:>5d} {r['fn']:>5d} {r['fp']:>5d} {r['total_hours']:>8.4f}"
            )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
