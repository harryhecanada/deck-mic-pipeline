from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .classify import extract_timestamp_ms, load_sidecar
from .features import (
    HOP_LENGTH,
    N_FFT,
    NORM_FLOOR_RMS,
    NORM_TARGET_RMS,
    SAMPLE_RATE,
    WINDOW_FRAMES,
    extract_dual_channel_features,
)
from .model import DualMicWakeNet, export_onnx
from .synth_dataset import mix_with_ambient

SYNTH_SOURCES = frozenset({"wake_synth", "hard_neg_synth", "hard_neg_mined"})


def resample_stereo_speed(audio: np.ndarray, speed: float) -> np.ndarray:
    """Time-resample stereo `(N, 2)` audio by `speed` (>1.0 = faster/shorter)."""
    if audio.shape[0] < 2 or abs(speed - 1.0) < 1e-4:
        return audio
    n_in = audio.shape[0]
    n_out = max(2, int(round(n_in / float(speed))))
    idx = np.linspace(0.0, float(n_in - 1), num=n_out, dtype=np.float64)
    idx_base = np.arange(n_in, dtype=np.float64)
    out = np.empty((n_out, 2), dtype=np.float32)
    out[:, 0] = np.interp(idx, idx_base, audio[:, 0])
    out[:, 1] = np.interp(idx, idx_base, audio[:, 1])
    return out


def _load_labels_index(root: Path) -> dict[str, dict[str, Any]]:
    labels_path = root / "labels.jsonl"
    index: dict[str, dict[str, Any]] = {}
    if not labels_path.exists():
        return index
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
            if isinstance(wav_name, str):
                index[wav_name] = rec
    return index


def collect_items(
    root: Path,
    hard_neg_weight: float = 2.5,
    include_synth: bool = True,
    hard_neg_mined_weight: float = 4.0,
    exclude_names: set[str] | None = None,
) -> list[tuple[Path, int, float, str]]:
    """Collect training WAVs while skipping quarantined records from `labels.jsonl`."""
    labels_idx = _load_labels_index(root)
    excluded = exclude_names or set()
    items: list[tuple[Path, int, float, str]] = []
    specs: list[tuple[str, int, float]] = [
        ("neg", 0, 1.0),
        ("hard_neg", 0, float(hard_neg_weight)),
        ("wake", 1, 1.0),
    ]
    if include_synth:
        specs.extend(
            [
                ("hard_neg_synth", 0, float(hard_neg_weight)),
                ("hard_neg_mined", 0, float(hard_neg_mined_weight)),
                ("wake_synth", 1, 1.0),
            ]
        )

    for folder_name, label_idx, weight in specs:
        folder = root / folder_name
        if not folder.exists():
            continue
        for wav in sorted(folder.glob("*.wav")):
            if wav.name in excluded or f"{folder_name}/{wav.name}" in excluded:
                continue
            rec = labels_idx.get(wav.name)
            if rec is not None and rec.get("quarantined") is True and folder_name in ("neg", "hard_neg", "wake"):
                continue
            items.append((wav, label_idx, weight, folder_name))
    return items


def apply_spec_augment(
    feats: np.ndarray,
    max_freq_mask: int = 6,
    max_time_mask: int = 12,
    num_masks: int = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply random frequency and time masking to `[C, F, T]` features."""
    out = feats.copy()
    _c, n_freq, n_time = out.shape
    gen = rng if rng is not None else np.random.default_rng()
    for _ in range(num_masks):
        if max_freq_mask > 0 and n_freq > 1:
            fw = int(gen.integers(0, min(max_freq_mask, n_freq - 1) + 1))
            if fw > 0:
                f0 = int(gen.integers(0, n_freq - fw + 1))
                out[:, f0 : f0 + fw, :] = 0.0
        if max_time_mask > 0 and n_time > 1:
            tw = int(gen.integers(0, min(max_time_mask, n_time - 1) + 1))
            if tw > 0:
                t0 = int(gen.integers(0, n_time - tw + 1))
                out[:, :, t0 : t0 + tw] = 0.0
    return out


class FocalLoss(nn.Module):
    """Binary/multi-class Focal Loss with configurable false-positive penalty."""

    def __init__(self, gamma: float = 2.0, fp_penalty: float = 5.0, reduction: str = "none") -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.fp_penalty = float(fp_penalty)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        focal_term = (1.0 - pt).pow(self.gamma)
        # Penalize true-negative (label==0) misclassifications higher to suppress false alarms
        alpha = torch.where(targets == 0, logits.new_tensor(self.fp_penalty), logits.new_tensor(1.0))
        loss = alpha * focal_term * ce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class StereoWakeDataset(Dataset):
    def __init__(
        self,
        items: list[tuple[Path, int, float, str]],
        window_frames: int = WINDOW_FRAMES,
        augment: bool = False,
        t_end_map: dict[str, float] | None = None,
        jitter_ms: float = 150.0,
        spec_augment: bool = True,
        gain_min: float = 0.2,
        gain_max: float = 2.0,
        noise_max: float = 0.002,
        normalize: bool = True,
        norm_target_rms: float = NORM_TARGET_RMS,
        norm_floor_rms: float = NORM_FLOOR_RMS,
        ambient_audio: np.ndarray | None = None,
        ambient_prob: float = 0.0,
        ambient_snr_min: float = 15.0,
        ambient_snr_max: float = 35.0,
        ambient_synth_only: bool = False,
        speed_prob: float = 0.0,
        speed_min: float = 0.70,
        speed_max: float = 1.35,
    ) -> None:
        self.window_frames = window_frames
        self.window_samples = (window_frames - 1) * HOP_LENGTH + N_FFT
        self.items = items
        self.augment = augment
        self.t_end_map = t_end_map or {}
        self.jitter_ms = float(jitter_ms)
        self.spec_augment = spec_augment
        self.gain_min = float(gain_min)
        self.gain_max = float(gain_max)
        self.noise_max = float(noise_max)
        self.normalize = bool(normalize)
        self.norm_target_rms = float(norm_target_rms)
        self.norm_floor_rms = float(norm_floor_rms)
        self.ambient_audio = ambient_audio
        self.ambient_prob = float(ambient_prob)
        self.ambient_snr_min = float(ambient_snr_min)
        self.ambient_snr_max = float(ambient_snr_max)
        self.ambient_synth_only = bool(ambient_synth_only)
        self.speed_prob = float(speed_prob)
        self.speed_min = float(speed_min)
        self.speed_max = float(speed_max)

    def __len__(self) -> int:
        return len(self.items)

    def _crop_or_pad_audio(self, audio: np.ndarray, t_end: float | None) -> np.ndarray:
        n = audio.shape[0]
        win = self.window_samples
        if n < win:
            missing = win - n
            if self.augment and missing > 0:
                left_pad = int(np.random.randint(0, missing + 1))
                right_pad = missing - left_pad
                return np.concatenate(
                    [
                        np.zeros((left_pad, 2), dtype=np.float32),
                        audio,
                        np.zeros((right_pad, 2), dtype=np.float32),
                    ],
                    axis=0,
                )
            pad = np.zeros((missing, 2), dtype=np.float32)
            return np.concatenate([audio, pad], axis=0)

        if n == win:
            return audio

        if t_end is not None:
            end_sample = int(round(t_end * SAMPLE_RATE))
            if self.augment and self.jitter_ms > 0.0:
                jitter_samples = int(round(self.jitter_ms / 1000.0 * SAMPLE_RATE))
                end_sample += int(np.random.randint(-jitter_samples, jitter_samples + 1))
            trailing_margin = min(1600, win // 6)
            start = end_sample - (win - trailing_margin)
            start = max(0, min(n - win, start))
            return audio[start : start + win]

        start = int(np.random.randint(0, n - win + 1)) if self.augment else 0
        return audio[start : start + win]

    def _crop_or_pad(self, feats: np.ndarray, t_end: float | None) -> np.ndarray:
        t = feats.shape[2]
        if t < self.window_frames:
            missing = self.window_frames - t
            if self.augment and missing > 0:
                left_pad = int(np.random.randint(0, missing + 1))
                right_pad = missing - left_pad
                return np.concatenate(
                    [
                        np.zeros((feats.shape[0], feats.shape[1], left_pad), dtype=np.float32),
                        feats,
                        np.zeros((feats.shape[0], feats.shape[1], right_pad), dtype=np.float32),
                    ],
                    axis=2,
                )
            pad = np.zeros((feats.shape[0], feats.shape[1], missing), dtype=np.float32)
            return np.concatenate([feats, pad], axis=2)

        if t == self.window_frames:
            return feats

        if t_end is not None:
            end_frame = int(round(t_end * SAMPLE_RATE / HOP_LENGTH))
            if self.augment and self.jitter_ms > 0.0:
                jitter_frames = int(round(self.jitter_ms / 1000.0 * SAMPLE_RATE / HOP_LENGTH))
                end_frame += int(np.random.randint(-jitter_frames, jitter_frames + 1))
            trailing_margin = min(10, self.window_frames // 6)
            start = end_frame - (self.window_frames - trailing_margin)
            start = max(0, min(t - self.window_frames, start))
            return feats[:, :, start : start + self.window_frames]

        start = int(np.random.randint(0, t - self.window_frames + 1)) if self.augment else 0
        return feats[:, :, start : start + self.window_frames]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, float, str]:
        wav_path, label, weight, source = self.items[idx]
        audio, sr = sf.read(wav_path, dtype="float32", always_2d=True)
        if sr != SAMPLE_RATE:
            raise ValueError(f"{wav_path}: expected {SAMPLE_RATE} Hz, got {sr} Hz")
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        elif audio.shape[1] > 2:
            audio = audio[:, :2]

        # Speed jitter before crop/pad so time-stretched syllables stay centered cleanly.
        t_end = self.t_end_map.get(wav_path.name)
        if self.augment and self.speed_prob > 0.0 and np.random.random() < self.speed_prob:
            speed = float(np.random.uniform(self.speed_min, self.speed_max))
            audio = resample_stereo_speed(audio, speed)
            if t_end is not None:
                t_end = t_end / speed

        # Crop/pad in time domain FIRST so RMS normalization matches streaming runtime windows.
        audio = self._crop_or_pad_audio(audio, t_end=t_end)

        if self.augment:
            if (
                self.ambient_audio is not None
                and self.ambient_prob > 0.0
                and (not self.ambient_synth_only or source in SYNTH_SOURCES)
                and np.random.random() < self.ambient_prob
            ):
                snr_db = float(np.random.uniform(self.ambient_snr_min, self.ambient_snr_max))
                rng = np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
                audio = mix_with_ambient(audio, self.ambient_audio, snr_db=snr_db, rng=rng)
            gain = float(np.random.uniform(self.gain_min, self.gain_max))
            noise_std = float(np.random.uniform(0.0, self.noise_max))
            audio = audio * gain
            if noise_std > 0.0:
                audio = audio + np.random.normal(0.0, noise_std, size=audio.shape).astype(np.float32)

        feats = extract_dual_channel_features(
            audio,
            normalize=self.normalize,
            target_rms=self.norm_target_rms,
            floor_rms=self.norm_floor_rms,
        )
        if self.augment and self.spec_augment:
            feats = apply_spec_augment(feats)

        return torch.from_numpy(feats), label, weight, source


def _item_timestamp_ms(wav_path: Path, labels_idx: dict[str, dict[str, Any]]) -> float:
    rec = labels_idx.get(wav_path.name)
    ts = extract_timestamp_ms(wav_path.name, rec)
    if ts is not None:
        return ts
    sidecar = load_sidecar(wav_path)
    ts = extract_timestamp_ms(wav_path.name, sidecar)
    if ts is not None:
        return ts
    return 0.0


def split_items(
    items: list[tuple[Path, int, float, str]],
    val_split: float,
    seed: int,
    split_mode: str = "chronological",
    labels_idx: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[tuple[Path, int, float, str]], list[tuple[Path, int, float, str]]]:
    """Split dataset chronologically (default, oldest -> newest) or stratified by bucket.

    Synthetic and mined hard-negative items are always assigned to the training split.
    """
    if val_split <= 0.0 or len(items) < 2:
        return list(items), []

    real_items = [it for it in items if it[3] not in SYNTH_SOURCES]
    synth_items = [it for it in items if it[3] in SYNTH_SOURCES]

    if split_mode == "chronological":
        idx = labels_idx or {}
        ordered = sorted(real_items, key=lambda it: (_item_timestamp_ms(it[0], idx), it[0].name))
        if len(ordered) < 2:
            return ordered + synth_items, []
        val_size = max(1, min(len(ordered) - 1, int(round(len(ordered) * val_split))))
        train_out = ordered[:-val_size] + synth_items
        val_out = ordered[-val_size:]
        return train_out, val_out

    rng = random.Random(seed)
    buckets: dict[str, list[tuple[Path, int, float, str]]] = {}
    for item in real_items:
        buckets.setdefault(item[3], []).append(item)

    train_out: list[tuple[Path, int, float, str]] = []
    val_out: list[tuple[Path, int, float, str]] = []
    for key in sorted(buckets):
        group = list(buckets[key])
        rng.shuffle(group)
        if len(group) < 2:
            train_out.extend(group)
            continue
        val_size = max(1, min(len(group) - 1, int(round(len(group) * val_split))))
        val_out.extend(group[:val_size])
        train_out.extend(group[val_size:])

    train_out.extend(synth_items)
    rng.shuffle(train_out)
    rng.shuffle(val_out)
    return train_out, val_out


def _bucket_counts(items: list[tuple[Path, int, float, str]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for _p, _y, _w, source in items:
        counts[source] = counts.get(source, 0) + 1
    return counts


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    correct = 0
    total = 0
    wake_tp = 0
    wake_total = 0
    neg_fp = 0
    neg_total = 0
    hard_neg_fp = 0
    hard_neg_total = 0

    with torch.no_grad():
        for x, y, _w, sources in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(dim=1)
            correct += int((preds == y).sum().item())
            total += int(y.size(0))
            for pred, target, source in zip(preds.cpu().tolist(), y.cpu().tolist(), sources):
                if source in ("wake", "wake_synth"):
                    wake_total += 1
                    if pred == 1:
                        wake_tp += 1
                elif source in ("hard_neg", "hard_neg_synth", "hard_neg_mined"):
                    hard_neg_total += 1
                    if pred == 1:
                        hard_neg_fp += 1
                else:
                    neg_total += 1
                    if pred == 1:
                        neg_fp += 1

    val_acc = correct / total if total > 0 else 0.0
    wake_recall = wake_tp / wake_total if wake_total > 0 else 0.0
    neg_fpr = neg_fp / neg_total if neg_total > 0 else 0.0
    hard_neg_fpr = hard_neg_fp / hard_neg_total if hard_neg_total > 0 else 0.0
    has_both = wake_total > 0 and (neg_total > 0 or hard_neg_total > 0)
    score = (wake_recall - hard_neg_fpr - neg_fpr) if has_both else val_acc
    return {
        "val_acc": val_acc,
        "wake_recall": wake_recall,
        "neg_fpr": neg_fpr,
        "hard_neg_fpr": hard_neg_fpr,
        "score": score,
    }


def train(
    data_dir: Path,
    out_onnx: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    hard_neg_weight: float = 2.5,
    wake_weight: float | None = None,
    augment: bool = True,
    val_split: float = 0.15,
    seed: int = 42,
    split_mode: str = "chronological",
    include_synth: bool = True,
    hard_neg_mined_weight: float = 4.0,
    loss_name: str = "ce",
    fp_penalty: float = 5.0,
    focal_gamma: float = 2.0,
    bf16: bool = False,
    gain_min: float = 0.2,
    gain_max: float = 2.0,
    noise_max: float = 0.002,
    normalize: bool = True,
    norm_target_rms: float = NORM_TARGET_RMS,
    norm_floor_rms: float = NORM_FLOOR_RMS,
    ambient_wav: Path | None = None,
    ambient_prob: float = 0.0,
    ambient_snr_min: float = 15.0,
    ambient_snr_max: float = 35.0,
    ambient_synth_only: bool = False,
    speed_prob: float = 0.0,
    speed_min: float = 0.70,
    speed_max: float = 1.35,
    exclude_names: set[str] | None = None,
    save_ckpt: Path | None = None,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)

    ambient_audio: np.ndarray | None = None
    if ambient_wav is not None and ambient_wav.exists():
        amb, amb_sr = sf.read(ambient_wav, dtype="float32", always_2d=True)
        if amb_sr != SAMPLE_RATE:
            raise ValueError(f"{ambient_wav}: expected {SAMPLE_RATE} Hz, got {amb_sr} Hz")
        if amb.shape[1] == 1:
            amb = np.repeat(amb, 2, axis=1)
        elif amb.shape[1] > 2:
            amb = amb[:, :2]
        ambient_audio = amb - np.mean(amb, axis=0, keepdims=True, dtype=np.float64).astype(np.float32)

    labels_idx = _load_labels_index(data_dir)
    all_items = collect_items(
        data_dir,
        hard_neg_weight=hard_neg_weight,
        include_synth=include_synth,
        hard_neg_mined_weight=hard_neg_mined_weight,
        exclude_names=exclude_names,
    )
    if not all_items:
        raise RuntimeError(f"no WAV files found under {data_dir}/wake, {data_dir}/hard_neg, or {data_dir}/neg")

    train_items, val_items = split_items(
        all_items,
        val_split=val_split,
        seed=seed,
        split_mode=split_mode,
        labels_idx=labels_idx,
    )
    train_counts = _bucket_counts(train_items)
    val_counts = _bucket_counts(val_items)

    eff_wake_weight = wake_weight
    if eff_wake_weight is None:
        n_neg_total = (
            train_counts.get("neg", 0)
            + train_counts.get("hard_neg", 0)
            + train_counts.get("hard_neg_synth", 0)
            + train_counts.get("hard_neg_mined", 0)
        )
        n_wake = train_counts.get("wake", 0) + train_counts.get("wake_synth", 0)
        eff_wake_weight = min(10.0, n_neg_total / max(1, n_wake)) if n_wake > 0 else 1.0

    train_items = [
        (p, y, float(eff_wake_weight) if src in ("wake", "wake_synth") else w, src)
        for p, y, w, src in train_items
    ]
    t_end_map = {
        name: float(rec["t_end"])
        for name, rec in labels_idx.items()
        if isinstance(rec.get("t_end"), (int, float))
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(bf16 and device.type == "cuda")
    print(
        f"split({split_mode}): train={train_counts} val={val_counts} "
        f"wake_weight={eff_wake_weight:.2f} hard_neg_weight={hard_neg_weight:.2f} "
        f"hard_neg_mined_weight={hard_neg_mined_weight:.2f} loss={loss_name} "
        f"fp_penalty={fp_penalty:.2f} bf16={use_bf16} augment={augment} "
        f"gain=[{gain_min:.2f},{gain_max:.2f}] norm={normalize}(target={norm_target_rms},floor={norm_floor_rms}) "
        f"amb={ambient_prob:.2f}({ambient_snr_min:.0f}-{ambient_snr_max:.0f}dB,synth_only={ambient_synth_only}) "
        f"speed={speed_prob:.2f}[{speed_min:.2f},{speed_max:.2f}]"
    )

    train_dataset = StereoWakeDataset(
        train_items,
        augment=augment,
        t_end_map=t_end_map,
        gain_min=gain_min,
        gain_max=gain_max,
        noise_max=noise_max,
        normalize=normalize,
        norm_target_rms=norm_target_rms,
        norm_floor_rms=norm_floor_rms,
        ambient_audio=ambient_audio,
        ambient_prob=ambient_prob,
        ambient_snr_min=ambient_snr_min,
        ambient_snr_max=ambient_snr_max,
        ambient_synth_only=ambient_synth_only,
        speed_prob=speed_prob,
        speed_min=speed_min,
        speed_max=speed_max,
    )
    val_dataset = (
        StereoWakeDataset(
            val_items,
            augment=False,
            t_end_map=t_end_map,
            normalize=normalize,
            norm_target_rms=norm_target_rms,
            norm_floor_rms=norm_floor_rms,
        )
        if val_items
        else None
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False) if val_dataset else None

    model = DualMicWakeNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    if loss_name == "focal":
        criterion: nn.Module = FocalLoss(gamma=focal_gamma, fp_penalty=fp_penalty, reduction="none")
    else:
        criterion = nn.CrossEntropyLoss(reduction="none")

    best_score = float("-inf")
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for x, y, w, _sources in train_loader:
            x = x.to(device)
            y = y.to(device)
            w = torch.as_tensor(w, dtype=torch.float32, device=device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(x)
                per_sample = criterion(logits, y)
                loss = (per_sample * w).mean()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * y.size(0)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += int(y.size(0))

        train_loss = total_loss / total
        train_acc = correct / total
        if val_loader is not None:
            metrics = evaluate(model, val_loader, device)
            if metrics["score"] >= best_score:
                best_score = metrics["score"]
                best_state = copy.deepcopy(model.state_dict())
            print(
                f"epoch {epoch:02d}/{epochs}: loss={train_loss:.4f} acc={train_acc:.3f} "
                f"val_acc={metrics['val_acc']:.3f} wake_recall={metrics['wake_recall']:.3f} "
                f"neg_fpr={metrics['neg_fpr']:.3f} hard_neg_fpr={metrics['hard_neg_fpr']:.3f}"
            )
        else:
            best_state = copy.deepcopy(model.state_dict())
            print(f"epoch {epoch:02d}/{epochs}: loss={train_loss:.4f} acc={train_acc:.3f}")

    model.load_state_dict(best_state)
    if save_ckpt is not None:
        save_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, str(save_ckpt))
        print(f"saved checkpoint to {save_ckpt}")
    export_onnx(model.cpu(), out_onnx)
    print(f"exported ONNX model to {out_onnx}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train dual-mic Steam Deck wake-word model")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("wake_dualmic.onnx"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hard-neg-weight", type=float, default=2.5)
    parser.add_argument("--hard-neg-mined-weight", type=float, default=4.0)
    parser.add_argument(
        "--wake-weight",
        type=str,
        default="auto",
        help="Sample weight for wake class ('auto' for capped inverse frequency, or float)",
    )
    parser.add_argument("--split-mode", choices=("chronological", "stratified"), default="chronological")
    synth_grp = parser.add_mutually_exclusive_group()
    synth_grp.add_argument("--include-synth", dest="include_synth", action="store_true", default=True)
    synth_grp.add_argument("--no-synth", dest="include_synth", action="store_false")
    parser.add_argument("--loss", choices=("ce", "focal"), default="ce")
    parser.add_argument("--fp-penalty", type=float, default=5.0)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--bf16", action="store_true", help="Enable CUDA bfloat16 autocast when available")
    parser.add_argument("--no-augment", action="store_true", help="Disable train-time gain/noise/shift/SpecAugment")
    parser.add_argument("--gain-min", type=float, default=0.2)
    parser.add_argument("--gain-max", type=float, default=2.0)
    parser.add_argument("--noise-max", type=float, default=0.002)
    parser.add_argument("--no-normalize", action="store_true", help="Disable silence-safe RMS normalization")
    parser.add_argument("--norm-target-rms", type=float, default=NORM_TARGET_RMS)
    parser.add_argument("--norm-floor-rms", type=float, default=NORM_FLOOR_RMS)
    parser.add_argument("--ambient-wav", type=Path, default=None, help="Stereo 16kHz ambient room noise WAV for SNR mixing")
    parser.add_argument("--ambient-prob", type=float, default=0.0, help="Probability of mixing ambient room noise")
    parser.add_argument("--ambient-snr-min", type=float, default=15.0)
    parser.add_argument("--ambient-snr-max", type=float, default=35.0)
    parser.add_argument("--ambient-synth-only", action="store_true", help="Mix ambient noise only into synth/mined sources")
    parser.add_argument("--speed-prob", type=float, default=0.0, help="Probability of time-resampling speed jitter")
    parser.add_argument("--speed-min", type=float, default=0.70)
    parser.add_argument("--speed-max", type=float, default=1.35)
    parser.add_argument("--exclude-list", type=Path, default=None, help="Text file of wav basenames or folder/name to exclude")
    parser.add_argument("--save-ckpt", type=Path, default=None, help="Optional path to save best PyTorch state_dict")
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    wake_w = None if args.wake_weight.strip().lower() == "auto" else float(args.wake_weight)
    exclude_names: set[str] | None = None
    if args.exclude_list is not None and args.exclude_list.exists():
        exclude_names = {
            line.strip()
            for line in args.exclude_list.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
    train(
        args.data_dir,
        args.out,
        args.epochs,
        args.batch_size,
        args.lr,
        hard_neg_weight=args.hard_neg_weight,
        wake_weight=wake_w,
        augment=not args.no_augment,
        val_split=args.val_split,
        seed=args.seed,
        split_mode=args.split_mode,
        include_synth=args.include_synth,
        hard_neg_mined_weight=args.hard_neg_mined_weight,
        loss_name=args.loss,
        fp_penalty=args.fp_penalty,
        focal_gamma=args.focal_gamma,
        bf16=args.bf16,
        gain_min=args.gain_min,
        gain_max=args.gain_max,
        noise_max=args.noise_max,
        normalize=not args.no_normalize,
        norm_target_rms=args.norm_target_rms,
        norm_floor_rms=args.norm_floor_rms,
        ambient_wav=args.ambient_wav,
        ambient_prob=args.ambient_prob,
        ambient_snr_min=args.ambient_snr_min,
        ambient_snr_max=args.ambient_snr_max,
        ambient_synth_only=args.ambient_synth_only,
        speed_prob=args.speed_prob,
        speed_min=args.speed_min,
        speed_max=args.speed_max,
        exclude_names=exclude_names,
        save_ckpt=args.save_ckpt,
    )


if __name__ == "__main__":
    main()
