from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .features import SAMPLE_RATE, extract_dual_channel_features
from .model import DualMicWakeNet, export_onnx


def collect_items(root: Path, hard_neg_weight: float = 2.5) -> list[tuple[Path, int, float, str]]:
    items: list[tuple[Path, int, float, str]] = []
    specs = (
        ("neg", 0, 1.0),
        ("hard_neg", 0, float(hard_neg_weight)),
        ("wake", 1, 1.0),
    )
    for folder_name, label_idx, weight in specs:
        folder = root / folder_name
        if folder.exists():
            for wav in sorted(folder.glob("*.wav")):
                items.append((wav, label_idx, weight, folder_name))
    return items


class StereoWakeDataset(Dataset):
    def __init__(
        self,
        items: list[tuple[Path, int, float, str]],
        window_frames: int = 98,
    ) -> None:
        self.window_frames = window_frames
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, float, str]:
        wav_path, label, weight, source = self.items[idx]
        audio, sr = sf.read(wav_path, dtype="float32", always_2d=True)
        if sr != SAMPLE_RATE:
            raise ValueError(f"{wav_path}: expected {SAMPLE_RATE} Hz, got {sr} Hz")
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        elif audio.shape[1] > 2:
            audio = audio[:, :2]

        feats = extract_dual_channel_features(audio)
        t = feats.shape[2]
        if t < self.window_frames:
            pad = np.zeros((feats.shape[0], feats.shape[1], self.window_frames - t), dtype=np.float32)
            feats = np.concatenate([feats, pad], axis=2)
        elif t > self.window_frames:
            feats = feats[:, :, : self.window_frames]

        return torch.from_numpy(feats), label, weight, source


def split_items(
    items: list[tuple[Path, int, float, str]],
    val_split: float,
    seed: int,
) -> tuple[list[tuple[Path, int, float, str]], list[tuple[Path, int, float, str]]]:
    if val_split <= 0.0 or len(items) < 2:
        return list(items), []

    shuffled = list(items)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    val_size = int(round(len(shuffled) * val_split))
    if val_size <= 0 or val_size >= len(shuffled):
        return shuffled, []
    return shuffled[val_size:], shuffled[:val_size]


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
                if source == "wake":
                    wake_total += 1
                    if pred == 1:
                        wake_tp += 1
                elif source == "hard_neg":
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
    val_split: float = 0.15,
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)

    all_items = collect_items(data_dir, hard_neg_weight=hard_neg_weight)
    if not all_items:
        raise RuntimeError(f"no WAV files found under {data_dir}/wake, {data_dir}/hard_neg, or {data_dir}/neg")

    train_items, val_items = split_items(all_items, val_split=val_split, seed=seed)
    train_dataset = StereoWakeDataset(train_items)
    val_dataset = StereoWakeDataset(val_items) if val_items else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False) if val_dataset else None

    model = DualMicWakeNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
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
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(
        args.data_dir,
        args.out,
        args.epochs,
        args.batch_size,
        args.lr,
        hard_neg_weight=args.hard_neg_weight,
        val_split=args.val_split,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
