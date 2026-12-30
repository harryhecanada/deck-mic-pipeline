from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .features import SAMPLE_RATE, extract_dual_channel_features
from .model import DualMicWakeNet, export_onnx


class StereoWakeDataset(Dataset):
    def __init__(self, root: Path, window_frames: int = 98) -> None:
        self.window_frames = window_frames
        self.items: list[tuple[Path, int]] = []
        for label_name, label_idx in (("neg", 0), ("wake", 1)):
            folder = root / label_name
            if folder.exists():
                for wav in sorted(folder.glob("*.wav")):
                    self.items.append((wav, label_idx))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        wav_path, label = self.items[idx]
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

        return torch.from_numpy(feats), label


def train(data_dir: Path, out_onnx: Path, epochs: int, batch_size: int, lr: float) -> None:
    dataset = StereoWakeDataset(data_dir)
    if len(dataset) == 0:
        raise RuntimeError(f"no WAV files found under {data_dir}/wake or {data_dir}/neg")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = DualMicWakeNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * y.size(0)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += int(y.size(0))
        print(f"epoch {epoch:02d}/{epochs}: loss={total_loss / total:.4f} acc={correct / total:.3f}")

    export_onnx(model.cpu(), out_onnx)
    print(f"exported ONNX model to {out_onnx}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train dual-mic Steam Deck wake-word model")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("wake_dualmic.onnx"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    train(args.data_dir, args.out, args.epochs, args.batch_size, args.lr)


if __name__ == "__main__":
    main()
