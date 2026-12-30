from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from .features import N_MELS, NUM_CHANNELS


class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_ch,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.depthwise(x)))
        return self.act(self.bn2(self.pointwise(x)))


class DualMicWakeNet(nn.Module):
    """Compact depthwise-separable ConvNet over `[B, 5, 40, T]` dual-mic features."""

    def __init__(self, num_classes: int = 2, base_channels: int = 32) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(NUM_CHANNELS, base_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            DepthwiseSeparableBlock(base_channels, base_channels * 2, stride=2),
            DepthwiseSeparableBlock(base_channels * 2, base_channels * 2, stride=1),
            DepthwiseSeparableBlock(base_channels * 2, base_channels * 4, stride=2),
            DepthwiseSeparableBlock(base_channels * 4, base_channels * 4, stride=1),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(base_channels * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


def export_onnx(
    model: nn.Module,
    out_path: Path,
    window_frames: int = 98,
    opset_version: int = 18,
    single_file: bool = True,
) -> None:
    model.eval()
    dummy = torch.zeros(1, NUM_CHANNELS, N_MELS, window_frames, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict = {
        "input_names": ["features"],
        "output_names": ["logits"],
        "dynamic_axes": {"features": {0: "batch", 3: "frames"}, "logits": {0: "batch"}},
        "opset_version": opset_version,
    }
    if single_file:
        # Use legacy exporter when available so weights stay embedded in a single .onnx file.
        kwargs["dynamo"] = False
    try:
        torch.onnx.export(model, dummy, str(out_path), **kwargs)
    except TypeError:
        kwargs.pop("dynamo", None)
        torch.onnx.export(model, dummy, str(out_path), **kwargs)
