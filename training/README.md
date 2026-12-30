# deck-wake-train

Dual-mic far-field wake-word training pipeline for Steam Deck (`acp5x` stereo mic array, ~75 mm spacing).

## Feature Contract (Matches `crates/deck-wake`)

- Sample rate: `16000 Hz`
- FFT size: `512` (periodic Hann window)
- Hop length: `160` (10 ms)
- Mel bins: `40` (`80 Hz` to `7600 Hz`, HTK scale)
- Channel order (`[5, 40, T]`): `[left_log_mel, right_log_mel, ILD, cos(IPD), sin(IPD)]`

## Usage

```bash
cd training
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python3 -m deck_wake_train.train --data-dir ./data --out wake_dualmic.onnx --epochs 20
```
