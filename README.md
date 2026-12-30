# deck-mic-pipeline

Dedicated Steam Deck dual-mic far-field audio DSP pipeline, virtual Linux microphone output (`deck-farfield-mic`), and PyTorch/ONNX dual-mic wake-word training suite.

Publishes a cleaned 16 kHz mono far-field stream as a standard PipeWire/ALSA virtual microphone so any Linux application, including [`deck-assistant`](https://github.com/harryhecanada/deck-assistant), consumes it without hardware-specific DSP coupling.

## Project Ecosystem (Strict Repo Boundaries)

| Repository | Responsibility |
| --- | --- |
| [`harryhecanada/deck-mic-pipeline`](https://github.com/harryhecanada/deck-mic-pipeline) (this repo) | Stereo `acp5x` dual-mic capture, GCC-PHAT beamforming, PipeWire virtual mic (`deck-farfield-mic`), sample recorder, and PyTorch/ONNX training pipeline |
| [`harryhecanada/deck-assistant`](https://github.com/harryhecanada/deck-assistant) | Core Home Assistant Mode daemon consuming a generic Linux ALSA/PipeWire mic |
| [`harryhecanada/deck-assistant-ui`](https://github.com/harryhecanada/deck-assistant-ui) | Standalone 7-inch Nest Hub Max frontend UI |

**Boundary rule for agents.** Keep all Steam Deck microphone geometry, stereo beamforming, virtual mic plumbing, and model training strictly in this repository. Output must remain a generic Linux audio interface (`deck-farfield-mic` or raw 16 kHz mono `s16le` PCM).

## Hardware & PipeWire Ground Truth (Steam Deck)

- **Capture device:** `alsa_input.pci-0000_04_00.5-platform-acp5x_mach.0.HiFi__Mic__source` (`s32le 2ch 48000Hz` stereo internal mics).
- **Virtual mic output:** `deck-mic setup-virtual-mic` idempotently creates null sink `deck_farfield_sink` and remapped PipeWire source `deck-farfield-mic`.
- **PipeWire stdio note:** Always pass `--raw` to `pw-record` and `pw-cat --playback` when streaming raw PCM over stdin/stdout (otherwise `libsndfile` fails with format-not-recognised).

## Workspace Layout

- `crates/mic-dsp` owns `DcFilter`, `Downsampler3x` (48 kHz to 16 kHz), `GccPhatBeamformer`, `StereoRingBuffer`, 5-channel `DualChannelFeatures` (16 kHz, FFT 512, hop 160, 40 mels: `[L_mel, R_mel, ILD, cos(IPD), sin(IPD)]`), stereo WAV I/O, and `SubprocessStereoCapture` (`pw-record --raw` / `arecord`, plus optional `cpal` behind `live-audio`).
- `crates/mic-output` owns `VirtualMicSink`, `PipeWireVirtualMic` (`pactl` idempotent setup), `PipeWirePlaybackSink` (`pw-cat --playback --raw` / `aplay`), `StdoutPcmSink`, and `PipeWireLoopbackConfig`.
- `crates/mic-cli` (`deck-mic`) provides `setup-virtual-mic`, `mic-check`, `record-sample`, `run-pipeline`, and `print-pipewire-conf`.
- `training/` contains the PyTorch dual-mic far-field RIR simulator (`pyroomacoustics`), feature extractor matching `crates/mic-dsp`, `DualMicWakeNet`, and ONNX opset 17 export (designed for GPU training on `homepc`).

## Agentic Workflow & Multi-Developer Guide

1. **Sync before editing.** Always run `git fetch origin && git pull --rebase origin main` before starting work.
2. **Keep feature parity between Rust and Python.** Any change to FFT size, hop length, mel bins, or channel ordering in `crates/mic-dsp/src/features.rs` must be mirrored in `training/src/deck_wake_train/features.py`.
3. **Verify before deploying or pushing:**
   ```bash
   cargo check --workspace
   cargo test --workspace
   cargo build --release
   python3 -m py_compile training/src/deck_wake_train/*.py
   ```
4. **Deploy to Steam Deck** (from an `x86_64` Linux host with glibc <= 2.43):
   ```bash
   scp target/release/deck-mic steamdeck:/tmp/deck-mic
   ssh steamdeck 'sudo install -Dm755 /tmp/deck-mic /usr/bin/deck-mic && systemctl --user restart deck-mic-pipeline.service'
   ```
5. **Verify live on Steam Deck:**
   ```bash
   ssh steamdeck '/usr/bin/deck-mic mic-check --duration-secs 2 --json'
   ssh steamdeck 'journalctl --user -u deck-mic-pipeline.service -n 5 --no-pager'
   ```

## CLI Examples

```bash
deck-mic setup-virtual-mic
deck-mic mic-check --duration-secs 2 --json
deck-mic record-sample --label wake --distance-m 2.0 --duration-secs 3 --out ~/wake-samples/wake_001.wav
deck-mic run-pipeline --virtual-sink deck_farfield_sink
```
