# deck-mic-pipeline

Steam Deck dual-mic far-field audio DSP pipeline, virtual ALSA/PipeWire microphone output, and neural wake-word training suite.

Designed as a standalone audio front-end that feeds a cleaned 16 kHz mono far-field stream into any standard Linux application—including [`deck-assistant`](../deck-assistant), which consumes generic ALSA/PipeWire microphones without hardware-specific DSP coupling.

## Workspace Layout

- `crates/mic-dsp` — Dual-mic far-field DSP (`DcFilter`, `Downsampler3x`, `GccPhatBeamformer`, `StereoRingBuffer`, 5-channel `DualChannelFeatures` at 16 kHz / FFT 512 / hop 160 / 40 mels, stereo WAV I/O via `hound`, and feature-gated `cpal` capture behind `live-audio`).
- `crates/mic-output` — Virtual Linux microphone output (`VirtualMicSink` trait, `StdoutPcmSink` for raw 16 kHz mono `s16le` PCM piping to `pw-cat`/`pw-record`/ALSA `snd-aloop`, and `PipeWireLoopbackConfig` generator).
- `crates/mic-cli` (`deck-mic`) — CLI with `mic-check`, `record-sample`, `run-pipeline`, and `print-pipewire-conf`.
- `training/` — PyTorch dual-mic far-field training pipeline (`pyroomacoustics` RIR simulation, spatial feature parity with `mic-dsp`, ONNX opset 17 export).

## Build & Test

```bash
cargo check --workspace
cargo test --workspace
python3 -m py_compile training/src/deck_wake_train/*.py
```

Enable live ALSA/PipeWire capture on target hardware (requires `alsa-lib` / `libasound2-dev`):

```bash
cargo build --release --workspace --features mic-cli/live-audio
```

## Feeding `deck-assistant` via Virtual PipeWire / ALSA Mic

1. Generate and install the PipeWire virtual source drop-in:

```bash
mkdir -p ~/.config/pipewire/pipewire.conf.d
deck-mic print-pipewire-conf --virtual-source-name deck-farfield-mic \
  > ~/.config/pipewire/pipewire.conf.d/50-deck-farfield-mic.conf
systemctl --user restart pipewire
```

2. Pipe the beamformed 16 kHz mono `s16le` stream into PipeWire (or an ALSA `snd-aloop` device):

```bash
deck-mic run-pipeline --virtual-source-name deck-farfield-mic \
  | pw-cat --playback --raw --rate 16000 --channels 1 --format s16 --target deck-farfield-mic -
```

3. Point [`deck-assistant`](../deck-assistant) at the virtual microphone in `config/default.toml`:

```toml
[audio]
device = "deck-farfield-mic"
sample_rate = 16000
channels = 1
```

## CLI Examples

```bash
deck-mic mic-check --duration-secs 3
deck-mic record-sample --label wake --distance-m 2.5 --out sample.wav
deck-mic run-pipeline --virtual-source-name deck-farfield-mic
deck-mic print-pipewire-conf --virtual-source-name deck-farfield-mic
```
