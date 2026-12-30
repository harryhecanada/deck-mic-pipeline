use std::io::{self, Read};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::time::Duration;

use crate::AudioError;

const BYTES_PER_STEREO_S16_FRAME: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CaptureBackend {
    #[default]
    PipeWire,
    Alsa,
}

#[derive(Debug, Clone)]
pub struct CaptureStats {
    pub sample_rate: u32,
    pub frames_captured: usize,
    pub rms_left_db: f32,
    pub rms_right_db: f32,
}

impl CaptureStats {
    pub fn from_samples(sample_rate: u32, samples: &[[f32; 2]]) -> Self {
        let n = samples.len().max(1) as f32;
        let sum_l: f32 = samples.iter().map(|s| s[0] * s[0]).sum();
        let sum_r: f32 = samples.iter().map(|s| s[1] * s[1]).sum();
        let rms_l = (sum_l / n).sqrt().max(1e-7);
        let rms_r = (sum_r / n).sqrt().max(1e-7);
        Self {
            sample_rate,
            frames_captured: samples.len(),
            rms_left_db: 20.0 * rms_l.log10(),
            rms_right_db: 20.0 * rms_r.log10(),
        }
    }
}

pub fn build_capture_command(
    backend: CaptureBackend,
    device: Option<&str>,
    sample_rate: u32,
) -> (String, Vec<String>) {
    let rate = sample_rate.to_string();
    match backend {
        CaptureBackend::PipeWire => {
            let mut args = Vec::with_capacity(9);
            if let Some(target) = device.filter(|s| !s.is_empty()) {
                args.push("--target".into());
                args.push(target.into());
            }
            args.extend([
                "--raw".into(),
                "--format".into(),
                "s16".into(),
                "--rate".into(),
                rate,
                "--channels".into(),
                "2".into(),
                "-".into(),
            ]);
            ("pw-record".into(), args)
        }
        CaptureBackend::Alsa => {
            let mut args = Vec::with_capacity(11);
            if let Some(dev) = device.filter(|s| !s.is_empty()) {
                args.push("-D".into());
                args.push(dev.into());
            }
            args.extend([
                "-f".into(),
                "S16_LE".into(),
                "-r".into(),
                rate,
                "-c".into(),
                "2".into(),
                "-t".into(),
                "raw".into(),
                "-".into(),
            ]);
            ("arecord".into(), args)
        }
    }
}

pub fn decode_s16le_stereo(bytes: &[u8], out: &mut [[f32; 2]]) -> (usize, usize) {
    let max_frames = (bytes.len() / BYTES_PER_STEREO_S16_FRAME).min(out.len());
    let scale = 1.0 / i16::MAX as f32;
    for (i, chunk) in bytes[..max_frames * BYTES_PER_STEREO_S16_FRAME]
        .chunks_exact(BYTES_PER_STEREO_S16_FRAME)
        .enumerate()
    {
        let l = i16::from_le_bytes([chunk[0], chunk[1]]) as f32 * scale;
        let r = i16::from_le_bytes([chunk[2], chunk[3]]) as f32 * scale;
        out[i] = [l.clamp(-1.0, 1.0), r.clamp(-1.0, 1.0)];
    }
    (max_frames, max_frames * BYTES_PER_STEREO_S16_FRAME)
}

pub struct SubprocessStereoCapture {
    child: Child,
    stdout: ChildStdout,
    sample_rate: u32,
    backend: CaptureBackend,
    residual: [u8; BYTES_PER_STEREO_S16_FRAME],
    residual_len: usize,
    raw_buf: Vec<u8>,
}

pub type PipeWireStereoCapture = SubprocessStereoCapture;

impl SubprocessStereoCapture {
    pub fn spawn(
        backend: CaptureBackend,
        device: Option<&str>,
        sample_rate: u32,
    ) -> Result<Self, AudioError> {
        let (program, args) = build_capture_command(backend, device, sample_rate);
        let mut child = Command::new(&program)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| AudioError::Device(format!("failed to spawn `{program}`: {e}")))?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| AudioError::Device(format!("`{program}` stdout pipe unavailable")))?;

        Ok(Self {
            child,
            stdout,
            sample_rate,
            backend,
            residual: [0u8; BYTES_PER_STEREO_S16_FRAME],
            residual_len: 0,
            raw_buf: Vec::new(),
        })
    }

    pub fn pipewire(target: Option<&str>, sample_rate: u32) -> Result<Self, AudioError> {
        Self::spawn(CaptureBackend::PipeWire, target, sample_rate)
    }

    pub fn alsa(device: Option<&str>, sample_rate: u32) -> Result<Self, AudioError> {
        Self::spawn(CaptureBackend::Alsa, device, sample_rate)
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn backend(&self) -> CaptureBackend {
        self.backend
    }

    pub fn read_frames(&mut self, out: &mut [[f32; 2]]) -> Result<usize, AudioError> {
        if out.is_empty() {
            return Ok(0);
        }

        let mut filled = 0usize;
        while filled < out.len() {
            let needed_bytes = (out.len() - filled) * BYTES_PER_STEREO_S16_FRAME;
            self.raw_buf.clear();
            self.raw_buf
                .extend_from_slice(&self.residual[..self.residual_len]);
            let start = self.residual_len;
            self.residual_len = 0;

            let to_read = needed_bytes.saturating_sub(start).max(BYTES_PER_STEREO_S16_FRAME);
            self.raw_buf.resize(start + to_read, 0);

            let n = loop {
                match self.stdout.read(&mut self.raw_buf[start..]) {
                    Ok(n) => break n,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(AudioError::Io(e)),
                }
            };

            let total_bytes = start + n;
            if n == 0 {
                if total_bytes >= BYTES_PER_STEREO_S16_FRAME {
                    let (frames, _) =
                        decode_s16le_stereo(&self.raw_buf[..total_bytes], &mut out[filled..]);
                    filled += frames;
                }
                if filled == 0 {
                    if let Ok(Some(status)) = self.child.try_wait() {
                        if !status.success() {
                            return Err(AudioError::Device(format!(
                                "capture process exited with status {status}"
                            )));
                        }
                    }
                }
                break;
            }

            let (frames, consumed) =
                decode_s16le_stereo(&self.raw_buf[..total_bytes], &mut out[filled..]);
            filled += frames;

            let leftover = total_bytes - consumed;
            if leftover > 0 {
                debug_assert!(leftover < BYTES_PER_STEREO_S16_FRAME);
                self.residual[..leftover]
                    .copy_from_slice(&self.raw_buf[consumed..total_bytes]);
                self.residual_len = leftover;
            }
        }

        Ok(filled)
    }

    pub fn read_exact_frames(&mut self, count: usize) -> Result<Vec<[f32; 2]>, AudioError> {
        let mut samples = vec![[0.0f32; 2]; count];
        let mut offset = 0usize;
        while offset < count {
            let n = self.read_frames(&mut samples[offset..])?;
            if n == 0 {
                samples.truncate(offset);
                break;
            }
            offset += n;
        }
        Ok(samples)
    }

    pub fn stop(&mut self) -> Result<(), AudioError> {
        let _ = self.child.kill();
        let _ = self.child.wait();
        Ok(())
    }
}

impl Drop for SubprocessStereoCapture {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(feature = "live-audio")]
pub fn record_stereo_samples(
    device_hint: Option<&str>,
    duration: Duration,
) -> Result<(u32, Vec<[f32; 2]>), AudioError> {
    use std::sync::{Arc, Mutex};

    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

    let host = cpal::default_host();
    let device = match device_hint {
        Some(hint) => host
            .input_devices()
            .map_err(|e| AudioError::Device(e.to_string()))?
            .find(|d| d.name().map(|n| n.contains(hint)).unwrap_or(false))
            .or_else(|| host.default_input_device()),
        None => host.default_input_device(),
    }
    .ok_or_else(|| AudioError::Device("no input audio device found".into()))?;

    let config = device
        .default_input_config()
        .map_err(|e| AudioError::Device(e.to_string()))?;
    let sample_rate = config.sample_rate().0;
    let channels = config.channels() as usize;
    let collected: Arc<Mutex<Vec<[f32; 2]>>> = Arc::new(Mutex::new(Vec::new()));
    let collected_cb = Arc::clone(&collected);

    let err_fn = |err| eprintln!("audio input stream error: {err}");
    let stream = match config.sample_format() {
        cpal::SampleFormat::F32 => device.build_input_stream(
            &config.into(),
            move |data: &[f32], _| {
                if let Ok(mut guard) = collected_cb.lock() {
                    for frame in data.chunks(channels.max(1)) {
                        let l = frame[0];
                        let r = if frame.len() > 1 { frame[1] } else { l };
                        guard.push([l, r]);
                    }
                }
            },
            err_fn,
            None,
        ),
        cpal::SampleFormat::I16 => device.build_input_stream(
            &config.into(),
            move |data: &[i16], _| {
                if let Ok(mut guard) = collected_cb.lock() {
                    for frame in data.chunks(channels.max(1)) {
                        let l = frame[0] as f32 / i16::MAX as f32;
                        let r = if frame.len() > 1 {
                            frame[1] as f32 / i16::MAX as f32
                        } else {
                            l
                        };
                        guard.push([l, r]);
                    }
                }
            },
            err_fn,
            None,
        ),
        other => {
            return Err(AudioError::Device(format!(
                "unsupported sample format: {other:?}"
            )))
        }
    }
    .map_err(|e| AudioError::Device(e.to_string()))?;

    stream
        .play()
        .map_err(|e| AudioError::Device(e.to_string()))?;
    std::thread::sleep(duration);
    drop(stream);

    let samples = collected
        .lock()
        .map_err(|_| AudioError::Device("capture buffer lock poisoned".into()))?
        .clone();
    Ok((sample_rate, samples))
}

#[cfg(not(feature = "live-audio"))]
pub fn record_stereo_samples(
    _device_hint: Option<&str>,
    _duration: Duration,
) -> Result<(u32, Vec<[f32; 2]>), AudioError> {
    Err(AudioError::LiveAudioDisabled)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_pipewire_capture_args_with_target() {
        let (prog, args) = build_capture_command(
            CaptureBackend::PipeWire,
            Some("alsa_input.pci-0000_04_00.5-platform-acp5x_mach.0.HiFi__Mic__source"),
            48_000,
        );
        assert_eq!(prog, "pw-record");
        assert_eq!(
            args,
            vec![
                "--target",
                "alsa_input.pci-0000_04_00.5-platform-acp5x_mach.0.HiFi__Mic__source",
                "--raw",
                "--format",
                "s16",
                "--rate",
                "48000",
                "--channels",
                "2",
                "-",
            ]
        );
    }

    #[test]
    fn build_pipewire_capture_args_default_target() {
        let (prog, args) = build_capture_command(CaptureBackend::PipeWire, None, 48_000);
        assert_eq!(prog, "pw-record");
        assert_eq!(
            args,
            vec!["--raw", "--format", "s16", "--rate", "48000", "--channels", "2", "-"]
        );
    }

    #[test]
    fn build_alsa_capture_args_with_device() {
        let (prog, args) = build_capture_command(CaptureBackend::Alsa, Some("hw:1,0"), 48_000);
        assert_eq!(prog, "arecord");
        assert_eq!(
            args,
            vec![
                "-D", "hw:1,0", "-f", "S16_LE", "-r", "48000", "-c", "2", "-t", "raw", "-",
            ]
        );
    }

    #[test]
    fn decode_s16le_stereo_handles_partial_trailing_bytes() {
        let mut raw = Vec::new();
        raw.extend_from_slice(&i16::MAX.to_le_bytes());
        raw.extend_from_slice(&(-i16::MAX).to_le_bytes());
        raw.extend_from_slice(&0i16.to_le_bytes());
        raw.extend_from_slice(&16384i16.to_le_bytes());
        raw.push(0xAA);

        let mut out = [[0.0; 2]; 4];
        let (frames, consumed) = decode_s16le_stereo(&raw, &mut out);
        assert_eq!(frames, 2);
        assert_eq!(consumed, 8);
        assert!((out[0][0] - 1.0).abs() < 1e-4);
        assert!((out[0][1] + 1.0).abs() < 1e-4);
        assert_eq!(out[1][0], 0.0);
        assert!((out[1][1] - 0.5).abs() < 1e-3);
    }
}
