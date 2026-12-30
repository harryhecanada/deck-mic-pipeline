use std::time::Duration;

use crate::AudioError;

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
