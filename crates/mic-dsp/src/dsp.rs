use std::f32::consts::PI;
use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

const SPEED_OF_SOUND_MPS: f32 = 343.0;

#[derive(Debug, Clone)]
pub struct DcFilter {
    r: f32,
    prev_in: [f32; 2],
    prev_out: [f32; 2],
}

impl DcFilter {
    pub fn new(r: f32) -> Self {
        Self {
            r: r.clamp(0.9, 0.9999),
            prev_in: [0.0; 2],
            prev_out: [0.0; 2],
        }
    }

    pub fn process_frame(&mut self, frame: [f32; 2]) -> [f32; 2] {
        let mut out = [0.0; 2];
        for ch in 0..2 {
            let y = frame[ch] - self.prev_in[ch] + self.r * self.prev_out[ch];
            self.prev_in[ch] = frame[ch];
            self.prev_out[ch] = y;
            out[ch] = y;
        }
        out
    }

    pub fn process_slice(&mut self, frames: &mut [[f32; 2]]) {
        for frame in frames.iter_mut() {
            *frame = self.process_frame(*frame);
        }
    }
}

impl Default for DcFilter {
    fn default() -> Self {
        Self::new(0.995)
    }
}

#[derive(Debug, Clone)]
pub struct Downsampler3x {
    taps: [f32; 15],
    history: [[f32; 2]; 15],
    phase: usize,
}

impl Downsampler3x {
    pub fn new() -> Self {
        // 15-tap Hann-windowed sinc low-pass at normalized cutoff ~0.15 (7.2 kHz @ 48 kHz)
        let mut taps = [0.0f32; 15];
        let fc = 0.15f32;
        let mid = 7isize;
        let mut sum = 0.0f32;
        for (i, tap) in taps.iter_mut().enumerate() {
            let n = i as isize - mid;
            let sinc = if n == 0 {
                2.0 * fc
            } else {
                let x = 2.0 * PI * fc * n as f32;
                x.sin() / (PI * n as f32)
            };
            let win = 0.5 * (1.0 - (2.0 * PI * i as f32 / 14.0).cos());
            *tap = sinc * win;
            sum += *tap;
        }
        for tap in taps.iter_mut() {
            *tap /= sum;
        }
        Self {
            taps,
            history: [[0.0; 2]; 15],
            phase: 0,
        }
    }

    pub fn process(&mut self, input_48k: &[[f32; 2]]) -> Vec<[f32; 2]> {
        let mut out = Vec::with_capacity(input_48k.len() / 3 + 1);
        for &sample in input_48k {
            self.history.rotate_right(1);
            self.history[0] = sample;
            if self.phase == 0 {
                let mut acc = [0.0f32; 2];
                for (h, &t) in self.history.iter().zip(self.taps.iter()) {
                    acc[0] += h[0] * t;
                    acc[1] += h[1] * t;
                }
                out.push(acc);
            }
            self.phase = (self.phase + 1) % 3;
        }
        out
    }
}

impl Default for Downsampler3x {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TdoaEstimate {
    pub lag_samples: f32,
    pub delay_secs: f32,
    pub azimuth_deg: f32,
    pub peak_coherence: f32,
}

pub struct GccPhatBeamformer {
    sample_rate: f32,
    mic_spacing_m: f32,
    frame_size: usize,
    fft_fwd: Arc<dyn Fft<f32>>,
    fft_inv: Arc<dyn Fft<f32>>,
    buf_l: Vec<Complex<f32>>,
    buf_r: Vec<Complex<f32>>,
    buf_cc: Vec<Complex<f32>>,
}

impl GccPhatBeamformer {
    pub fn new(sample_rate: u32, mic_spacing_m: f32, frame_size: usize) -> Self {
        assert!(frame_size >= 16 && frame_size.is_power_of_two());
        let mut planner = FftPlanner::<f32>::new();
        let fft_fwd = planner.plan_fft_forward(frame_size);
        let fft_inv = planner.plan_fft_inverse(frame_size);
        Self {
            sample_rate: sample_rate as f32,
            mic_spacing_m,
            frame_size,
            fft_fwd,
            fft_inv,
            buf_l: vec![Complex::new(0.0, 0.0); frame_size],
            buf_r: vec![Complex::new(0.0, 0.0); frame_size],
            buf_cc: vec![Complex::new(0.0, 0.0); frame_size],
        }
    }

    pub fn estimate_tdoa(&mut self, left: &[f32], right: &[f32]) -> TdoaEstimate {
        let n = self.frame_size;
        let copy_len = left.len().min(right.len()).min(n);
        for i in 0..n {
            if i < copy_len {
                let win = 0.5 * (1.0 - (2.0 * PI * i as f32 / copy_len as f32).cos());
                self.buf_l[i] = Complex::new(left[i] * win, 0.0);
                self.buf_r[i] = Complex::new(right[i] * win, 0.0);
            } else {
                self.buf_l[i] = Complex::new(0.0, 0.0);
                self.buf_r[i] = Complex::new(0.0, 0.0);
            }
        }

        self.fft_fwd.process(&mut self.buf_l);
        self.fft_fwd.process(&mut self.buf_r);

        for i in 0..n {
            let cross = self.buf_l[i] * self.buf_r[i].conj();
            let mag = cross.norm();
            self.buf_cc[i] = cross / (mag + 1e-8);
        }

        self.fft_inv.process(&mut self.buf_cc);

        let max_lag = ((self.mic_spacing_m * self.sample_rate / SPEED_OF_SOUND_MPS).ceil() as isize
            + 1)
        .min((n / 2 - 1) as isize);

        let at_lag = |lag: isize| -> f32 {
            let idx = lag.rem_euclid(n as isize) as usize;
            self.buf_cc[idx].re / n as f32
        };

        let mut best_lag = 0isize;
        let mut best_val = f32::NEG_INFINITY;
        for lag in -max_lag..=max_lag {
            let val = at_lag(lag);
            if val > best_val {
                best_val = val;
                best_lag = lag;
            }
        }

        let frac_offset = if best_lag > -max_lag && best_lag < max_lag {
            let y_prev = at_lag(best_lag - 1);
            let y_curr = best_val;
            let y_next = at_lag(best_lag + 1);
            let denom = y_prev - 2.0 * y_curr + y_next;
            if denom.abs() > 1e-9 {
                (0.5 * (y_prev - y_next) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            }
        } else {
            0.0
        };

        let lag_samples = best_lag as f32 + frac_offset;
        let delay_secs = lag_samples / self.sample_rate;
        let sin_theta = (delay_secs * SPEED_OF_SOUND_MPS / self.mic_spacing_m).clamp(-1.0, 1.0);
        let azimuth_deg = sin_theta.asin().to_degrees();

        TdoaEstimate {
            lag_samples,
            delay_secs,
            azimuth_deg,
            peak_coherence: best_val,
        }
    }

    pub fn beamform_delay_and_sum(&self, left: &[f32], right: &[f32], lag_samples: f32) -> Vec<f32> {
        let len = left.len().min(right.len());
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let r_pos = i as f32 - lag_samples;
            let r_val = sample_linear(right, r_pos);
            out.push(0.5 * (left[i] + r_val));
        }
        out
    }
}

fn sample_linear(samples: &[f32], pos: f32) -> f32 {
    if samples.is_empty() || pos < 0.0 || pos >= (samples.len() - 1) as f32 {
        return 0.0;
    }
    let idx = pos.floor() as usize;
    let frac = pos - idx as f32;
    samples[idx] * (1.0 - frac) + samples[idx + 1] * frac
}

#[derive(Debug, Clone)]
pub struct StereoRingBuffer {
    buf: Vec<[f32; 2]>,
    write_pos: usize,
    len: usize,
}

impl StereoRingBuffer {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0);
        Self {
            buf: vec![[0.0; 2]; capacity],
            write_pos: 0,
            len: 0,
        }
    }

    pub fn push(&mut self, frame: [f32; 2]) {
        self.buf[self.write_pos] = frame;
        self.write_pos = (self.write_pos + 1) % self.buf.len();
        if self.len < self.buf.len() {
            self.len += 1;
        }
    }

    pub fn push_slice(&mut self, frames: &[[f32; 2]]) {
        for &f in frames {
            self.push(f);
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    pub fn read_chronological(&self) -> Vec<[f32; 2]> {
        let mut out = Vec::with_capacity(self.len);
        if self.len == 0 {
            return out;
        }
        let start = if self.len == self.buf.len() {
            self.write_pos
        } else {
            0
        };
        for i in 0..self.len {
            out.push(self.buf[(start + i) % self.buf.len()]);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_filter_removes_constant_offset() {
        let mut dc = DcFilter::default();
        let mut out = [0.0; 2];
        for _ in 0..4000 {
            out = dc.process_frame([0.5, -0.25]);
        }
        assert!(out[0].abs() < 1e-3);
        assert!(out[1].abs() < 1e-3);
    }

    #[test]
    fn gcc_phat_recovers_known_delay_and_boosts_beamform() {
        let sr = 16_000u32;
        let n = 512;
        let delay = 2usize;
        let mut base = vec![0.0f32; n + delay];
        for (i, sample) in base.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            *sample = (2.0 * PI * 700.0 * t).sin()
                + 0.6 * (2.0 * PI * 1900.0 * t).sin()
                + 0.4 * (2.0 * PI * 3100.0 * t).sin();
        }
        let right = &base[delay..delay + n];
        let left = &base[0..n];

        let mut bf = GccPhatBeamformer::new(sr, 0.075, n);
        let est = bf.estimate_tdoa(left, right);
        assert!(
            (est.lag_samples - delay as f32).abs() < 0.25,
            "expected lag ~{delay}, got {}",
            est.lag_samples
        );
        assert!(est.azimuth_deg > 10.0);

        let aligned = bf.beamform_delay_and_sum(left, right, est.lag_samples);
        let rms_left = (left.iter().map(|x| x * x).sum::<f32>() / n as f32).sqrt();
        let rms_out = (aligned.iter().map(|x| x * x).sum::<f32>() / n as f32).sqrt();
        assert!((rms_out - rms_left).abs() < 0.05);
    }

    #[test]
    fn downsampler_reduces_length_by_three() {
        let mut ds = Downsampler3x::new();
        let input: Vec<[f32; 2]> = (0..480)
            .map(|i| {
                let v = (2.0 * PI * 440.0 * i as f32 / 48_000.0).sin();
                [v, v]
            })
            .collect();
        let output = ds.process(&input);
        assert_eq!(output.len(), 160);
    }

    #[test]
    fn ring_buffer_preserves_latest_order() {
        let mut rb = StereoRingBuffer::new(3);
        for i in 1..=5 {
            rb.push([i as f32, -(i as f32)]);
        }
        assert_eq!(rb.len(), 3);
        assert_eq!(
            rb.read_chronological(),
            vec![[3.0, -3.0], [4.0, -4.0], [5.0, -5.0]]
        );
    }
}
