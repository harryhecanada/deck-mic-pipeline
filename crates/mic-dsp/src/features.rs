use std::f32::consts::PI;
use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 512;
pub const HOP_LENGTH: usize = 160;
pub const N_MELS: usize = 40;
pub const F_MIN: f32 = 80.0;
pub const F_MAX: f32 = 7600.0;
pub const NUM_CHANNELS: usize = 5;

const N_BINS: usize = N_FFT / 2 + 1;
const EPS: f32 = 1e-6;

/// Single STFT frame of dual-mic features: `[L_log_mel, R_log_mel, ILD, cos(IPD), sin(IPD)]`.
#[derive(Debug, Clone)]
pub struct FeatureFrame {
    pub data: [[f32; N_MELS]; NUM_CHANNELS],
}

pub struct DualChannelFeatures {
    fft: Arc<dyn Fft<f32>>,
    window: [f32; N_FFT],
    mel_filters: Vec<[f32; N_BINS]>,
    buf_l: Vec<Complex<f32>>,
    buf_r: Vec<Complex<f32>>,
}

impl DualChannelFeatures {
    pub fn new() -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(N_FFT);

        let mut window = [0.0f32; N_FFT];
        for (i, w) in window.iter_mut().enumerate() {
            *w = 0.5 * (1.0 - (2.0 * PI * i as f32 / N_FFT as f32).cos());
        }

        let mel_filters = build_mel_filterbank(SAMPLE_RATE, N_FFT, N_MELS, F_MIN, F_MAX);

        Self {
            fft,
            window,
            mel_filters,
            buf_l: vec![Complex::new(0.0, 0.0); N_FFT],
            buf_r: vec![Complex::new(0.0, 0.0); N_FFT],
        }
    }

    pub fn extract_frames(&mut self, stereo_16k: &[[f32; 2]]) -> Vec<FeatureFrame> {
        if stereo_16k.len() < N_FFT {
            return Vec::new();
        }
        let num_frames = (stereo_16k.len() - N_FFT) / HOP_LENGTH + 1;
        let mut out = Vec::with_capacity(num_frames);

        for f in 0..num_frames {
            let start = f * HOP_LENGTH;
            for i in 0..N_FFT {
                let w = self.window[i];
                self.buf_l[i] = Complex::new(stereo_16k[start + i][0] * w, 0.0);
                self.buf_r[i] = Complex::new(stereo_16k[start + i][1] * w, 0.0);
            }
            self.fft.process(&mut self.buf_l);
            self.fft.process(&mut self.buf_r);

            let mut data = [[0.0f32; N_MELS]; NUM_CHANNELS];
            for (m, filter) in self.mel_filters.iter().enumerate() {
                let mut pow_l = 0.0f32;
                let mut pow_r = 0.0f32;
                let mut cross_re = 0.0f32;
                let mut cross_im = 0.0f32;

                for k in 0..N_BINS {
                    let w = filter[k];
                    if w == 0.0 {
                        continue;
                    }
                    let xl = self.buf_l[k];
                    let xr = self.buf_r[k];
                    pow_l += w * xl.norm_sqr();
                    pow_r += w * xr.norm_sqr();
                    let cross = xl * xr.conj();
                    cross_re += w * cross.re;
                    cross_im += w * cross.im;
                }

                let log_l = (pow_l + EPS).ln();
                let log_r = (pow_r + EPS).ln();
                let ild = log_l - log_r;
                let cross_mag = (cross_re * cross_re + cross_im * cross_im).sqrt() + EPS;

                data[0][m] = log_l;
                data[1][m] = log_r;
                data[2][m] = ild;
                data[3][m] = cross_re / cross_mag;
                data[4][m] = cross_im / cross_mag;
            }
            out.push(FeatureFrame { data });
        }
        out
    }
}

impl Default for DualChannelFeatures {
    fn default() -> Self {
        Self::new()
    }
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

fn build_mel_filterbank(
    sample_rate: usize,
    n_fft: usize,
    n_mels: usize,
    f_min: f32,
    f_max: f32,
) -> Vec<[f32; N_BINS]> {
    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);
    let mut mel_points = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let frac = i as f32 / (n_mels + 1) as f32;
        mel_points.push(mel_to_hz(mel_min + frac * (mel_max - mel_min)));
    }

    let bin_hz = sample_rate as f32 / n_fft as f32;
    let mut filters = vec![[0.0f32; N_BINS]; n_mels];
    for m in 0..n_mels {
        let f_left = mel_points[m];
        let f_center = mel_points[m + 1];
        let f_right = mel_points[m + 2];

        for k in 0..N_BINS {
            let freq = k as f32 * bin_hz;
            if freq >= f_left && freq <= f_center && f_center > f_left {
                filters[m][k] = (freq - f_left) / (f_center - f_left);
            } else if freq > f_center && freq <= f_right && f_right > f_center {
                filters[m][k] = (f_right - freq) / (f_right - f_center);
            }
        }
    }
    filters
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_expected_frame_count_and_spatial_cues() {
        let mut extractor = DualChannelFeatures::new();
        let n = 1600;
        let stereo: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                let s = (2.0 * PI * 1000.0 * t).sin();
                [s, 0.5 * s]
            })
            .collect();

        let frames = extractor.extract_frames(&stereo);
        assert_eq!(frames.len(), (n - N_FFT) / HOP_LENGTH + 1);
        let mid = &frames[frames.len() / 2].data;
        let max_ild = mid[2].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(max_ild > 1.0, "expected positive ILD, got {max_ild}");
        let max_cos = mid[3].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(max_cos > 0.9, "expected cos(IPD) ~ 1.0, got {max_cos}");
    }
}
