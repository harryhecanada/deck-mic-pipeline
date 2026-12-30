pub mod capture;
pub mod dsp;
pub mod features;
pub mod wav;

pub use capture::{
    build_capture_command, decode_s16le_stereo, record_stereo_samples, CaptureBackend,
    CaptureStats, PipeWireStereoCapture, SubprocessStereoCapture,
};
pub use dsp::{DcFilter, Downsampler3x, GccPhatBeamformer, StereoRingBuffer, TdoaEstimate};
pub use features::{
    DualChannelFeatures, FeatureFrame, F_MAX, F_MIN, HOP_LENGTH, NUM_CHANNELS, N_FFT, N_MELS,
    SAMPLE_RATE,
};
pub use wav::{read_stereo_wav, write_stereo_wav};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("WAV I/O error: {0}")]
    Wav(#[from] hound::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("live audio capture is not enabled in this build (compile with --features live-audio)")]
    LiveAudioDisabled,
    #[error("audio device error: {0}")]
    Device(String),
}
