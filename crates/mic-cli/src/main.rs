use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use mic_dsp::{
    read_stereo_wav, record_stereo_samples, write_stereo_wav, CaptureStats, DcFilter,
    Downsampler3x, GccPhatBeamformer,
};
use mic_output::{PipeWireLoopbackConfig, StdoutPcmSink, VirtualMicSink};

const DEFAULT_DECK_MIC: &str = "alsa_input.pci-0000_04_00.5-platform-acp5x_mach.0.HiFi__Mic__source";
const DEFAULT_MIC_SPACING_M: f32 = 0.075;

#[derive(Debug, Parser)]
#[command(name = "deck-mic", about = "Steam Deck dual-mic far-field DSP pipeline CLI")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SampleLabel {
    Wake,
    Neg,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Verify dual-mic capture levels and GCC-PHAT direction-of-arrival
    MicCheck {
        #[arg(long)]
        device: Option<String>,
        #[arg(long, default_value_t = 3)]
        duration_secs: u64,
        #[arg(long, default_value_t = DEFAULT_MIC_SPACING_M)]
        mic_spacing_m: f32,
    },
    /// Record a labeled dual-mic stereo WAV sample for wake-word dataset collection
    RecordSample {
        #[arg(long, value_enum)]
        label: SampleLabel,
        #[arg(long)]
        distance_m: f32,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        device: Option<String>,
        #[arg(long, default_value_t = 3)]
        duration_secs: u64,
    },
    /// Run the far-field beamforming pipeline and emit 16 kHz mono s16le PCM to stdout
    RunPipeline {
        #[arg(long)]
        device: Option<String>,
        #[arg(long, default_value = "deck-farfield-mic")]
        virtual_source_name: String,
        #[arg(long, default_value_t = DEFAULT_MIC_SPACING_M)]
        mic_spacing_m: f32,
        #[arg(long, default_value_t = 5)]
        duration_secs: u64,
        /// Optional stereo WAV input for offline pipeline testing
        #[arg(long)]
        wav_in: Option<PathBuf>,
    },
    /// Print a PipeWire virtual-source configuration snippet for the beamformed mic
    PrintPipewireConf {
        #[arg(long, default_value = "deck-farfield-mic")]
        virtual_source_name: String,
        #[arg(long)]
        capture_device: Option<String>,
    },
}

fn preprocess_stereo_16k(sample_rate: u32, mut raw: Vec<[f32; 2]>) -> Vec<[f32; 2]> {
    let mut dc = DcFilter::default();
    dc.process_slice(&mut raw);
    if sample_rate == 48_000 {
        let mut ds = Downsampler3x::new();
        ds.process(&raw)
    } else {
        raw
    }
}

fn beamform_stereo_to_mono(samples_16k: &[[f32; 2]], mic_spacing_m: f32) -> Vec<f32> {
    let frame_size = 512usize;
    let mut bf = GccPhatBeamformer::new(16_000, mic_spacing_m, frame_size);
    let mut mono = Vec::with_capacity(samples_16k.len());

    for chunk in samples_16k.chunks(frame_size) {
        let left: Vec<f32> = chunk.iter().map(|s| s[0]).collect();
        let right: Vec<f32> = chunk.iter().map(|s| s[1]).collect();
        let est = bf.estimate_tdoa(&left, &right);
        let aligned = bf.beamform_delay_and_sum(&left, &right, est.lag_samples);
        mono.extend_from_slice(&aligned);
    }
    mono
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::MicCheck {
            device,
            duration_secs,
            mic_spacing_m,
        } => {
            let dev = device.as_deref().unwrap_or(DEFAULT_DECK_MIC);
            let duration = Duration::from_secs(duration_secs.max(1));
            match record_stereo_samples(Some(dev), duration) {
                Ok((sr, raw)) => {
                    let samples_16k = preprocess_stereo_16k(sr, raw);
                    let stats = CaptureStats::from_samples(16_000, &samples_16k);
                    let left: Vec<f32> = samples_16k.iter().map(|s| s[0]).collect();
                    let right: Vec<f32> = samples_16k.iter().map(|s| s[1]).collect();
                    let mut bf = GccPhatBeamformer::new(16_000, mic_spacing_m, 512);
                    let est = bf.estimate_tdoa(&left, &right);
                    println!(
                        "Captured {} frames @ 16 kHz | L: {:.1} dBFS | R: {:.1} dBFS | Azimuth: {:.1} deg (lag {:.2} samples)",
                        stats.frames_captured,
                        stats.rms_left_db,
                        stats.rms_right_db,
                        est.azimuth_deg,
                        est.lag_samples
                    );
                }
                Err(err) => {
                    println!("Live mic capture unavailable: {err}");
                    println!("Hint: rebuild on target hardware with `--features mic-cli/live-audio`.");
                }
            }
        }
        Commands::RecordSample {
            label,
            distance_m,
            out,
            device,
            duration_secs,
        } => {
            let dev = device.as_deref().unwrap_or(DEFAULT_DECK_MIC);
            let duration = Duration::from_secs(duration_secs.max(1));
            let (sr, raw) = record_stereo_samples(Some(dev), duration)
                .context("cannot record sample without live-audio capture")?;
            let samples_16k = preprocess_stereo_16k(sr, raw);
            write_stereo_wav(&out, 16_000, &samples_16k)?;

            let meta_path = out.with_extension("json");
            let meta = serde_json::json!({
                "label": format!("{label:?}").to_lowercase(),
                "distance_m": distance_m,
                "sample_rate": 16_000,
                "channels": 2,
                "frames": samples_16k.len(),
                "device": dev,
            });
            std::fs::write(&meta_path, serde_json::to_string_pretty(&meta)?)?;
            println!(
                "Saved {} ({} frames) and metadata {}",
                out.display(),
                samples_16k.len(),
                meta_path.display()
            );
        }
        Commands::RunPipeline {
            device,
            virtual_source_name,
            mic_spacing_m,
            duration_secs,
            wav_in,
        } => {
            let (sr, raw) = match wav_in {
                Some(path) => read_stereo_wav(&path)
                    .with_context(|| format!("failed to read WAV {}", path.display()))?,
                None => {
                    let dev = device.as_deref().unwrap_or(DEFAULT_DECK_MIC);
                    let duration = Duration::from_secs(duration_secs.max(1));
                    record_stereo_samples(Some(dev), duration).with_context(|| {
                        format!(
                            "live capture failed (target virtual source `{virtual_source_name}`); rebuild with `--features mic-cli/live-audio` or pass `--wav-in`"
                        )
                    })?
                }
            };
            let samples_16k = preprocess_stereo_16k(sr, raw);
            let mono = beamform_stereo_to_mono(&samples_16k, mic_spacing_m);
            let mut sink = StdoutPcmSink::stdout();
            sink.write_mono_f32(&mono)?;
            sink.flush()?;
            eprintln!(
                "Streamed {} mono 16 kHz s16le samples for virtual source `{virtual_source_name}`",
                mono.len()
            );
        }
        Commands::PrintPipewireConf {
            virtual_source_name,
            capture_device,
        } => {
            let cfg = PipeWireLoopbackConfig {
                source_name: virtual_source_name,
                capture_device,
                ..Default::default()
            };
            print!("{}", cfg.render_spa_conf());
            eprintln!("# Pipe command: {}", cfg.pw_cat_playback_cmd());
            eprintln!("# ALSA snd-aloop: {}", cfg.alsa_loopback_hint());
        }
    }

    Ok(())
}
