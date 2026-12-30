mod collector;

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use mic_dsp::{
    read_stereo_wav, write_stereo_wav, CaptureBackend, CaptureStats, DcFilter, Downsampler3x,
    GccPhatBeamformer, SubprocessStereoCapture,
};
use mic_output::{
    PipeWireLoopbackConfig, PipeWirePlaybackSink, PipeWireVirtualMic, PlaybackBackend,
    StdoutPcmSink, VirtualMicSink, DEFAULT_VIRTUAL_SINK, DEFAULT_VIRTUAL_SOURCE,
};

const DEFAULT_DECK_MIC: &str =
    "alsa_input.pci-0000_04_00.5-platform-acp5x_mach.0.HiFi__Mic__source";
const DEFAULT_MIC_SPACING_M: f32 = 0.075;
const CAPTURE_SAMPLE_RATE: u32 = 48_000;
const OUTPUT_SAMPLE_RATE: u32 = 16_000;
const BEAMFORM_FRAME_SIZE: usize = 512;

#[derive(Debug, Parser)]
#[command(name = "deck-mic", about = "Steam Deck dual-mic far-field DSP pipeline CLI")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
enum SampleLabel {
    Wake,
    Neg,
}

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
enum CliBackend {
    Pipewire,
    Alsa,
}

impl From<CliBackend> for CaptureBackend {
    fn from(b: CliBackend) -> Self {
        match b {
            CliBackend::Pipewire => CaptureBackend::PipeWire,
            CliBackend::Alsa => CaptureBackend::Alsa,
        }
    }
}

impl From<CliBackend> for PlaybackBackend {
    fn from(b: CliBackend) -> Self {
        match b {
            CliBackend::Pipewire => PlaybackBackend::PipeWire,
            CliBackend::Alsa => PlaybackBackend::Alsa,
        }
    }
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Idempotently create the PipeWire virtual microphone source
    SetupVirtualMic {
        #[arg(long, default_value = DEFAULT_VIRTUAL_SOURCE)]
        name: String,
    },
    /// Verify dual-mic capture levels, DC offset, and GCC-PHAT direction-of-arrival
    MicCheck {
        #[arg(long, default_value = DEFAULT_DECK_MIC)]
        device: String,
        #[arg(long, default_value_t = 3.0)]
        duration_secs: f32,
        #[arg(long, default_value_t = DEFAULT_MIC_SPACING_M)]
        mic_spacing_m: f32,
        #[arg(long, value_enum, default_value_t = CliBackend::Pipewire)]
        backend: CliBackend,
        #[arg(long)]
        json: bool,
    },
    /// Record a labeled 48 kHz dual-mic stereo WAV sample with JSON metadata
    RecordSample {
        #[arg(long, value_enum)]
        label: SampleLabel,
        #[arg(long)]
        distance_m: f32,
        #[arg(long)]
        duration_secs: f32,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = DEFAULT_DECK_MIC)]
        device: String,
        #[arg(long, value_enum, default_value_t = CliBackend::Pipewire)]
        backend: CliBackend,
    },
    /// Run the real-time stereo -> DC filter -> GCC-PHAT beamformer -> 16 kHz mono pipeline
    RunPipeline {
        #[arg(long, default_value = DEFAULT_DECK_MIC)]
        device: String,
        #[arg(long, default_value = DEFAULT_VIRTUAL_SINK)]
        virtual_sink: String,
        #[arg(long)]
        stdout: bool,
        #[arg(long)]
        wav_in: Option<PathBuf>,
        #[arg(long)]
        max_secs: Option<f32>,
        #[arg(long, default_value_t = DEFAULT_MIC_SPACING_M)]
        mic_spacing_m: f32,
        #[arg(long, value_enum, default_value_t = CliBackend::Pipewire)]
        backend: CliBackend,
    },
    /// Run the always-on VAD-gated stereo utterance collector
    Collect(collector::CollectArgs),
    /// Print a PipeWire virtual-source configuration snippet for the beamformed mic
    PrintPipewireConf {
        #[arg(long, default_value = DEFAULT_VIRTUAL_SOURCE)]
        virtual_source_name: String,
        #[arg(long)]
        capture_device: Option<String>,
    },
}

#[derive(Debug, Clone)]
struct MicCheckReport {
    sample_rate: u32,
    frames_captured: usize,
    rms_left_dbfs: f32,
    rms_right_dbfs: f32,
    dc_offset_left: f32,
    dc_offset_right: f32,
    lag_samples: f32,
    azimuth_deg: f32,
    peak_coherence: f32,
    beamformed_rms_dbfs: f32,
}

fn rms_dbfs(samples: &[f32]) -> f32 {
    let n = samples.len().max(1) as f32;
    let sum_sq: f32 = samples.iter().map(|s| s * s).sum();
    20.0 * (sum_sq / n).sqrt().max(1e-7).log10()
}

fn analyze_mic_check(sample_rate: u32, raw: &[[f32; 2]], mic_spacing_m: f32) -> MicCheckReport {
    let n_raw = raw.len().max(1) as f32;
    let dc_offset_left = raw.iter().map(|s| s[0]).sum::<f32>() / n_raw;
    let dc_offset_right = raw.iter().map(|s| s[1]).sum::<f32>() / n_raw;

    let mut filtered = raw.to_vec();
    let mut dc = DcFilter::default();
    dc.process_slice(&mut filtered);

    let stats = CaptureStats::from_samples(sample_rate, &filtered);

    let samples_16k = if sample_rate == CAPTURE_SAMPLE_RATE {
        let mut ds = Downsampler3x::new();
        ds.process(&filtered)
    } else {
        filtered
    };

    let eff_sr = if sample_rate == CAPTURE_SAMPLE_RATE {
        OUTPUT_SAMPLE_RATE
    } else {
        sample_rate
    };
    let mut bf = GccPhatBeamformer::new(eff_sr, mic_spacing_m, BEAMFORM_FRAME_SIZE);
    let mut beamformed = Vec::with_capacity(samples_16k.len());

    let mut best_energy = -1.0f32;
    let mut best_tdoa = bf.estimate_tdoa(&[], &[]);

    for chunk in samples_16k.chunks(BEAMFORM_FRAME_SIZE) {
        let left: Vec<f32> = chunk.iter().map(|s| s[0]).collect();
        let right: Vec<f32> = chunk.iter().map(|s| s[1]).collect();
        let est = bf.estimate_tdoa(&left, &right);
        let energy: f32 = chunk.iter().map(|s| s[0] * s[0] + s[1] * s[1]).sum();
        if energy > best_energy {
            best_energy = energy;
            best_tdoa = est;
        }
        let aligned = bf.beamform_delay_and_sum(&left, &right, est.lag_samples);
        beamformed.extend_from_slice(&aligned);
    }

    MicCheckReport {
        sample_rate,
        frames_captured: raw.len(),
        rms_left_dbfs: stats.rms_left_db,
        rms_right_dbfs: stats.rms_right_db,
        dc_offset_left,
        dc_offset_right,
        lag_samples: best_tdoa.lag_samples,
        azimuth_deg: best_tdoa.azimuth_deg,
        peak_coherence: best_tdoa.peak_coherence,
        beamformed_rms_dbfs: rms_dbfs(&beamformed),
    }
}

#[derive(Debug, Clone, Copy)]
struct PipelineHealth {
    frames_in: usize,
    frames_out: usize,
    rms_dbfs: f32,
    doa_deg: f32,
    lag_samples: f32,
}

struct PipelineProcessor {
    input_sample_rate: u32,
    dc: DcFilter,
    downsampler: Downsampler3x,
    beamformer: GccPhatBeamformer,
    pending_16k: Vec<[f32; 2]>,
    frames_in: usize,
    frames_out: usize,
    last_doa_deg: f32,
    last_lag_samples: f32,
    last_rms_dbfs: f32,
}

impl PipelineProcessor {
    fn new(input_sample_rate: u32, mic_spacing_m: f32) -> Self {
        let eff_sr = if input_sample_rate == CAPTURE_SAMPLE_RATE {
            OUTPUT_SAMPLE_RATE
        } else {
            input_sample_rate
        };
        Self {
            input_sample_rate,
            dc: DcFilter::default(),
            downsampler: Downsampler3x::new(),
            beamformer: GccPhatBeamformer::new(eff_sr, mic_spacing_m, BEAMFORM_FRAME_SIZE),
            pending_16k: Vec::with_capacity(BEAMFORM_FRAME_SIZE * 2),
            frames_in: 0,
            frames_out: 0,
            last_doa_deg: 0.0,
            last_lag_samples: 0.0,
            last_rms_dbfs: -140.0,
        }
    }

    fn process_chunk(&mut self, chunk: &mut [[f32; 2]]) -> Vec<f32> {
        self.frames_in += chunk.len();
        self.dc.process_slice(chunk);

        if self.input_sample_rate == CAPTURE_SAMPLE_RATE {
            let ds = self.downsampler.process(chunk);
            self.pending_16k.extend_from_slice(&ds);
        } else {
            self.pending_16k.extend_from_slice(chunk);
        }

        let mut mono = Vec::new();
        while self.pending_16k.len() >= BEAMFORM_FRAME_SIZE {
            let block: Vec<[f32; 2]> = self.pending_16k.drain(..BEAMFORM_FRAME_SIZE).collect();
            self.beamform_block(&block, &mut mono);
        }
        mono
    }

    fn flush_remaining(&mut self) -> Vec<f32> {
        if self.pending_16k.is_empty() {
            return Vec::new();
        }
        let block = std::mem::take(&mut self.pending_16k);
        let mut mono = Vec::new();
        self.beamform_block(&block, &mut mono);
        mono
    }

    fn beamform_block(&mut self, block: &[[f32; 2]], mono_out: &mut Vec<f32>) {
        let left: Vec<f32> = block.iter().map(|s| s[0]).collect();
        let right: Vec<f32> = block.iter().map(|s| s[1]).collect();
        let est = self.beamformer.estimate_tdoa(&left, &right);
        let aligned = self
            .beamformer
            .beamform_delay_and_sum(&left, &right, est.lag_samples);
        self.last_doa_deg = est.azimuth_deg;
        self.last_lag_samples = est.lag_samples;
        self.last_rms_dbfs = rms_dbfs(&aligned);
        self.frames_out += aligned.len();
        mono_out.extend_from_slice(&aligned);
    }

    fn health(&self) -> PipelineHealth {
        PipelineHealth {
            frames_in: self.frames_in,
            frames_out: self.frames_out,
            rms_dbfs: self.last_rms_dbfs,
            doa_deg: self.last_doa_deg,
            lag_samples: self.last_lag_samples,
        }
    }
}

fn emit_health_stderr(h: PipelineHealth) {
    let line = serde_json::json!({
        "frames_in": h.frames_in,
        "frames_out": h.frames_out,
        "rms_dbfs": (h.rms_dbfs * 10.0).round() / 10.0,
        "doa_deg": (h.doa_deg * 10.0).round() / 10.0,
        "lag_samples": (h.lag_samples * 100.0).round() / 100.0,
    });
    eprintln!("{line}");
}

fn run_pipeline_over_wav<S: VirtualMicSink + ?Sized>(
    wav_path: &Path,
    mic_spacing_m: f32,
    max_secs: Option<f32>,
    sink: &mut S,
) -> Result<PipelineHealth> {
    let (sr, mut samples) = read_stereo_wav(wav_path)
        .with_context(|| format!("failed to read WAV {}", wav_path.display()))?;
    if let Some(secs) = max_secs {
        let max_frames = ((secs.max(0.0)) * sr as f32).round() as usize;
        samples.truncate(max_frames);
    }

    let chunk_size = if sr == CAPTURE_SAMPLE_RATE {
        BEAMFORM_FRAME_SIZE * 3
    } else {
        BEAMFORM_FRAME_SIZE
    };

    let mut proc = PipelineProcessor::new(sr, mic_spacing_m);
    let mut next_report_at = OUTPUT_SAMPLE_RATE as usize;

    for chunk in samples.chunks_mut(chunk_size) {
        let mono = proc.process_chunk(chunk);
        if !mono.is_empty() {
            sink.write_mono_f32(&mono)?;
        }
        if proc.frames_out >= next_report_at {
            emit_health_stderr(proc.health());
            next_report_at += OUTPUT_SAMPLE_RATE as usize;
        }
    }

    let tail = proc.flush_remaining();
    if !tail.is_empty() {
        sink.write_mono_f32(&tail)?;
    }
    sink.flush()?;

    let final_health = proc.health();
    emit_health_stderr(final_health);
    Ok(final_health)
}

fn run_pipeline_live<S: VirtualMicSink + ?Sized>(
    backend: CaptureBackend,
    device: &str,
    mic_spacing_m: f32,
    max_secs: Option<f32>,
    sink: &mut S,
) -> Result<PipelineHealth> {
    let mut capture = SubprocessStereoCapture::spawn(backend, Some(device), CAPTURE_SAMPLE_RATE)
        .with_context(|| format!("failed to start live capture on `{device}`"))?;
    let max_frames = max_secs.map(|s| (s.max(0.0) * CAPTURE_SAMPLE_RATE as f32).round() as usize);

    let mut proc = PipelineProcessor::new(CAPTURE_SAMPLE_RATE, mic_spacing_m);
    let mut buf = vec![[0.0f32; 2]; BEAMFORM_FRAME_SIZE * 3];
    let mut next_report_at = OUTPUT_SAMPLE_RATE as usize;

    loop {
        let limit = match max_frames {
            Some(max_f) => {
                if proc.frames_in >= max_f {
                    break;
                }
                (max_f - proc.frames_in).min(buf.len())
            }
            None => buf.len(),
        };

        let n = capture.read_frames(&mut buf[..limit])?;
        if n == 0 {
            break;
        }

        let mono = proc.process_chunk(&mut buf[..n]);
        if !mono.is_empty() {
            sink.write_mono_f32(&mono)?;
        }
        if proc.frames_out >= next_report_at {
            emit_health_stderr(proc.health());
            next_report_at += OUTPUT_SAMPLE_RATE as usize;
        }
    }

    let tail = proc.flush_remaining();
    if !tail.is_empty() {
        sink.write_mono_f32(&tail)?;
    }
    sink.flush()?;

    let final_health = proc.health();
    emit_health_stderr(final_health);
    Ok(final_health)
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::SetupVirtualMic { name } => {
            let vm = PipeWireVirtualMic::new(name);
            let res = vm.ensure_created()?;
            println!("{}", res.source_name);
            if res.created_sink || res.created_source {
                eprintln!(
                    "Created PipeWire virtual mic `{}` backed by sink `{}`",
                    res.source_name, res.sink_name
                );
            } else {
                eprintln!("PipeWire virtual mic `{}` already exists", res.source_name);
            }
        }
        Commands::MicCheck {
            device,
            duration_secs,
            mic_spacing_m,
            backend,
            json,
        } => {
            let frame_count = (duration_secs.max(0.1) * CAPTURE_SAMPLE_RATE as f32).round() as usize;
            let mut capture =
                SubprocessStereoCapture::spawn(backend.into(), Some(&device), CAPTURE_SAMPLE_RATE)
                    .with_context(|| format!("failed to capture from `{device}`"))?;
            let raw = capture.read_exact_frames(frame_count)?;
            let report = analyze_mic_check(CAPTURE_SAMPLE_RATE, &raw, mic_spacing_m);

            if json {
                let obj = serde_json::json!({
                    "device": device,
                    "sample_rate": report.sample_rate,
                    "frames_captured": report.frames_captured,
                    "rms_left_dbfs": report.rms_left_dbfs,
                    "rms_right_dbfs": report.rms_right_dbfs,
                    "dc_offset_left": report.dc_offset_left,
                    "dc_offset_right": report.dc_offset_right,
                    "lag_samples": report.lag_samples,
                    "azimuth_deg": report.azimuth_deg,
                    "peak_coherence": report.peak_coherence,
                    "beamformed_rms_dbfs": report.beamformed_rms_dbfs,
                });
                println!("{}", serde_json::to_string_pretty(&obj)?);
            } else {
                println!(
                    "Device: {device} | {} frames @ {} Hz",
                    report.frames_captured, report.sample_rate
                );
                println!(
                    "RMS: L {:.1} dBFS | R {:.1} dBFS | Beamformed {:.1} dBFS",
                    report.rms_left_dbfs, report.rms_right_dbfs, report.beamformed_rms_dbfs
                );
                println!(
                    "DC offset: L {:+.5} | R {:+.5}",
                    report.dc_offset_left, report.dc_offset_right
                );
                println!(
                    "GCC-PHAT: lag {:.2} samples | azimuth {:.1} deg | coherence {:.3}",
                    report.lag_samples, report.azimuth_deg, report.peak_coherence
                );
            }
        }
        Commands::RecordSample {
            label,
            distance_m,
            duration_secs,
            out,
            device,
            backend,
        } => {
            if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            let frame_count = (duration_secs.max(0.1) * CAPTURE_SAMPLE_RATE as f32).round() as usize;
            let mut capture =
                SubprocessStereoCapture::spawn(backend.into(), Some(&device), CAPTURE_SAMPLE_RATE)
                    .with_context(|| format!("failed to capture from `{device}`"))?;
            let raw = capture.read_exact_frames(frame_count)?;
            let stats = CaptureStats::from_samples(CAPTURE_SAMPLE_RATE, &raw);

            write_stereo_wav(&out, CAPTURE_SAMPLE_RATE, &raw)?;

            let meta_path = out.with_extension("json");
            let meta = serde_json::json!({
                "label": format!("{label:?}").to_lowercase(),
                "distance_m": distance_m,
                "duration_secs": raw.len() as f32 / CAPTURE_SAMPLE_RATE as f32,
                "sample_rate": CAPTURE_SAMPLE_RATE,
                "channels": 2,
                "frames": raw.len(),
                "device": device,
                "backend": format!("{backend:?}").to_lowercase(),
                "rms_left_dbfs": stats.rms_left_db,
                "rms_right_dbfs": stats.rms_right_db,
            });
            std::fs::write(&meta_path, serde_json::to_string_pretty(&meta)?)?;
            println!(
                "Saved {} ({} frames @ {} Hz) and metadata {}",
                out.display(),
                raw.len(),
                CAPTURE_SAMPLE_RATE,
                meta_path.display()
            );
        }
        Commands::RunPipeline {
            device,
            virtual_sink,
            stdout,
            wav_in,
            max_secs,
            mic_spacing_m,
            backend,
        } => {
            let mut sink: Box<dyn VirtualMicSink> = if stdout {
                Box::new(StdoutPcmSink::stdout())
            } else {
                Box::new(
                    PipeWirePlaybackSink::spawn_with_backend(
                        backend.into(),
                        Some(&virtual_sink),
                        OUTPUT_SAMPLE_RATE,
                        1,
                    )
                    .with_context(|| format!("failed to open playback sink `{virtual_sink}`"))?,
                )
            };

            match wav_in {
                Some(path) => {
                    run_pipeline_over_wav(&path, mic_spacing_m, max_secs, sink.as_mut())?;
                }
                None => {
                    run_pipeline_live(
                        backend.into(),
                        &device,
                        mic_spacing_m,
                        max_secs,
                        sink.as_mut(),
                    )?;
                }
            }
        }
        Commands::Collect(args) => {
            collector::run_collect(&args)?;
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

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use super::*;

    #[test]
    fn cli_parses_all_subcommands() {
        let cli = Cli::parse_from(["deck-mic", "setup-virtual-mic"]);
        match cli.command {
            Commands::SetupVirtualMic { name } => assert_eq!(name, "deck-farfield-mic"),
            other => panic!("unexpected command: {other:?}"),
        }

        let cli = Cli::parse_from(["deck-mic", "mic-check", "--duration-secs", "2.5", "--json"]);
        match cli.command {
            Commands::MicCheck {
                device,
                duration_secs,
                json,
                ..
            } => {
                assert_eq!(device, DEFAULT_DECK_MIC);
                assert!((duration_secs - 2.5).abs() < 1e-6);
                assert!(json);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli = Cli::parse_from([
            "deck-mic",
            "record-sample",
            "--label",
            "wake",
            "--distance-m",
            "2.0",
            "--duration-secs",
            "3.5",
            "--out",
            "/tmp/sample.wav",
        ]);
        match cli.command {
            Commands::RecordSample {
                label,
                distance_m,
                duration_secs,
                out,
                ..
            } => {
                assert_eq!(label, SampleLabel::Wake);
                assert!((distance_m - 2.0).abs() < 1e-6);
                assert!((duration_secs - 3.5).abs() < 1e-6);
                assert_eq!(out, PathBuf::from("/tmp/sample.wav"));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli = Cli::parse_from([
            "deck-mic",
            "run-pipeline",
            "--virtual-sink",
            "deck_farfield_sink",
            "--stdout",
            "--max-secs",
            "1.5",
        ]);
        match cli.command {
            Commands::RunPipeline {
                virtual_sink,
                stdout,
                max_secs,
                ..
            } => {
                assert_eq!(virtual_sink, "deck_farfield_sink");
                assert!(stdout);
                assert_eq!(max_secs, Some(1.5));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli = Cli::parse_from([
            "deck-mic",
            "collect",
            "--out",
            "/tmp/inbox",
            "--threshold-db",
            "-35.5",
            "--pre-roll-ms",
            "300",
            "--post-roll-ms",
            "500",
            "--min-clip-ms",
            "250",
            "--max-clip-ms",
            "4000",
            "--max-disk-mb",
            "256",
            "--max-secs",
            "10.0",
            "--wav-in",
            "/tmp/in.wav",
        ]);
        match cli.command {
            Commands::Collect(args) => {
                assert_eq!(args.out, PathBuf::from("/tmp/inbox"));
                assert_eq!(args.device, DEFAULT_DECK_MIC);
                assert_eq!(args.backend, CliBackend::Pipewire);
                assert!((args.threshold_db - (-35.5)).abs() < 1e-6);
                assert_eq!(args.pre_roll_ms, 300);
                assert_eq!(args.post_roll_ms, 500);
                assert_eq!(args.min_clip_ms, 250);
                assert_eq!(args.max_clip_ms, 4000);
                assert_eq!(args.max_disk_mb, 256);
                assert_eq!(args.max_secs, Some(10.0));
                assert_eq!(args.wav_in, Some(PathBuf::from("/tmp/in.wav")));
                assert!(args.pause_on_playback);
                assert_eq!(args.playback_hangover_ms, 1500);
                assert_eq!(args.ignore_sink, vec!["deck_farfield_sink"]);
                assert_eq!(args.playback_poll_ms, 150);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli = Cli::parse_from([
            "deck-mic",
            "collect",
            "--pause-on-playback=false",
            "--playback-hangover-ms",
            "2000",
            "--ignore-sink",
            "sink_a",
            "--ignore-sink",
            "sink_b",
            "--playback-poll-ms",
            "250",
        ]);
        match cli.command {
            Commands::Collect(args) => {
                assert!(!args.pause_on_playback);
                assert_eq!(args.playback_hangover_ms, 2000);
                assert_eq!(args.ignore_sink, vec!["sink_a", "sink_b"]);
                assert_eq!(args.playback_poll_ms, 250);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn wav_in_pipeline_end_to_end_downsamples_and_beamforms() {
        let dir = std::env::temp_dir();
        let path = dir.join("deck_mic_cli_e2e_test.wav");

        let sr = CAPTURE_SAMPLE_RATE;
        let total_frames = sr as usize; // 1.0 s @ 48 kHz
        let delay_48k = 6usize; // 2 samples @ 16 kHz
        let mut base = vec![0.0f32; total_frames + delay_48k];
        for (i, sample) in base.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            *sample = 0.35 * (2.0 * PI * 700.0 * t).sin()
                + 0.25 * (2.0 * PI * 1800.0 * t).sin()
                + 0.15 * (2.0 * PI * 3100.0 * t).sin();
        }
        let stereo: Vec<[f32; 2]> = (0..total_frames)
            .map(|i| [base[i] + 0.08, base[i + delay_48k] - 0.05])
            .collect();

        write_stereo_wav(&path, sr, &stereo).unwrap();

        let mut sink = StdoutPcmSink::new(Vec::new());
        let health = run_pipeline_over_wav(&path, DEFAULT_MIC_SPACING_M, None, &mut sink).unwrap();
        let _ = std::fs::remove_file(&path);

        let bytes = sink.into_inner();
        assert_eq!(health.frames_in, total_frames);
        assert_eq!(health.frames_out, OUTPUT_SAMPLE_RATE as usize);
        assert_eq!(bytes.len(), OUTPUT_SAMPLE_RATE as usize * 2);
        assert!(health.rms_dbfs > -30.0, "expected audible output, got {} dBFS", health.rms_dbfs);
        assert!(health.doa_deg > 10.0, "expected positive DoA, got {} deg", health.doa_deg);
    }

    #[test]
    fn analyze_mic_check_reports_dc_offset_and_tdoa() {
        let sr = CAPTURE_SAMPLE_RATE;
        let n = 4800usize;
        let delay_48k = 6usize;
        let mut base = vec![0.0f32; n + delay_48k];
        for (i, sample) in base.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            *sample = 0.3 * (2.0 * PI * 900.0 * t).sin() + 0.2 * (2.0 * PI * 2200.0 * t).sin();
        }
        let stereo: Vec<[f32; 2]> = (0..n)
            .map(|i| [base[i] + 0.12, base[i + delay_48k] - 0.07])
            .collect();

        let report = analyze_mic_check(sr, &stereo, DEFAULT_MIC_SPACING_M);
        assert_eq!(report.frames_captured, n);
        assert!((report.dc_offset_left - 0.12).abs() < 0.02);
        assert!((report.dc_offset_right + 0.07).abs() < 0.02);
        assert!(report.rms_left_dbfs > -25.0);
        assert!(report.beamformed_rms_dbfs > -25.0);
        assert!(report.azimuth_deg > 10.0);
    }
}
