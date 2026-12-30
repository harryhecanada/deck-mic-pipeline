use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use clap::Args;
use mic_dsp::{
    read_stereo_wav, write_stereo_wav, CaptureStats, DcFilter, Downsampler3x, GccPhatBeamformer,
    StereoRingBuffer, SubprocessStereoCapture,
};

use crate::{
    rms_dbfs, CliBackend, BEAMFORM_FRAME_SIZE, CAPTURE_SAMPLE_RATE, DEFAULT_DECK_MIC,
    DEFAULT_MIC_SPACING_M, OUTPUT_SAMPLE_RATE,
};

pub const DEFAULT_COLLECT_OUT: &str = "~/wake-training/inbox";
pub const DEFAULT_THRESHOLD_DB: f32 = -38.0;
pub const DEFAULT_PRE_ROLL_MS: u32 = 400;
pub const DEFAULT_POST_ROLL_MS: u32 = 600;
pub const DEFAULT_MIN_CLIP_MS: u32 = 350;
pub const DEFAULT_MAX_CLIP_MS: u32 = 5000;
pub const DEFAULT_MAX_DISK_MB: u64 = 1024;

#[derive(Debug, Args)]
pub struct CollectArgs {
    /// Output directory for captured utterance WAV/JSON pairs and manifest.jsonl
    #[arg(long, default_value = DEFAULT_COLLECT_OUT)]
    pub out: PathBuf,
    /// Capture device name
    #[arg(long, default_value = DEFAULT_DECK_MIC)]
    pub device: String,
    /// Audio capture backend
    #[arg(long, value_enum, default_value_t = CliBackend::Pipewire)]
    pub backend: CliBackend,
    /// Distance between left and right microphones in meters
    #[arg(long, default_value_t = DEFAULT_MIC_SPACING_M)]
    pub mic_spacing_m: f32,
    /// Energy VAD threshold in dBFS on mono mix (L+R)*0.5
    #[arg(long, default_value_t = DEFAULT_THRESHOLD_DB, allow_hyphen_values = true)]
    pub threshold_db: f32,
    /// Pre-roll audio retained before VAD trigger (ms)
    #[arg(long, default_value_t = DEFAULT_PRE_ROLL_MS)]
    pub pre_roll_ms: u32,
    /// Hangover silence before closing an utterance (ms)
    #[arg(long, default_value_t = DEFAULT_POST_ROLL_MS)]
    pub post_roll_ms: u32,
    /// Minimum utterance duration to keep (ms)
    #[arg(long, default_value_t = DEFAULT_MIN_CLIP_MS)]
    pub min_clip_ms: u32,
    /// Maximum utterance duration before forced flush/reset (ms)
    #[arg(long, default_value_t = DEFAULT_MAX_CLIP_MS)]
    pub max_clip_ms: u32,
    /// Maximum disk usage for utt_*.wav + utt_*.json in MB (oldest evicted FIFO)
    #[arg(long, default_value_t = DEFAULT_MAX_DISK_MB)]
    pub max_disk_mb: u64,
    /// Optional bounded run duration in seconds
    #[arg(long)]
    pub max_secs: Option<f32>,
    /// Optional offline stereo WAV input for deterministic testing
    #[arg(long)]
    pub wav_in: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct CollectorConfig {
    pub out_dir: PathBuf,
    pub mic_spacing_m: f32,
    pub threshold_db: f32,
    pub pre_roll_ms: u32,
    pub post_roll_ms: u32,
    pub min_clip_ms: u32,
    pub max_clip_ms: u32,
    pub max_disk_bytes: u64,
}

impl From<&CollectArgs> for CollectorConfig {
    fn from(args: &CollectArgs) -> Self {
        Self {
            out_dir: expand_tilde(&args.out),
            mic_spacing_m: args.mic_spacing_m,
            threshold_db: args.threshold_db,
            pre_roll_ms: args.pre_roll_ms,
            post_roll_ms: args.post_roll_ms,
            min_clip_ms: args.min_clip_ms,
            max_clip_ms: args.max_clip_ms.max(args.min_clip_ms.max(1)),
            max_disk_bytes: args.max_disk_mb.saturating_mul(1024 * 1024),
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct SavedClip {
    pub wav_path: PathBuf,
    pub json_path: PathBuf,
    pub timestamp_ms: u64,
    pub duration_secs: f32,
    pub frames: usize,
    pub rms_left_dbfs: f32,
    pub rms_right_dbfs: f32,
    pub lag_samples: f32,
    pub azimuth_deg: f32,
    pub peak_coherence: f32,
}

pub fn expand_tilde(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    if s == "~" {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home);
        }
    } else if let Some(rest) = s.strip_prefix("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    path.to_path_buf()
}

fn ms_to_frames_16k(ms: u32) -> usize {
    ((ms as u64 * OUTPUT_SAMPLE_RATE as u64) / 1000) as usize
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn mono_rms_dbfs(block: &[[f32; 2]]) -> f32 {
    if block.is_empty() {
        return -140.0;
    }
    let mono: Vec<f32> = block.iter().map(|s| 0.5 * (s[0] + s[1])).collect();
    rms_dbfs(&mono)
}

pub struct VadSegmenter {
    pre_roll: Option<StereoRingBuffer>,
    post_roll_frames: usize,
    min_clip_frames: usize,
    max_clip_frames: usize,
    threshold_db: f32,
    recording: bool,
    current_clip: Vec<[f32; 2]>,
    silence_frames: usize,
}

impl VadSegmenter {
    pub fn new(
        threshold_db: f32,
        pre_roll_ms: u32,
        post_roll_ms: u32,
        min_clip_ms: u32,
        max_clip_ms: u32,
    ) -> Self {
        let pre_roll_frames = ms_to_frames_16k(pre_roll_ms);
        let pre_roll = (pre_roll_frames > 0).then(|| StereoRingBuffer::new(pre_roll_frames));
        let min_clip_frames = ms_to_frames_16k(min_clip_ms);
        let max_clip_frames = ms_to_frames_16k(max_clip_ms).max(min_clip_frames.max(1));
        Self {
            pre_roll,
            post_roll_frames: ms_to_frames_16k(post_roll_ms),
            min_clip_frames,
            max_clip_frames,
            threshold_db,
            recording: false,
            current_clip: Vec::new(),
            silence_frames: 0,
        }
    }

    pub fn push_block(&mut self, block: &[[f32; 2]]) -> Vec<Vec<[f32; 2]>> {
        if block.is_empty() {
            return Vec::new();
        }
        let is_active = mono_rms_dbfs(block) >= self.threshold_db;
        let mut flushed = Vec::new();
        let mut offset = 0usize;

        while offset < block.len() {
            let slice = &block[offset..];

            if !self.recording {
                if is_active {
                    self.recording = true;
                    self.silence_frames = 0;
                    if let Some(rb) = &self.pre_roll {
                        let pre = rb.read_chronological();
                        let max_pre = pre.len().min(self.max_clip_frames);
                        let start = pre.len() - max_pre;
                        self.current_clip.extend_from_slice(&pre[start..]);
                    }
                    if self.current_clip.len() >= self.max_clip_frames {
                        self.current_clip.truncate(self.max_clip_frames);
                        flushed.push(self.reset_and_take_clip());
                        continue;
                    }
                } else {
                    if let Some(rb) = &mut self.pre_roll {
                        rb.push_slice(slice);
                    }
                    break;
                }
            }

            let remaining = self.max_clip_frames.saturating_sub(self.current_clip.len());
            let take = slice.len().min(remaining);
            self.current_clip.extend_from_slice(&slice[..take]);
            offset += take;

            if self.current_clip.len() >= self.max_clip_frames {
                let clip = self.reset_and_take_clip();
                if clip.len() >= self.min_clip_frames {
                    flushed.push(clip);
                }
                continue;
            }

            if is_active {
                self.silence_frames = 0;
            } else {
                self.silence_frames += take;
                if self.silence_frames >= self.post_roll_frames {
                    let clip = self.reset_and_take_clip();
                    if clip.len() >= self.min_clip_frames {
                        flushed.push(clip);
                    }
                    if offset < block.len() {
                        if let Some(rb) = &mut self.pre_roll {
                            rb.push_slice(&block[offset..]);
                        }
                    }
                    break;
                }
            }
        }

        flushed
    }

    pub fn flush(&mut self) -> Option<Vec<[f32; 2]>> {
        if !self.recording {
            return None;
        }
        let clip = self.reset_and_take_clip();
        (clip.len() >= self.min_clip_frames).then_some(clip)
    }

    fn reset_and_take_clip(&mut self) -> Vec<[f32; 2]> {
        self.recording = false;
        self.silence_frames = 0;
        if let Some(rb) = &mut self.pre_roll {
            *rb = StereoRingBuffer::new(rb.capacity());
        }
        std::mem::take(&mut self.current_clip)
    }
}

pub fn enforce_disk_cap(out_dir: &Path, max_disk_bytes: u64) -> Result<usize> {
    if !out_dir.exists() {
        return Ok(0);
    }

    let mut pairs: BTreeMap<String, (Option<(PathBuf, u64)>, Option<(PathBuf, u64)>)> =
        BTreeMap::new();
    let mut total_bytes = 0u64;

    for entry in fs::read_dir(out_dir)
        .with_context(|| format!("failed to read directory {}", out_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.starts_with("utt_") {
            continue;
        }
        let len = entry.metadata()?.len();
        if let Some(stem) = name.strip_suffix(".wav") {
            let stem = stem.to_string();
            pairs.entry(stem).or_default().0 = Some((path, len));
            total_bytes = total_bytes.saturating_add(len);
        } else if let Some(stem) = name.strip_suffix(".json") {
            let stem = stem.to_string();
            pairs.entry(stem).or_default().1 = Some((path, len));
            total_bytes = total_bytes.saturating_add(len);
        }
    }

    let mut evicted = 0usize;
    for (_stem, (wav, json)) in pairs {
        if total_bytes <= max_disk_bytes {
            break;
        }
        if let Some((path, len)) = wav {
            if fs::remove_file(&path).is_ok() {
                total_bytes = total_bytes.saturating_sub(len);
            }
        }
        if let Some((path, len)) = json {
            if fs::remove_file(&path).is_ok() {
                total_bytes = total_bytes.saturating_sub(len);
            }
        }
        evicted += 1;
    }

    Ok(evicted)
}

pub struct UtteranceCollector {
    config: CollectorConfig,
    input_sample_rate: u32,
    dc: DcFilter,
    downsampler: Downsampler3x,
    beamformer: GccPhatBeamformer,
    segmenter: VadSegmenter,
    pending_16k: Vec<[f32; 2]>,
    frames_in: usize,
    seq: u64,
    saved: Vec<SavedClip>,
}

impl UtteranceCollector {
    pub fn new(input_sample_rate: u32, config: CollectorConfig) -> Result<Self> {
        fs::create_dir_all(&config.out_dir)
            .with_context(|| format!("failed to create {}", config.out_dir.display()))?;
        let segmenter = VadSegmenter::new(
            config.threshold_db,
            config.pre_roll_ms,
            config.post_roll_ms,
            config.min_clip_ms,
            config.max_clip_ms,
        );
        Ok(Self {
            beamformer: GccPhatBeamformer::new(
                OUTPUT_SAMPLE_RATE,
                config.mic_spacing_m,
                BEAMFORM_FRAME_SIZE,
            ),
            config,
            input_sample_rate,
            dc: DcFilter::default(),
            downsampler: Downsampler3x::new(),
            segmenter,
            pending_16k: Vec::with_capacity(BEAMFORM_FRAME_SIZE * 2),
            frames_in: 0,
            seq: 0,
            saved: Vec::new(),
        })
    }

    pub fn process_chunk(&mut self, chunk: &mut [[f32; 2]]) -> Result<()> {
        self.frames_in += chunk.len();
        self.dc.process_slice(chunk);

        if self.input_sample_rate == CAPTURE_SAMPLE_RATE {
            let ds = self.downsampler.process(chunk);
            self.pending_16k.extend_from_slice(&ds);
        } else {
            self.pending_16k.extend_from_slice(chunk);
        }

        while self.pending_16k.len() >= BEAMFORM_FRAME_SIZE {
            let block: Vec<[f32; 2]> = self.pending_16k.drain(..BEAMFORM_FRAME_SIZE).collect();
            let clips = self.segmenter.push_block(&block);
            for clip in clips {
                self.save_clip(&clip)?;
            }
        }
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        if !self.pending_16k.is_empty() {
            let block = std::mem::take(&mut self.pending_16k);
            let clips = self.segmenter.push_block(&block);
            for clip in clips {
                self.save_clip(&clip)?;
            }
        }
        if let Some(clip) = self.segmenter.flush() {
            self.save_clip(&clip)?;
        }
        Ok(())
    }

    pub fn frames_in(&self) -> usize {
        self.frames_in
    }

    pub fn saved_clips(&self) -> &[SavedClip] {
        &self.saved
    }

    fn save_clip(&mut self, clip: &[[f32; 2]]) -> Result<()> {
        enforce_disk_cap(&self.config.out_dir, self.config.max_disk_bytes)?;

        let ts_ms = now_unix_ms();
        let seq = self.seq;
        self.seq += 1;
        let stem = format!("utt_{ts_ms}_{seq:04}");
        let wav_path = self.config.out_dir.join(format!("{stem}.wav"));
        let json_path = self.config.out_dir.join(format!("{stem}.json"));
        let manifest_path = self.config.out_dir.join("manifest.jsonl");

        write_stereo_wav(&wav_path, OUTPUT_SAMPLE_RATE, clip)
            .with_context(|| format!("failed to write {}", wav_path.display()))?;

        let stats = CaptureStats::from_samples(OUTPUT_SAMPLE_RATE, clip);
        let mut best_energy = -1.0f32;
        let mut best_tdoa = self.beamformer.estimate_tdoa(&[], &[]);
        for chunk in clip.chunks(BEAMFORM_FRAME_SIZE) {
            let left: Vec<f32> = chunk.iter().map(|s| s[0]).collect();
            let right: Vec<f32> = chunk.iter().map(|s| s[1]).collect();
            let est = self.beamformer.estimate_tdoa(&left, &right);
            let energy: f32 = chunk.iter().map(|s| s[0] * s[0] + s[1] * s[1]).sum();
            if energy > best_energy {
                best_energy = energy;
                best_tdoa = est;
            }
        }

        let duration_secs = clip.len() as f32 / OUTPUT_SAMPLE_RATE as f32;
        let meta = serde_json::json!({
            "timestamp_ms": ts_ms,
            "duration_secs": duration_secs,
            "sample_rate": OUTPUT_SAMPLE_RATE,
            "channels": 2,
            "frames": clip.len(),
            "rms_left_dbfs": stats.rms_left_db,
            "rms_right_dbfs": stats.rms_right_db,
            "lag_samples": best_tdoa.lag_samples,
            "azimuth_deg": best_tdoa.azimuth_deg,
            "peak_coherence": best_tdoa.peak_coherence,
            "status": "unclassified",
        });

        fs::write(&json_path, serde_json::to_string_pretty(&meta)?)
            .with_context(|| format!("failed to write {}", json_path.display()))?;

        let manifest_record = serde_json::json!({
            "wav": format!("{stem}.wav"),
            "json": format!("{stem}.json"),
            "timestamp_ms": ts_ms,
            "duration_secs": duration_secs,
            "sample_rate": OUTPUT_SAMPLE_RATE,
            "channels": 2,
            "frames": clip.len(),
            "rms_left_dbfs": stats.rms_left_db,
            "rms_right_dbfs": stats.rms_right_db,
            "lag_samples": best_tdoa.lag_samples,
            "azimuth_deg": best_tdoa.azimuth_deg,
            "peak_coherence": best_tdoa.peak_coherence,
            "status": "unclassified",
        });
        let mut manifest_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&manifest_path)
            .with_context(|| format!("failed to open {}", manifest_path.display()))?;
        writeln!(manifest_file, "{manifest_record}")?;

        enforce_disk_cap(&self.config.out_dir, self.config.max_disk_bytes)?;

        let progress = serde_json::json!({
            "event": "saved",
            "wav": format!("{stem}.wav"),
            "duration_secs": (duration_secs * 1000.0).round() / 1000.0,
            "frames": clip.len(),
            "rms_left_dbfs": (stats.rms_left_db * 10.0).round() / 10.0,
            "rms_right_dbfs": (stats.rms_right_db * 10.0).round() / 10.0,
            "azimuth_deg": (best_tdoa.azimuth_deg * 10.0).round() / 10.0,
            "peak_coherence": (best_tdoa.peak_coherence * 1000.0).round() / 1000.0,
        });
        eprintln!("{progress}");

        self.saved.push(SavedClip {
            wav_path,
            json_path,
            timestamp_ms: ts_ms,
            duration_secs,
            frames: clip.len(),
            rms_left_dbfs: stats.rms_left_db,
            rms_right_dbfs: stats.rms_right_db,
            lag_samples: best_tdoa.lag_samples,
            azimuth_deg: best_tdoa.azimuth_deg,
            peak_coherence: best_tdoa.peak_coherence,
        });
        Ok(())
    }
}

pub fn run_collect(args: &CollectArgs) -> Result<Vec<SavedClip>> {
    let config = CollectorConfig::from(args);
    match &args.wav_in {
        Some(path) => run_collect_over_wav(path, config, args.max_secs),
        None => run_collect_live(args, config),
    }
}

pub fn run_collect_over_wav(
    wav_path: &Path,
    config: CollectorConfig,
    max_secs: Option<f32>,
) -> Result<Vec<SavedClip>> {
    let (sr, mut samples) = read_stereo_wav(wav_path)
        .with_context(|| format!("failed to read WAV {}", wav_path.display()))?;
    if let Some(secs) = max_secs {
        let max_frames = (secs.max(0.0) * sr as f32).round() as usize;
        samples.truncate(max_frames);
    }

    let chunk_size = if sr == CAPTURE_SAMPLE_RATE {
        BEAMFORM_FRAME_SIZE * 3
    } else {
        BEAMFORM_FRAME_SIZE
    };

    let mut collector = UtteranceCollector::new(sr, config)?;
    for chunk in samples.chunks_mut(chunk_size) {
        collector.process_chunk(chunk)?;
    }
    collector.flush()?;
    Ok(collector.saved_clips().to_vec())
}

fn run_collect_live(args: &CollectArgs, config: CollectorConfig) -> Result<Vec<SavedClip>> {
    let mut capture =
        SubprocessStereoCapture::spawn(args.backend.into(), Some(&args.device), CAPTURE_SAMPLE_RATE)
            .with_context(|| format!("failed to start live capture on `{}`", args.device))?;
    let max_frames = args
        .max_secs
        .map(|s| (s.max(0.0) * CAPTURE_SAMPLE_RATE as f32).round() as usize);

    let mut collector = UtteranceCollector::new(CAPTURE_SAMPLE_RATE, config)?;
    let mut buf = vec![[0.0f32; 2]; BEAMFORM_FRAME_SIZE * 3];

    loop {
        let limit = match max_frames {
            Some(max_f) => {
                if collector.frames_in() >= max_f {
                    break;
                }
                (max_f - collector.frames_in()).min(buf.len())
            }
            None => buf.len(),
        };

        let n = capture.read_frames(&mut buf[..limit])?;
        if n == 0 {
            break;
        }
        collector.process_chunk(&mut buf[..n])?;
    }

    collector.flush()?;
    Ok(collector.saved_clips().to_vec())
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "deck_mic_collector_{label}_{}_{}",
            std::process::id(),
            now_unix_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn tone_frames(sr: u32, frames: usize, amp: f32, delay_frames: usize) -> Vec<[f32; 2]> {
        let mut base = vec![0.0f32; frames + delay_frames];
        for (i, sample) in base.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            *sample = amp * (0.7 * (2.0 * PI * 700.0 * t).sin() + 0.3 * (2.0 * PI * 1900.0 * t).sin());
        }
        (0..frames)
            .map(|i| [base[i], base[i + delay_frames]])
            .collect()
    }

    #[test]
    fn segmenter_applies_preroll_postroll_ignores_short_blip_and_splits_max_clip() {
        // Use 512-sample blocks (~32 ms @ 16 kHz)
        let block_len = BEAMFORM_FRAME_SIZE;
        let silence = vec![[0.0f32; 2]; block_len];
        let loud = vec![[0.4f32, 0.4f32]; block_len];

        let mut seg = VadSegmenter::new(
            -38.0,
            64,  // 1024 frames = 2 blocks pre-roll
            64,  // 1024 frames = 2 blocks post-roll
            256, // 4096 frames = 8 blocks min clip
            320, // 5120 frames = 10 blocks max clip
        );

        // Pre-roll silence
        assert!(seg.push_block(&silence).is_empty());
        assert!(seg.push_block(&silence).is_empty());

        // Short blip: 1 loud block + 2 silence blocks -> total 2 pre + 1 loud + 2 post = 5 blocks < 8 min -> ignored
        assert!(seg.push_block(&loud).is_empty());
        assert!(seg.push_block(&silence).is_empty());
        assert!(seg.push_block(&silence).is_empty());

        // Continuous loud speech exceeding max_clip (10 blocks):
        // 2 blocks silence pre-roll first
        assert!(seg.push_block(&silence).is_empty());
        assert!(seg.push_block(&silence).is_empty());
        let mut emitted = Vec::new();
        for _ in 0..12 {
            emitted.extend(seg.push_block(&loud));
        }
        assert_eq!(emitted.len(), 1, "expected forced split at max_clip_frames");
        assert_eq!(emitted[0].len(), ms_to_frames_16k(320));

        // Tail has 4 loud blocks; add 2 silence blocks -> total 6 < 8 min -> dropped
        assert!(seg.push_block(&silence).is_empty());
        assert!(seg.push_block(&silence).is_empty());

        // Now a valid utterance: 2 blocks pre-roll + 5 loud + 2 post-roll = 9 blocks >= 8 min
        assert!(seg.push_block(&silence).is_empty());
        assert!(seg.push_block(&silence).is_empty());
        for _ in 0..5 {
            assert!(seg.push_block(&loud).is_empty());
        }
        assert!(seg.push_block(&silence).is_empty());
        let done = seg.push_block(&silence);
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].len(), 9 * block_len);
    }

    #[test]
    fn collector_wav_in_writes_stereo_wav_sidecar_and_manifest() {
        let dir = temp_dir("wav_in");
        let in_wav = dir.join("input_48k.wav");
        let out_dir = dir.join("inbox");

        let mut stereo = Vec::new();
        stereo.extend(vec![[0.0f32; 2]; 24_000]); // 0.5 s silence
        stereo.extend(tone_frames(CAPTURE_SAMPLE_RATE, 38_400, 0.35, 6)); // 0.8 s active @ ~positive azimuth
        stereo.extend(vec![[0.0f32; 2]; 48_000]); // 1.0 s silence
        write_stereo_wav(&in_wav, CAPTURE_SAMPLE_RATE, &stereo).unwrap();

        let config = CollectorConfig {
            out_dir: out_dir.clone(),
            mic_spacing_m: DEFAULT_MIC_SPACING_M,
            threshold_db: -38.0,
            pre_roll_ms: 200,
            post_roll_ms: 300,
            min_clip_ms: 350,
            max_clip_ms: 5000,
            max_disk_bytes: 64 * 1024 * 1024,
        };

        let saved = run_collect_over_wav(&in_wav, config, None).unwrap();
        assert_eq!(saved.len(), 1, "expected 1 utterance saved");
        let clip = &saved[0];
        assert!(clip.wav_path.exists());
        assert!(clip.json_path.exists());

        let (sr, frames) = read_stereo_wav(&clip.wav_path).unwrap();
        assert_eq!(sr, OUTPUT_SAMPLE_RATE);
        assert_eq!(frames.len(), clip.frames);
        assert!(clip.duration_secs >= 0.35 && clip.duration_secs <= 5.0);
        assert!(clip.azimuth_deg > 5.0, "expected positive azimuth, got {}", clip.azimuth_deg);

        let sidecar: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&clip.json_path).unwrap()).unwrap();
        assert_eq!(sidecar["sample_rate"], 16000);
        assert_eq!(sidecar["channels"], 2);
        assert_eq!(sidecar["status"], "unclassified");
        assert_eq!(sidecar["frames"], clip.frames);

        let manifest_path = out_dir.join("manifest.jsonl");
        let manifest_lines: Vec<String> = fs::read_to_string(&manifest_path)
            .unwrap()
            .lines()
            .map(ToString::to_string)
            .collect();
        assert_eq!(manifest_lines.len(), 1);
        let entry: serde_json::Value = serde_json::from_str(&manifest_lines[0]).unwrap();
        assert_eq!(entry["status"], "unclassified");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn enforce_disk_cap_evicts_oldest_pairs_fifo() {
        let dir = temp_dir("fifo");
        let names = [
            "utt_1000_0000",
            "utt_1000_0001",
            "utt_1001_0000",
            "utt_1002_0000",
        ];
        for name in names {
            fs::write(dir.join(format!("{name}.wav")), vec![0u8; 100]).unwrap();
            fs::write(dir.join(format!("{name}.json")), vec![b'a'; 50]).unwrap();
        }
        // Unrelated file should never be touched.
        fs::write(dir.join("manifest.jsonl"), vec![b'x'; 20]).unwrap();

        // Each pair is 150 bytes; cap at 300 bytes -> evict 2 oldest pairs.
        let evicted = enforce_disk_cap(&dir, 300).unwrap();
        assert_eq!(evicted, 2);

        assert!(!dir.join("utt_1000_0000.wav").exists());
        assert!(!dir.join("utt_1000_0000.json").exists());
        assert!(!dir.join("utt_1000_0001.wav").exists());
        assert!(!dir.join("utt_1000_0001.json").exists());
        assert!(dir.join("utt_1001_0000.wav").exists());
        assert!(dir.join("utt_1001_0000.json").exists());
        assert!(dir.join("utt_1002_0000.wav").exists());
        assert!(dir.join("utt_1002_0000.json").exists());
        assert!(dir.join("manifest.jsonl").exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
