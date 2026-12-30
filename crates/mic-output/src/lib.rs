use std::io::{self, Write};
use std::process::{Child, ChildStdin, Command, Stdio};

use thiserror::Error;

pub const DEFAULT_VIRTUAL_SINK: &str = "deck_farfield_sink";
pub const DEFAULT_VIRTUAL_SOURCE: &str = "deck-farfield-mic";

#[derive(Debug, Error)]
pub enum OutputError {
    #[error("I/O error writing virtual mic stream: {0}")]
    Io(#[from] io::Error),
    #[error("audio output command failed: {0}")]
    CommandFailed(String),
}

pub trait VirtualMicSink {
    fn write_mono_f32(&mut self, samples: &[f32]) -> Result<(), OutputError>;
    fn flush(&mut self) -> Result<(), OutputError>;
}

pub fn f32_to_s16le_bytes(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let clamped = (s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
        out.extend_from_slice(&clamped.to_le_bytes());
    }
    out
}

pub struct StdoutPcmSink<W: Write = io::Stdout> {
    writer: W,
}

impl StdoutPcmSink<io::Stdout> {
    pub fn stdout() -> Self {
        Self {
            writer: io::stdout(),
        }
    }
}

impl<W: Write> StdoutPcmSink<W> {
    pub fn new(writer: W) -> Self {
        Self { writer }
    }

    pub fn into_inner(self) -> W {
        self.writer
    }
}

impl<W: Write> VirtualMicSink for StdoutPcmSink<W> {
    fn write_mono_f32(&mut self, samples: &[f32]) -> Result<(), OutputError> {
        let bytes = f32_to_s16le_bytes(samples);
        self.writer.write_all(&bytes)?;
        Ok(())
    }

    fn flush(&mut self) -> Result<(), OutputError> {
        self.writer.flush()?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlaybackBackend {
    #[default]
    PipeWire,
    Alsa,
}

pub fn build_playback_command(
    backend: PlaybackBackend,
    target: Option<&str>,
    sample_rate: u32,
    channels: u16,
) -> (String, Vec<String>) {
    let rate = sample_rate.to_string();
    let ch = channels.to_string();
    match backend {
        PlaybackBackend::PipeWire => {
            let mut args = vec!["--playback".into()];
            if let Some(t) = target.filter(|s| !s.is_empty()) {
                args.push("--target".into());
                args.push(t.into());
            }
            args.extend([
                "--raw".into(),
                "--format".into(),
                "s16".into(),
                "--rate".into(),
                rate,
                "--channels".into(),
                ch,
                "-".into(),
            ]);
            ("pw-cat".into(), args)
        }
        PlaybackBackend::Alsa => {
            let mut args = Vec::with_capacity(11);
            if let Some(dev) = target.filter(|s| !s.is_empty()) {
                args.push("-D".into());
                args.push(dev.into());
            }
            args.extend([
                "-f".into(),
                "S16_LE".into(),
                "-r".into(),
                rate,
                "-c".into(),
                ch,
                "-t".into(),
                "raw".into(),
                "-".into(),
            ]);
            ("aplay".into(), args)
        }
    }
}

pub struct PipeWirePlaybackSink {
    child: Child,
    stdin: Option<ChildStdin>,
}

impl PipeWirePlaybackSink {
    pub fn spawn(target_sink: &str, sample_rate: u32) -> Result<Self, OutputError> {
        Self::spawn_with_backend(PlaybackBackend::PipeWire, Some(target_sink), sample_rate, 1)
    }

    pub fn spawn_with_backend(
        backend: PlaybackBackend,
        target: Option<&str>,
        sample_rate: u32,
        channels: u16,
    ) -> Result<Self, OutputError> {
        let (program, args) = build_playback_command(backend, target, sample_rate, channels);
        let mut child = Command::new(&program)
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| OutputError::CommandFailed(format!("failed to spawn `{program}`: {e}")))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| OutputError::CommandFailed(format!("`{program}` stdin pipe unavailable")))?;

        Ok(Self {
            child,
            stdin: Some(stdin),
        })
    }
}

impl VirtualMicSink for PipeWirePlaybackSink {
    fn write_mono_f32(&mut self, samples: &[f32]) -> Result<(), OutputError> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| OutputError::CommandFailed("playback sink stdin closed".into()))?;
        let bytes = f32_to_s16le_bytes(samples);
        stdin.write_all(&bytes)?;
        Ok(())
    }

    fn flush(&mut self) -> Result<(), OutputError> {
        if let Some(stdin) = self.stdin.as_mut() {
            stdin.flush()?;
        }
        Ok(())
    }
}

impl Drop for PipeWirePlaybackSink {
    fn drop(&mut self) {
        if let Some(mut stdin) = self.stdin.take() {
            let _ = stdin.flush();
            drop(stdin);
        }
        let _ = self.child.wait();
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtualMicSetupResult {
    pub sink_name: String,
    pub source_name: String,
    pub created_sink: bool,
    pub created_source: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipeWireVirtualMic {
    pub sink_name: String,
    pub sink_description: String,
    pub source_name: String,
    pub source_description: String,
}

impl Default for PipeWireVirtualMic {
    fn default() -> Self {
        Self {
            sink_name: DEFAULT_VIRTUAL_SINK.into(),
            sink_description: "DeckFarfieldSink".into(),
            source_name: DEFAULT_VIRTUAL_SOURCE.into(),
            source_description: "DeckFarfieldMic".into(),
        }
    }
}

impl PipeWireVirtualMic {
    pub fn new(source_name: impl Into<String>) -> Self {
        let source_name = source_name.into();
        let sink_name = if source_name == DEFAULT_VIRTUAL_SOURCE {
            DEFAULT_VIRTUAL_SINK.into()
        } else {
            format!("{}_sink", source_name.trim_end_matches("-mic").replace('-', "_"))
        };
        Self {
            sink_name,
            source_name,
            ..Self::default()
        }
    }

    pub fn with_sink_name(mut self, sink_name: impl Into<String>) -> Self {
        self.sink_name = sink_name.into();
        self
    }

    pub fn null_sink_module_args(&self) -> Vec<String> {
        vec![
            "load-module".into(),
            "module-null-sink".into(),
            format!("sink_name={}", self.sink_name),
            format!("sink_properties=device.description={}", self.sink_description),
        ]
    }

    pub fn remap_source_module_args(&self) -> Vec<String> {
        vec![
            "load-module".into(),
            "module-remap-source".into(),
            format!("master={}.monitor", self.sink_name),
            format!("source_name={}", self.source_name),
            format!("source_properties=device.description={}", self.source_description),
        ]
    }

    pub fn ensure_created(&self) -> Result<VirtualMicSetupResult, OutputError> {
        let sources_out = run_pactl(&["list", "short", "sources"])?;
        if pactl_short_list_contains(&sources_out, &self.source_name) {
            return Ok(VirtualMicSetupResult {
                sink_name: self.sink_name.clone(),
                source_name: self.source_name.clone(),
                created_sink: false,
                created_source: false,
            });
        }

        let sinks_out = run_pactl(&["list", "short", "sinks"])?;
        let created_sink = if !pactl_short_list_contains(&sinks_out, &self.sink_name) {
            let args = self.null_sink_module_args();
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            run_pactl(&refs)?;
            true
        } else {
            false
        };

        let args = self.remap_source_module_args();
        let refs: Vec<&str> = args.iter().map(String::as_str).collect();
        run_pactl(&refs)?;

        Ok(VirtualMicSetupResult {
            sink_name: self.sink_name.clone(),
            source_name: self.source_name.clone(),
            created_sink,
            created_source: true,
        })
    }
}

pub fn pactl_short_list_contains(output: &str, name: &str) -> bool {
    output.lines().any(|line| {
        line.split_whitespace()
            .nth(1)
            .map(|col| col == name)
            .unwrap_or(false)
    })
}

fn run_pactl(args: &[&str]) -> Result<String, OutputError> {
    let output = Command::new("pactl")
        .args(args)
        .output()
        .map_err(|e| OutputError::CommandFailed(format!("failed to run `pactl`: {e}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(OutputError::CommandFailed(format!(
            "pactl {} failed ({}): {}",
            args.join(" "),
            output.status,
            stderr.trim()
        )));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipeWireLoopbackConfig {
    pub source_name: String,
    pub description: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub capture_device: Option<String>,
}

impl Default for PipeWireLoopbackConfig {
    fn default() -> Self {
        Self {
            source_name: DEFAULT_VIRTUAL_SOURCE.into(),
            description: "Steam Deck Far-Field Beamformed Mic".into(),
            sample_rate: 16_000,
            channels: 1,
            capture_device: None,
        }
    }
}

impl PipeWireLoopbackConfig {
    pub fn new(source_name: impl Into<String>) -> Self {
        Self {
            source_name: source_name.into(),
            ..Self::default()
        }
    }

    pub fn render_spa_conf(&self) -> String {
        let target_line = match &self.capture_device {
            Some(dev) => format!("                target.object = \"{dev}\"\n"),
            None => String::new(),
        };
        format!(
            r#"# Drop into ~/.config/pipewire/pipewire.conf.d/50-{name}.conf
context.modules = [
    {{
        name = libpipewire-module-loopback
        args = {{
            node.description = "{desc}"
            audio.rate = {rate}
            audio.channels = {channels}
            audio.position = [ MONO ]
            capture.props = {{
                node.name = "{name}.sink"
                media.class = "Audio/Sink"
{target_line}            }}
            playback.props = {{
                node.name = "{name}"
                node.description = "{desc}"
                media.class = "Audio/Source"
            }}
        }}
    }}
]
"#,
            name = self.source_name,
            desc = self.description,
            rate = self.sample_rate,
            channels = self.channels,
            target_line = target_line,
        )
    }

    pub fn pw_cat_playback_cmd(&self) -> String {
        format!(
            "pw-cat --playback --raw --rate {} --channels {} --format s16 --target {}.sink -",
            self.sample_rate, self.channels, self.source_name
        )
    }

    pub fn alsa_loopback_hint(&self) -> String {
        format!(
            "aplay -D hw:Loopback,0,0 -f S16_LE -r {} -c {}",
            self.sample_rate, self.channels
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stdout_pcm_sink_encodes_s16le_samples() {
        let mut sink = StdoutPcmSink::new(Vec::new());
        sink.write_mono_f32(&[0.0, 1.0, -1.0, 0.5]).unwrap();
        sink.flush().unwrap();
        let bytes = sink.into_inner();
        assert_eq!(bytes.len(), 8);

        let decoded: Vec<i16> = bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(decoded[0], 0);
        assert_eq!(decoded[1], i16::MAX);
        assert_eq!(decoded[2], -i16::MAX);
        assert!((decoded[3] - 16384).abs() <= 1);
    }

    #[test]
    fn pipewire_config_contains_virtual_source_and_rate() {
        let cfg = PipeWireLoopbackConfig {
            source_name: "deck-farfield-mic".into(),
            capture_device: Some("alsa_input.pci-0000_04_00.5".into()),
            ..Default::default()
        };
        let rendered = cfg.render_spa_conf();
        assert!(rendered.contains("libpipewire-module-loopback"));
        assert!(rendered.contains("node.name = \"deck-farfield-mic\""));
        assert!(rendered.contains("media.class = \"Audio/Source\""));
        assert!(rendered.contains("audio.rate = 16000"));
        assert!(rendered.contains("target.object = \"alsa_input.pci-0000_04_00.5\""));
        assert!(cfg.pw_cat_playback_cmd().contains("deck-farfield-mic.sink"));
    }

    #[test]
    fn build_pipewire_and_alsa_playback_args() {
        let (prog, args) = build_playback_command(
            PlaybackBackend::PipeWire,
            Some("deck_farfield_sink"),
            16_000,
            1,
        );
        assert_eq!(prog, "pw-cat");
        assert_eq!(
            args,
            vec![
                "--playback",
                "--target",
                "deck_farfield_sink",
                "--raw",
                "--format",
                "s16",
                "--rate",
                "16000",
                "--channels",
                "1",
                "-",
            ]
        );

        let (prog, args) =
            build_playback_command(PlaybackBackend::Alsa, Some("hw:Loopback,0,0"), 16_000, 1);
        assert_eq!(prog, "aplay");
        assert_eq!(
            args,
            vec![
                "-D",
                "hw:Loopback,0,0",
                "-f",
                "S16_LE",
                "-r",
                "16000",
                "-c",
                "1",
                "-t",
                "raw",
                "-",
            ]
        );
    }

    #[test]
    fn pactl_short_list_parsing_detects_exact_name() {
        let sample = "\
42\talsa_input.pci-0000_04_00.5-platform-acp5x_mach.0.HiFi__Mic__source\tPipeWire\ts32le 2ch 48000Hz\tRUNNING
58\tdeck_farfield_sink.monitor\tPipeWire\ts16le 1ch 16000Hz\tIDLE
59\tdeck-farfield-mic\tPipeWire\ts16le 1ch 16000Hz\tSUSPENDED
";
        assert!(pactl_short_list_contains(sample, "deck-farfield-mic"));
        assert!(pactl_short_list_contains(sample, "deck_farfield_sink.monitor"));
        assert!(!pactl_short_list_contains(sample, "deck_farfield_sink"));
        assert!(!pactl_short_list_contains(sample, "deck-farfield"));
    }

    #[test]
    fn virtual_mic_module_args_match_expected_pactl_invocations() {
        let vm = PipeWireVirtualMic::default();
        assert_eq!(
            vm.null_sink_module_args(),
            vec![
                "load-module",
                "module-null-sink",
                "sink_name=deck_farfield_sink",
                "sink_properties=device.description=DeckFarfieldSink",
            ]
        );
        assert_eq!(
            vm.remap_source_module_args(),
            vec![
                "load-module",
                "module-remap-source",
                "master=deck_farfield_sink.monitor",
                "source_name=deck-farfield-mic",
                "source_properties=device.description=DeckFarfieldMic",
            ]
        );
    }
}
