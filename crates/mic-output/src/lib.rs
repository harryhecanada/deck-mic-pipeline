use std::io::{self, Write};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum OutputError {
    #[error("I/O error writing virtual mic stream: {0}")]
    Io(#[from] io::Error),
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

/// Streams raw 16 kHz mono signed 16-bit little-endian PCM to a writer (stdout by default)
/// so it can be piped to `pw-cat`, `pw-record`, or an ALSA `snd-aloop` virtual device.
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
            source_name: "deck-farfield-mic".into(),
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
}
