use std::path::Path;

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};

use crate::AudioError;

pub fn write_stereo_wav(
    path: &Path,
    sample_rate: u32,
    samples: &[[f32; 2]],
) -> Result<(), AudioError> {
    let spec = WavSpec {
        channels: 2,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(path, spec)?;
    for &[l, r] in samples {
        writer.write_sample(f32_to_i16(l))?;
        writer.write_sample(f32_to_i16(r))?;
    }
    writer.finalize()?;
    Ok(())
}

pub fn read_stereo_wav(path: &Path) -> Result<(u32, Vec<[f32; 2]>), AudioError> {
    let mut reader = WavReader::open(path)?;
    let spec = reader.spec();
    let raw: Vec<i16> = reader.samples::<i16>().collect::<Result<_, _>>()?;
    let mut frames = Vec::with_capacity(raw.len() / 2);
    for pair in raw.chunks_exact(2) {
        frames.push([
            pair[0] as f32 / i16::MAX as f32,
            pair[1] as f32 / i16::MAX as f32,
        ]);
    }
    Ok((spec.sample_rate, frames))
}

fn f32_to_i16(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stereo_wav_roundtrip() {
        let dir = std::env::temp_dir();
        let path = dir.join("mic_dsp_test_roundtrip.wav");
        let input = vec![[0.25, -0.5], [0.0, 0.75], [-0.25, 0.125]];
        write_stereo_wav(&path, 16_000, &input).unwrap();
        let (sr, out) = read_stereo_wav(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(sr, 16_000);
        assert_eq!(out.len(), input.len());
        for (a, b) in input.iter().zip(out.iter()) {
            assert!((a[0] - b[0]).abs() < 1e-3);
            assert!((a[1] - b[1]).abs() < 1e-3);
        }
    }
}
