use anyhow::{anyhow, Context, Result};
use hound::{SampleFormat, WavReader};
use std::path::Path;
use tracing::info;
use vox_core::dsp::{downmix_to_mono, MonoResampler, TARGET_SAMPLE_RATE};

/// Metadatos básicos de un archivo WAV almacenado en disco.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WavMetadata {
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub duration_s: i64,
    pub file_size_bytes: i64,
}

/// Inspecciona la cabecera WAV y el tamaño en disco sin cargar todas las muestras en memoria.
pub fn inspect_wav_metadata(path: impl AsRef<Path>) -> Result<WavMetadata> {
    let path = path.as_ref();
    let reader = WavReader::open(path)
        .with_context(|| format!("No se pudo abrir el archivo WAV: {}", path.display()))?;
    let spec = reader.spec();
    let frames = reader.duration();
    let duration_s = if spec.sample_rate > 0 {
        (frames as f64 / spec.sample_rate as f64).round() as i64
    } else {
        0
    };
    let file_size_bytes = std::fs::metadata(path)
        .map(|m| m.len() as i64)
        .unwrap_or(0);

    Ok(WavMetadata {
        sample_rate: spec.sample_rate,
        channels: spec.channels,
        bits_per_sample: spec.bits_per_sample,
        duration_s,
        file_size_bytes,
    })
}

/// Lee un archivo `.wav` (PCM entero o float, mono o multicanal, cualquier sample rate)
/// y lo normaliza a `16 kHz Mono f32` listo para `whisper.cpp`.
pub fn load_wav_as_16khz_mono(path: impl AsRef<Path>) -> Result<Vec<f32>> {
    let path = path.as_ref();
    let mut reader = WavReader::open(path)
        .with_context(|| format!("No se pudo abrir el archivo WAV: {}", path.display()))?;
    let spec = reader.spec();

    info!(
        path = %path.display(),
        sample_rate = spec.sample_rate,
        channels = spec.channels,
        bits_per_sample = spec.bits_per_sample,
        format = ?spec.sample_format,
        "Cargando archivo WAV"
    );

    let interleaved: Vec<f32> = match spec.sample_format {
        SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("Error leyendo muestras float del WAV")?,
        SampleFormat::Int => {
            if spec.bits_per_sample == 0 || spec.bits_per_sample > 32 {
                return Err(anyhow!(
                    "Profundidad de bits WAV no soportada: {}",
                    spec.bits_per_sample
                ));
            }
            let max_amplitude = ((1_i64 << (spec.bits_per_sample - 1)) - 1) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| (v as f32 / max_amplitude).clamp(-1.0, 1.0)))
                .collect::<std::result::Result<Vec<_>, _>>()
                .context("Error leyendo muestras PCM enteras del WAV")?
        }
    };

    let mono = downmix_to_mono(&interleaved, spec.channels as usize);
    if spec.sample_rate == TARGET_SAMPLE_RATE {
        return Ok(mono);
    }

    let mut resampler = MonoResampler::new(spec.sample_rate, 1_024)?;
    let mut out = resampler.push_mono(&mono)?;
    out.extend(resampler.flush()?);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hound::{WavSpec, WavWriter};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_load_stereo_48khz_wav_resamples_to_16khz_mono() -> Result<()> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let path = std::env::temp_dir().join(format!("vox_pipe_test_{nanos}.wav"));

        let spec = WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        {
            let mut writer = WavWriter::create(&path, spec)?;
            // 1 segundo estéreo a 48kHz = 48_000 frames (96_000 muestras intercaladas)
            for _ in 0..48_000 {
                writer.write_sample(10_000_i16)?;
                writer.write_sample(10_000_i16)?;
            }
            writer.finalize()?;
        }

        let pcm = load_wav_as_16khz_mono(&path)?;
        std::fs::remove_file(&path)?;

        // 1 segundo a 16kHz -> ~16_000 muestras
        assert!(pcm.len() >= 15_500 && pcm.len() <= 17_000);
        Ok(())
    }
}
