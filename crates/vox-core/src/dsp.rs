use anyhow::{anyhow, Context, Result};
use rubato::{FftFixedIn, Resampler};

/// Frecuencia de muestreo objetivo requerida por whisper.cpp (16 kHz Mono).
pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Mezcla audio PCM intercalado de N canales a un único canal Mono.
pub fn downmix_to_mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }

    interleaved
        .chunks_exact(channels)
        .map(|frame| frame.iter().copied().sum::<f32>() / channels as f32)
        .collect()
}

/// Calcula la energía RMS (Root Mean Square) de una ventana de audio.
pub fn rms_energy(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }

    let sum_sq: f32 = samples.iter().map(|s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt()
}

/// Determina si una ventana de audio se considera silencio según el umbral RMS.
pub fn is_silence(samples: &[f32], rms_threshold: f32) -> bool {
    rms_energy(samples) < rms_threshold
}

/// Resampler mono hacia 16 kHz basado en `rubato`.
pub struct MonoResampler {
    input_rate: u32,
    chunk_size: usize,
    resampler: Option<FftFixedIn<f32>>,
    pending: Vec<f32>,
}

impl MonoResampler {
    pub fn new(input_rate: u32, chunk_size: usize) -> Result<Self> {
        if input_rate == 0 {
            return Err(anyhow!("La frecuencia de muestreo de entrada debe ser > 0"));
        }
        if chunk_size == 0 {
            return Err(anyhow!("El tamaño de bloque (chunk_size) debe ser > 0"));
        }

        let resampler = if input_rate == TARGET_SAMPLE_RATE {
            None
        } else {
            let fft = FftFixedIn::<f32>::new(
                input_rate as usize,
                TARGET_SAMPLE_RATE as usize,
                chunk_size,
                2,
                1,
            )
            .context("No se pudo inicializar el resampler FftFixedIn de rubato")?;
            Some(fft)
        };

        Ok(Self {
            input_rate,
            chunk_size,
            resampler,
            pending: Vec::new(),
        })
    }

    pub fn input_rate(&self) -> u32 {
        self.input_rate
    }

    /// Convierte muestras mono de `input_rate` a `16_000 Hz`.
    pub fn push_mono(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        let Some(resampler) = self.resampler.as_mut() else {
            return Ok(samples.to_vec());
        };

        self.pending.extend_from_slice(samples);
        let mut out = Vec::new();

        while self.pending.len() >= self.chunk_size {
            let chunk: Vec<f32> = self.pending.drain(..self.chunk_size).collect();
            let resampled = resampler
                .process(&[chunk], None)
                .context("Error durante el resampling a 16 kHz")?;
            if let Some(mono) = resampled.into_iter().next() {
                out.extend(mono);
            }
        }

        Ok(out)
    }

    /// Vacía el remanente con zero-padding si aún hay muestras pendientes.
    pub fn flush(&mut self) -> Result<Vec<f32>> {
        let Some(resampler) = self.resampler.as_mut() else {
            return Ok(std::mem::take(&mut self.pending));
        };

        if self.pending.is_empty() {
            return Ok(Vec::new());
        }

        let mut chunk = std::mem::take(&mut self.pending);
        chunk.resize(self.chunk_size, 0.0);
        let resampled = resampler
            .process(&[chunk], None)
            .context("Error al vaciar el buffer final del resampler")?;

        Ok(resampled.into_iter().next().unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_downmix_and_silence() {
        let stereo = vec![0.5, -0.5, 1.0, 0.0];
        let mono = downmix_to_mono(&stereo, 2);
        assert_eq!(mono, vec![0.0, 0.5]);

        assert!(is_silence(&[0.0, 0.001, -0.001], 0.01));
        assert!(!is_silence(&[0.5, -0.5, 0.5], 0.01));
    }

    #[test]
    fn test_resample_48khz_to_16khz() -> Result<()> {
        let mut resampler = MonoResampler::new(48_000, 1_024)?;
        let input = vec![0.1_f32; 4_096];
        let output = resampler.push_mono(&input)?;
        assert!(!output.is_empty());
        // 4096 muestras a 48kHz -> ~1365 muestras a 16kHz (factor 1/3)
        assert!(output.len() > 1_000 && output.len() < 1_600);
        Ok(())
    }
}
