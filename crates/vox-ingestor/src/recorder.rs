use anyhow::{Context, Result};
use hound::{SampleFormat, WavSpec, WavWriter};
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use vox_core::domain::AudioChunk;
use vox_core::dsp::{downmix_to_mono, is_silence, MonoResampler, TARGET_SAMPLE_RATE};

#[derive(Debug, Clone, Copy)]
pub struct SilenceTrimConfig {
    pub enabled: bool,
    pub rms_threshold: f32,
    pub max_trailing_silence_ms: u64,
}

impl SilenceTrimConfig {
    #[cfg(test)]
    pub fn disabled(rms_threshold: f32) -> Self {
        Self {
            enabled: false,
            rms_threshold,
            max_trailing_silence_ms: 1_500,
        }
    }

    fn max_trailing_silence_samples(&self) -> usize {
        ((TARGET_SAMPLE_RATE as u64 * self.max_trailing_silence_ms) / 1_000) as usize
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RecordingStats {
    pub total_captured_samples: usize,
    pub kept_samples: usize,
    pub trimmed_silence_samples: usize,
    pub paused_discarded_samples: usize,
}

impl RecordingStats {
    #[allow(dead_code)]
    pub fn total_duration_s(&self) -> f64 {
        self.total_captured_samples as f64 / TARGET_SAMPLE_RATE as f64
    }

    pub fn kept_duration_s(&self) -> f64 {
        self.kept_samples as f64 / TARGET_SAMPLE_RATE as f64
    }

    pub fn trimmed_silence_duration_s(&self) -> f64 {
        self.trimmed_silence_samples as f64 / TARGET_SAMPLE_RATE as f64
    }
}

#[derive(Debug, Clone)]
pub struct FinishedRecording {
    pub wav_path: PathBuf,
    pub stats: RecordingStats,
}

pub struct WavStreamRecorder {
    wav_path: PathBuf,
    writer: WavWriter<BufWriter<File>>,
    resampler: Option<MonoResampler>,
    silence_config: SilenceTrimConfig,
    consecutive_silence_samples: usize,
    has_seen_voice: bool,
    stats: RecordingStats,
}

impl WavStreamRecorder {
    pub fn create(wav_path: impl AsRef<Path>, silence_config: SilenceTrimConfig) -> Result<Self> {
        let wav_path = wav_path.as_ref().to_path_buf();
        if let Some(parent) = wav_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!(
                        "No se pudo crear el directorio del archivo WAV: {}",
                        parent.display()
                    )
                })?;
            }
        }

        let spec = WavSpec {
            channels: 1,
            sample_rate: TARGET_SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        };
        let writer = WavWriter::create(&wav_path, spec).with_context(|| {
            format!("No se pudo crear el archivo WAV en {}", wav_path.display())
        })?;

        Ok(Self {
            wav_path,
            writer,
            resampler: None,
            silence_config,
            consecutive_silence_samples: 0,
            has_seen_voice: false,
            stats: RecordingStats::default(),
        })
    }

    pub fn record_paused_chunk(&mut self, chunk: &AudioChunk) {
        let mono_len = chunk.samples.len() / (chunk.channels.max(1) as usize);
        let scaled = ((mono_len as u64 * TARGET_SAMPLE_RATE as u64)
            / chunk.sample_rate.max(1) as u64) as usize;
        self.stats.paused_discarded_samples += scaled;
    }

    pub fn push_chunk(&mut self, chunk: &AudioChunk) -> Result<()> {
        if chunk.samples.is_empty() {
            return Ok(());
        }

        let mono = downmix_to_mono(&chunk.samples, chunk.channels.max(1) as usize);
        let pcm_16khz = self.resample_to_16khz(chunk.sample_rate, &mono)?;
        self.ingest_mono_16khz(&pcm_16khz)
    }

    pub fn finish(mut self) -> Result<FinishedRecording> {
        if let Some(resampler) = self.resampler.as_mut() {
            let tail = resampler.flush()?;
            if !tail.is_empty() {
                self.ingest_mono_16khz(&tail)?;
            }
        }

        self.writer
            .finalize()
            .with_context(|| format!("Error finalizando WAV en {}", self.wav_path.display()))?;

        Ok(FinishedRecording {
            wav_path: self.wav_path,
            stats: self.stats,
        })
    }

    fn resample_to_16khz(&mut self, input_rate: u32, mono: &[f32]) -> Result<Vec<f32>> {
        if input_rate == TARGET_SAMPLE_RATE {
            return Ok(mono.to_vec());
        }

        let needs_new = self
            .resampler
            .as_ref()
            .map(|r| r.input_rate() != input_rate)
            .unwrap_or(true);

        if needs_new {
            self.resampler = Some(MonoResampler::new(input_rate, 1_024)?);
        }

        self.resampler
            .as_mut()
            .expect("resampler initialized")
            .push_mono(mono)
    }

    fn ingest_mono_16khz(&mut self, samples: &[f32]) -> Result<()> {
        if samples.is_empty() {
            return Ok(());
        }

        self.stats.total_captured_samples += samples.len();

        if !self.silence_config.enabled {
            return self.write_samples(samples);
        }

        if !is_silence(samples, self.silence_config.rms_threshold) {
            self.has_seen_voice = true;
            self.consecutive_silence_samples = 0;
            return self.write_samples(samples);
        }

        if !self.has_seen_voice {
            self.stats.trimmed_silence_samples += samples.len();
            return Ok(());
        }

        let max_trailing = self.silence_config.max_trailing_silence_samples();
        let remaining_budget = max_trailing.saturating_sub(self.consecutive_silence_samples);
        self.consecutive_silence_samples += samples.len();

        if remaining_budget == 0 {
            self.stats.trimmed_silence_samples += samples.len();
            return Ok(());
        }

        let keep_count = samples.len().min(remaining_budget);
        self.write_samples(&samples[..keep_count])?;
        self.stats.trimmed_silence_samples += samples.len() - keep_count;
        Ok(())
    }

    fn write_samples(&mut self, samples: &[f32]) -> Result<()> {
        for &sample in samples {
            let quantized = (sample.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
            self.writer.write_sample(quantized)?;
        }
        self.stats.kept_samples += samples.len();
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RawRecordingStats {
    pub sample_rate: u32,
    pub channels: u16,
    pub total_frames: usize,
    pub kept_frames: usize,
    pub trimmed_silence_frames: usize,
    pub paused_discarded_frames: usize,
}

impl RawRecordingStats {
    pub fn total_duration_s(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.total_frames as f64 / self.sample_rate as f64
        }
    }

    pub fn kept_duration_s(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.kept_frames as f64 / self.sample_rate as f64
        }
    }

    pub fn trimmed_silence_duration_s(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.trimmed_silence_frames as f64 / self.sample_rate as f64
        }
    }

    pub fn paused_discarded_duration_s(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.paused_discarded_frames as f64 / self.sample_rate as f64
        }
    }
}

#[derive(Debug, Clone)]
pub struct FinishedRawRecording {
    pub wav_path: PathBuf,
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub file_size_bytes: i64,
    pub stats: RawRecordingStats,
}

/// Grabador WAV de alta fidelidad que preserva frecuencia y canales nativos (ej. 48 kHz estéreo 16-bit).
pub struct RawWavRecorder {
    wav_path: PathBuf,
    writer: Option<WavWriter<BufWriter<File>>>,
    silence_config: SilenceTrimConfig,
    consecutive_silence_frames: usize,
    has_seen_voice: bool,
    stats: RawRecordingStats,
}

impl RawWavRecorder {
    pub fn new(wav_path: impl AsRef<Path>, silence_config: SilenceTrimConfig) -> Self {
        Self {
            wav_path: wav_path.as_ref().to_path_buf(),
            writer: None,
            silence_config,
            consecutive_silence_frames: 0,
            has_seen_voice: false,
            stats: RawRecordingStats::default(),
        }
    }

    pub fn record_paused_chunk(&mut self, chunk: &AudioChunk) {
        let channels = chunk.channels.max(1) as usize;
        if self.stats.sample_rate == 0 {
            self.stats.sample_rate = chunk.sample_rate;
            self.stats.channels = chunk.channels.max(1);
        }
        self.stats.paused_discarded_frames += chunk.samples.len() / channels;
    }

    pub fn push_chunk(&mut self, chunk: &AudioChunk) -> Result<()> {
        if chunk.samples.is_empty() {
            return Ok(());
        }

        let channels = chunk.channels.max(1);
        let frames = chunk.samples.len() / channels as usize;
        if frames == 0 {
            return Ok(());
        }

        if self.stats.sample_rate == 0 {
            self.stats.sample_rate = chunk.sample_rate;
            self.stats.channels = channels;
        }
        self.stats.total_frames += frames;

        if !self.silence_config.enabled {
            return self.write_interleaved(chunk.sample_rate, channels, &chunk.samples, frames);
        }

        if !is_silence(&chunk.samples, self.silence_config.rms_threshold) {
            self.has_seen_voice = true;
            self.consecutive_silence_frames = 0;
            return self.write_interleaved(chunk.sample_rate, channels, &chunk.samples, frames);
        }

        if !self.has_seen_voice {
            self.stats.trimmed_silence_frames += frames;
            return Ok(());
        }

        let max_trailing_frames =
            ((self.stats.sample_rate as u64 * self.silence_config.max_trailing_silence_ms) / 1_000)
                as usize;
        let remaining_budget = max_trailing_frames.saturating_sub(self.consecutive_silence_frames);
        self.consecutive_silence_frames += frames;

        if remaining_budget == 0 {
            self.stats.trimmed_silence_frames += frames;
            return Ok(());
        }

        let keep_frames = frames.min(remaining_budget);
        let keep_samples = keep_frames * channels as usize;
        self.write_interleaved(
            chunk.sample_rate,
            channels,
            &chunk.samples[..keep_samples],
            keep_frames,
        )?;
        self.stats.trimmed_silence_frames += frames - keep_frames;
        Ok(())
    }

    pub fn finish(mut self) -> Result<FinishedRawRecording> {
        let mut file_size_bytes = 0_i64;
        if let Some(writer) = self.writer.take() {
            writer
                .finalize()
                .with_context(|| format!("Error finalizando WAV en {}", self.wav_path.display()))?;
            file_size_bytes = std::fs::metadata(&self.wav_path)
                .map(|m| m.len() as i64)
                .unwrap_or(0);
        }

        Ok(FinishedRawRecording {
            wav_path: self.wav_path,
            sample_rate: if self.stats.sample_rate == 0 {
                48_000
            } else {
                self.stats.sample_rate
            },
            channels: if self.stats.channels == 0 {
                2
            } else {
                self.stats.channels
            },
            bits_per_sample: 16,
            file_size_bytes,
            stats: self.stats,
        })
    }

    fn ensure_writer(&mut self, sample_rate: u32, channels: u16) -> Result<&mut WavWriter<BufWriter<File>>> {
        if self.writer.is_none() {
            if let Some(parent) = self.wav_path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).with_context(|| {
                        format!(
                            "No se pudo crear el directorio del archivo WAV: {}",
                            parent.display()
                        )
                    })?;
                }
            }

            let spec = WavSpec {
                channels,
                sample_rate,
                bits_per_sample: 16,
                sample_format: SampleFormat::Int,
            };
            let writer = WavWriter::create(&self.wav_path, spec).with_context(|| {
                format!("No se pudo crear el archivo WAV en {}", self.wav_path.display())
            })?;
            self.writer = Some(writer);
        }

        Ok(self.writer.as_mut().expect("writer initialized"))
    }

    fn write_interleaved(
        &mut self,
        sample_rate: u32,
        channels: u16,
        samples: &[f32],
        frames: usize,
    ) -> Result<()> {
        let writer = self.ensure_writer(sample_rate, channels)?;
        for &sample in samples {
            let quantized = (sample.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
            writer.write_sample(quantized)?;
        }
        self.stats.kept_frames += frames;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_wav_path(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("vox_pipe_rec_{tag}_{nanos}.wav"))
    }

    fn voice_chunk(sample_rate: u32, len: usize) -> AudioChunk {
        AudioChunk {
            sample_rate,
            channels: 1,
            samples: vec![0.35; len],
        }
    }

    fn silence_chunk(sample_rate: u32, len: usize) -> AudioChunk {
        AudioChunk {
            sample_rate,
            channels: 1,
            samples: vec![0.0; len],
        }
    }

    #[test]
    fn trims_long_silence_break_while_preserving_voice_and_trailing_margin() -> Result<()> {
        let path = unique_wav_path("trim");
        let config = SilenceTrimConfig {
            enabled: true,
            rms_threshold: 0.01,
            max_trailing_silence_ms: 500,
        };

        let mut recorder = WavStreamRecorder::create(&path, config)?;
        recorder.push_chunk(&silence_chunk(16_000, 16_000))?;
        recorder.push_chunk(&voice_chunk(16_000, 16_000))?;
        for _ in 0..20 {
            recorder.push_chunk(&silence_chunk(16_000, 16_000))?;
        }
        recorder.push_chunk(&voice_chunk(16_000, 16_000))?;

        let finished = recorder.finish()?;
        std::fs::remove_file(&finished.wav_path)?;

        assert_eq!(finished.stats.total_captured_samples, 23 * 16_000);
        assert_eq!(finished.stats.kept_samples, 2 * 16_000 + 8_000);
        assert_eq!(finished.stats.trimmed_silence_samples, 20 * 16_000 + 8_000);
        Ok(())
    }

    #[test]
    fn keeps_all_silence_when_trim_is_disabled() -> Result<()> {
        let path = unique_wav_path("notrim");
        let mut recorder = WavStreamRecorder::create(&path, SilenceTrimConfig::disabled(0.01))?;

        recorder.push_chunk(&silence_chunk(16_000, 16_000))?;
        recorder.push_chunk(&voice_chunk(16_000, 16_000))?;

        let finished = recorder.finish()?;
        std::fs::remove_file(&finished.wav_path)?;

        assert_eq!(finished.stats.kept_samples, 32_000);
        assert_eq!(finished.stats.trimmed_silence_samples, 0);
        Ok(())
    }

    #[test]
    fn records_zero_kept_samples_when_only_silence_and_trim_enabled() -> Result<()> {
        let path = unique_wav_path("only_silence");
        let config = SilenceTrimConfig {
            enabled: true,
            rms_threshold: 0.01,
            max_trailing_silence_ms: 500,
        };

        let mut recorder = WavStreamRecorder::create(&path, config)?;
        recorder.push_chunk(&silence_chunk(16_000, 32_000))?;

        let finished = recorder.finish()?;
        std::fs::remove_file(&finished.wav_path)?;

        assert_eq!(finished.stats.kept_samples, 0);
        assert_eq!(finished.stats.trimmed_silence_samples, 32_000);
        Ok(())
    }
}
