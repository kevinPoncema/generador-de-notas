use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use std::path::PathBuf;
use std::sync::{Arc, Once};
use tracing::info;
use vox_core::domain::{Transcriber, TranscriptionResult};
use vox_core::dsp::TARGET_SAMPLE_RATE;
use whisper_rs::{
    get_lang_str, install_logging_hooks, FullParams, SamplingStrategy, WhisperContext,
    WhisperContextParameters,
};

static INIT_WHISPER_LOGS: Once = Once::new();

/// Parámetros de configuración para el motor local whisper.cpp.
#[derive(Debug, Clone)]
pub struct WhisperConfig {
    pub model_path: PathBuf,
    /// Código ISO-639-1 (ej. "es", "en") o `None` para autodetección.
    pub language: Option<String>,
    pub threads: i32,
}

/// Motor de transcripción local basado en `whisper.cpp` (vía `whisper-rs`).
pub struct WhisperTranscriber {
    ctx: Arc<WhisperContext>,
    language: Option<String>,
    threads: i32,
}

impl WhisperTranscriber {
    pub fn new(config: WhisperConfig) -> Result<Self> {
        INIT_WHISPER_LOGS.call_once(install_logging_hooks);

        if !config.model_path.exists() {
            return Err(anyhow!(
                "No se encontró el modelo de Whisper en '{}'. Descárgalo con: ./scripts/download-whisper-model.sh base",
                config.model_path.display()
            ));
        }

        let path_str = config
            .model_path
            .to_str()
            .ok_or_else(|| anyhow!("La ruta del modelo Whisper no es UTF-8 válida"))?;

        info!(
            model = %config.model_path.display(),
            language = ?config.language,
            threads = config.threads,
            "Cargando modelo whisper.cpp"
        );

        let ctx_params = WhisperContextParameters::default();
        let ctx = WhisperContext::new_with_params(path_str, ctx_params)
            .with_context(|| format!("Error cargando el modelo Whisper '{}'", config.model_path.display()))?;

        let normalized_lang = config
            .language
            .map(|l| l.trim().to_lowercase())
            .filter(|l| !l.is_empty() && l != "auto");

        Ok(Self {
            ctx: Arc::new(ctx),
            language: normalized_lang,
            threads: config.threads.max(1),
        })
    }
}

#[async_trait]
impl Transcriber for WhisperTranscriber {
    async fn transcribe(&self, pcm_16khz_mono: &[f32]) -> Result<TranscriptionResult> {
        if pcm_16khz_mono.is_empty() {
            return Ok(TranscriptionResult {
                detected_lang: self.language.clone().unwrap_or_else(|| "es".to_string()),
                text: String::new(),
                audio_duration_s: 0,
            });
        }

        let ctx = Arc::clone(&self.ctx);
        let language = self.language.clone();
        let threads = self.threads;
        let samples = pcm_16khz_mono.to_vec();
        let audio_duration_s = (samples.len() as f64 / TARGET_SAMPLE_RATE as f64).round() as i64;

        tokio::task::spawn_blocking(move || -> Result<TranscriptionResult> {
            let mut state = ctx
                .create_state()
                .context("No se pudo crear el estado de inferencia de whisper.cpp")?;

            let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
            params.set_n_threads(threads);
            params.set_translate(false);
            params.set_print_special(false);
            params.set_print_progress(false);
            params.set_print_realtime(false);
            params.set_print_timestamps(false);
            params.set_language(language.as_deref());

            state
                .full(params, &samples)
                .context("Error ejecutando inferencia en whisper.cpp")?;

            let lang_id = state.full_lang_id_from_state();
            let detected_lang = get_lang_str(lang_id)
                .map(str::to_string)
                .or(language)
                .unwrap_or_else(|| "es".to_string());

            let mut lines = Vec::new();
            for segment in state.as_iter() {
                let text = segment
                    .to_str_lossy()
                    .context("Error extrayendo texto del segmento de Whisper")?;
                let cleaned = text.trim();
                if cleaned.is_empty() {
                    continue;
                }
                let ts = format_centiseconds_hms(segment.start_timestamp());
                lines.push(format!("[{ts}] {cleaned}"));
            }

            Ok(TranscriptionResult {
                detected_lang,
                text: lines.join("\n"),
                audio_duration_s,
            })
        })
        .await
        .context("Falló la tarea bloqueante de transcripción Whisper")?
    }
}

/// Convierte timestamps de whisper.cpp (en centisegundos = 10ms) al formato `HH:MM:SS`.
pub fn format_centiseconds_hms(centiseconds: i64) -> String {
    let total_secs = (centiseconds.max(0)) / 100;
    let hours = total_secs / 3_600;
    let minutes = (total_secs % 3_600) / 60;
    let seconds = total_secs % 60;
    format!("{hours:02}:{minutes:02}:{seconds:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_centiseconds_hms() {
        assert_eq!(format_centiseconds_hms(0), "00:00:00");
        assert_eq!(format_centiseconds_hms(500), "00:00:05");
        assert_eq!(format_centiseconds_hms(72_400), "00:12:04");
        assert_eq!(format_centiseconds_hms(366_100), "01:01:01");
    }
}
