use std::path::Path;
use vox_core::{Transcriber, TranscriptionResult};

use crate::audio_file::load_wav_as_16khz_mono;
use crate::error::ServiceError;

/// Servicio de transcripción independiente de colas y base de datos.
pub struct TranscriptionService<T> {
    transcriber: T,
}

impl<T> TranscriptionService<T>
where
    T: Transcriber,
{
    pub fn new(transcriber: T) -> Self {
        Self { transcriber }
    }

    pub async fn transcribe_wav(&self, wav_path: &Path) -> Result<TranscriptionResult, ServiceError> {
        if !wav_path.exists() {
            return Err(ServiceError::fatal(format!(
                "No se encontró el archivo de audio '{}'",
                wav_path.display()
            )));
        }

        let pcm = load_wav_as_16khz_mono(wav_path)
            .map_err(|e| ServiceError::fatal(format!("Error leyendo audio WAV: {e}")))?;

        self.transcribe_pcm(&pcm).await
    }

    pub async fn transcribe_pcm(
        &self,
        pcm_16khz_mono: &[f32],
    ) -> Result<TranscriptionResult, ServiceError> {
        if pcm_16khz_mono.is_empty() {
            return Err(ServiceError::fatal(
                "El archivo de audio no contiene muestras útiles para transcribir",
            ));
        }

        self.transcriber
            .transcribe(pcm_16khz_mono)
            .await
            .map_err(|e| ServiceError::fatal(e.to_string()))
    }
}

#[cfg(feature = "whisper")]
pub mod lazy {
    use anyhow::Result;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use tokio::sync::Mutex;
    use vox_core::TranscriptionResult;

    use crate::audio_file::load_wav_as_16khz_mono;
    use crate::error::ServiceError;
    use crate::whisper::{GpuMode, WhisperConfig, WhisperTranscriber};

    /// Cargador perezoso de whisper.cpp: solo carga el modelo en RAM cuando se solicita una transcripción.
    pub struct LazyWhisperService {
        model_path: PathBuf,
        default_language: Option<String>,
        threads: i32,
        gpu_mode: GpuMode,
        cached: Mutex<Option<(String, Arc<WhisperTranscriber>)>>,
    }

    impl LazyWhisperService {
        pub fn new(
            model_path: PathBuf,
            default_language: Option<String>,
            threads: i32,
            gpu_mode: GpuMode,
        ) -> Self {
            Self {
                model_path,
                default_language,
                threads: threads.max(1),
                gpu_mode,
                cached: Mutex::new(None),
            }
        }

        pub async fn transcribe_wav(
            &self,
            wav_path: &Path,
            language_override: Option<&str>,
        ) -> Result<TranscriptionResult, ServiceError> {
            if !wav_path.exists() {
                return Err(ServiceError::fatal(format!(
                    "No se encontró el archivo de audio '{}'",
                    wav_path.display()
                )));
            }

            let pcm = load_wav_as_16khz_mono(wav_path)
                .map_err(|e| ServiceError::fatal(format!("Error leyendo audio WAV: {e}")))?;
            if pcm.is_empty() {
                return Err(ServiceError::fatal(
                    "El archivo de audio está vacío y no se puede transcribir",
                ));
            }

            let effective_lang = language_override
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_lowercase)
                .or_else(|| self.default_language.clone())
                .unwrap_or_else(|| "es".to_string());

            let transcriber = self.get_or_load(&effective_lang).await?;
            transcriber
                .transcribe_owned(pcm)
                .await
                .map_err(|e| ServiceError::fatal(e.to_string()))
        }

        async fn get_or_load(&self, language: &str) -> Result<Arc<WhisperTranscriber>, ServiceError> {
            let mut guard = self.cached.lock().await;
            if let Some((cached_lang, instance)) = &*guard {
                if cached_lang == language {
                    return Ok(Arc::clone(instance));
                }
            }

            let model_path = self.model_path.clone();
            let lang_opt = if language == "auto" {
                None
            } else {
                Some(language.to_string())
            };
            let threads = self.threads;
            let gpu_mode = self.gpu_mode;

            let loaded = tokio::task::spawn_blocking(move || {
                WhisperTranscriber::new(WhisperConfig {
                    model_path,
                    language: lang_opt,
                    threads,
                    gpu_mode,
                })
            })
            .await
            .map_err(|e| ServiceError::fatal(format!("Error cargando Whisper: {e}")))?
            .map_err(|e| ServiceError::fatal(e.to_string()))?;

            let arc = Arc::new(loaded);
            *guard = Some((language.to_string(), Arc::clone(&arc)));
            Ok(arc)
        }
    }
}
