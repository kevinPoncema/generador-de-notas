use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use std::path::PathBuf;
use std::sync::{Arc, Once};
use tracing::{info, warn};
use vox_core::domain::{Transcriber, TranscriptionResult};
use vox_core::dsp::TARGET_SAMPLE_RATE;
use whisper_rs::{
    get_lang_str, install_logging_hooks, FullParams, SamplingStrategy, WhisperContext,
    WhisperContextParameters,
};

use crate::silence::{
    compact_silence_with_time_map, format_centiseconds_hms, CompactedAudio, SilenceFilterConfig,
};

static INIT_WHISPER_LOGS: Once = Once::new();

pub const DEFAULT_WHISPER_LANGUAGE: &str = "es";

/// Modo de selección de aceleración GPU controlado por `WHISPER_USE_GPU`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuMode {
    /// Intenta GPU si hay backend compilado y disponible; si falla, cae a CPU.
    Auto,
    /// Fuerza GPU (error si no hay backend compilado o falla la inicialización).
    ForceGpu,
    /// Fuerza ejecución solo en CPU.
    ForceCpu,
}

impl Default for GpuMode {
    fn default() -> Self {
        Self::Auto
    }
}

impl GpuMode {
    pub fn from_env() -> Self {
        match std::env::var("WHISPER_USE_GPU") {
            Ok(raw) => match Self::parse(&raw) {
                Ok(mode) => mode,
                Err(_) => {
                    warn!(
                        value = %raw,
                        "Valor inválido en WHISPER_USE_GPU (usa auto|true|false); usando 'auto'"
                    );
                    Self::Auto
                }
            },
            Err(_) => Self::Auto,
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "true" | "1" | "yes" | "on" => Ok(Self::ForceGpu),
            "false" | "0" | "no" | "off" => Ok(Self::ForceCpu),
            other => Err(anyhow!(
                "Valor inválido para WHISPER_USE_GPU: '{other}' (usa auto, true o false)"
            )),
        }
    }
}

/// Backend efectivamente activo después de inicializar `WhisperContext`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WhisperBackend {
    Gpu(&'static str),
    Cpu,
}

impl WhisperBackend {
    pub fn label(&self) -> String {
        match self {
            WhisperBackend::Gpu(name) => format!("GPU ({name})"),
            WhisperBackend::Cpu => "CPU".to_string(),
        }
    }
}

/// Plan de inicialización puro (testeable sin hardware GPU real).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendPlan {
    /// Intentar GPU y hacer fallback a CPU si falla.
    TryGpuWithCpuFallback(&'static str),
    /// Requerir GPU y propagar error si falla.
    RequireGpu(&'static str),
    /// Usar solo CPU (no intentar GPU).
    CpuOnly,
    /// Se forzó GPU pero no hay backend compilado en el binario.
    MissingCompiledGpuBackend,
}

/// Devuelve el nombre del backend GPU compilado en este binario, si existe.
pub fn compiled_gpu_backend() -> Option<&'static str> {
    if cfg!(all(feature = "cuda", feature = "vulkan")) {
        Some("CUDA+Vulkan")
    } else if cfg!(feature = "cuda") {
        Some("CUDA")
    } else if cfg!(feature = "vulkan") {
        Some("Vulkan")
    } else {
        None
    }
}

/// Resuelve cómo inicializar Whisper según `WHISPER_USE_GPU` y features compiladas.
pub fn resolve_backend_plan(mode: GpuMode, compiled_gpu: Option<&'static str>) -> BackendPlan {
    match (mode, compiled_gpu) {
        (GpuMode::ForceCpu, _) => BackendPlan::CpuOnly,
        (GpuMode::Auto, Some(name)) => BackendPlan::TryGpuWithCpuFallback(name),
        (GpuMode::Auto, None) => BackendPlan::CpuOnly,
        (GpuMode::ForceGpu, Some(name)) => BackendPlan::RequireGpu(name),
        (GpuMode::ForceGpu, None) => BackendPlan::MissingCompiledGpuBackend,
    }
}

/// Calcula el número de hilos por defecto priorizando bajo consumo:
/// la mitad de los núcleos disponibles (mínimo 2).
pub fn default_thread_count_from_cores(available_cores: usize) -> i32 {
    (available_cores / 2).max(2) as i32
}

/// Resuelve hilos desde `WHISPER_THREADS` o la mitad de núcleos disponibles (mínimo 2).
pub fn resolve_default_threads() -> i32 {
    if let Ok(raw) = std::env::var("WHISPER_THREADS") {
        if let Ok(parsed) = raw.trim().parse::<i32>() {
            if parsed > 0 {
                return parsed;
            }
        }
    }
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    default_thread_count_from_cores(cores)
}

/// Normaliza un idioma: `None` solo cuando se pide explícitamente `"auto"`.
/// Si está vacío o ausente, fija `"es"` para evitar el costo de autodetección.
pub fn normalize_whisper_language(raw: Option<&str>) -> Option<String> {
    match raw.map(|s| s.trim().to_ascii_lowercase()) {
        Some(ref lang) if lang == "auto" => None,
        Some(lang) if !lang.is_empty() => Some(lang),
        _ => Some(DEFAULT_WHISPER_LANGUAGE.to_string()),
    }
}

/// Resuelve idioma por defecto desde `WHISPER_LANGUAGE` (por defecto `"es"`).
pub fn resolve_default_language() -> Option<String> {
    match std::env::var("WHISPER_LANGUAGE") {
        Ok(raw) => normalize_whisper_language(Some(&raw)),
        Err(_) => Some(DEFAULT_WHISPER_LANGUAGE.to_string()),
    }
}

/// Parámetros de configuración para el motor local whisper.cpp.
#[derive(Debug, Clone)]
pub struct WhisperConfig {
    pub model_path: PathBuf,
    /// Código ISO-639-1 (ej. `"es"`, `"en"`), `"auto"` o `None` (usa `DEFAULT_WHISPER_LANGUAGE`).
    pub language: Option<String>,
    pub threads: i32,
    pub gpu_mode: GpuMode,
}

impl WhisperConfig {
    pub fn from_model_path(model_path: PathBuf) -> Self {
        Self {
            model_path,
            language: resolve_default_language(),
            threads: resolve_default_threads(),
            gpu_mode: GpuMode::from_env(),
        }
    }
}

/// Motor de transcripción local basado en `whisper.cpp` (vía `whisper-rs`).
pub struct WhisperTranscriber {
    ctx: Arc<WhisperContext>,
    language: Option<String>,
    threads: i32,
    backend: WhisperBackend,
    silence_filter: SilenceFilterConfig,
}

impl WhisperTranscriber {
    pub fn new(config: WhisperConfig) -> Result<Self> {
        INIT_WHISPER_LOGS.call_once(install_logging_hooks);

        if !config.model_path.exists() {
            return Err(anyhow!(
                "No se encontró el modelo de Whisper en '{}'. Descárgalo con: ./scripts/download-whisper-model.sh small-q5_1",
                config.model_path.display()
            ));
        }

        let path_str = config
            .model_path
            .to_str()
            .ok_or_else(|| anyhow!("La ruta del modelo Whisper no es UTF-8 válida"))?;

        let normalized_lang = match config.language.as_deref() {
            Some(raw) => normalize_whisper_language(Some(raw)),
            None => None,
        };
        let threads = config.threads.max(1);
        let compiled_gpu = compiled_gpu_backend();
        let plan = resolve_backend_plan(config.gpu_mode, compiled_gpu);

        let (ctx, backend) = init_whisper_context(path_str, config.gpu_mode, plan)?;

        info!(
            model = %config.model_path.display(),
            backend = %backend.label(),
            gpu_mode = ?config.gpu_mode,
            language = %normalized_lang.as_deref().unwrap_or("auto"),
            threads,
            "Modelo whisper.cpp inicializado"
        );

        Ok(Self {
            ctx: Arc::new(ctx),
            language: normalized_lang,
            threads,
            backend,
            silence_filter: SilenceFilterConfig::from_env(),
        })
    }

    pub fn backend(&self) -> WhisperBackend {
        self.backend
    }

    /// Transcribe un buffer PCM ya poseído sin duplicarlo en memoria,
    /// filtrando silencios largos y remapeando los timestamps al audio original.
    pub async fn transcribe_owned(&self, samples: Vec<f32>) -> Result<TranscriptionResult> {
        if samples.is_empty() {
            return Ok(TranscriptionResult {
                detected_lang: self
                    .language
                    .clone()
                    .unwrap_or_else(|| DEFAULT_WHISPER_LANGUAGE.to_string()),
                text: String::new(),
                audio_duration_s: 0,
            });
        }

        let ctx = Arc::clone(&self.ctx);
        let language = self.language.clone();
        let threads = self.threads;
        let silence_filter = self.silence_filter;
        let audio_duration_s = (samples.len() as f64 / TARGET_SAMPLE_RATE as f64).round() as i64;

        tokio::task::spawn_blocking(move || -> Result<TranscriptionResult> {
            let compacted = compact_silence_with_time_map(samples, silence_filter);
            if compacted.samples.is_empty() {
                return Ok(TranscriptionResult {
                    detected_lang: language
                        .unwrap_or_else(|| DEFAULT_WHISPER_LANGUAGE.to_string()),
                    text: String::new(),
                    audio_duration_s,
                });
            }

            let removed_s = compacted.removed_seconds();
            if removed_s >= 1.0 {
                info!(
                    removed_silence_s = format!("{removed_s:.1}"),
                    segments = compacted.segments.len(),
                    "Silencios largos filtrados en memoria antes de Whisper (timestamps preservados)"
                );
            }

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
            params.set_suppress_blank(true);
            params.set_suppress_nst(true);
            params.set_no_speech_thold(0.6);
            params.set_no_context(true);
            params.set_language(language.as_deref());

            let CompactedAudio {
                samples: compacted_pcm,
                original_len_samples,
                segments,
            } = compacted;

            state
                .full(params, &compacted_pcm)
                .context("Error ejecutando inferencia en whisper.cpp")?;

            // Liberar el buffer PCM antes de construir el texto final (útil en audios largos).
            drop(compacted_pcm);

            let time_mapper = CompactedAudio {
                samples: Vec::new(),
                original_len_samples,
                segments,
            };

            let lang_id = state.full_lang_id_from_state();
            let detected_lang = get_lang_str(lang_id)
                .map(str::to_string)
                .or(language)
                .unwrap_or_else(|| DEFAULT_WHISPER_LANGUAGE.to_string());

            let mut lines = Vec::new();
            for segment in state.as_iter() {
                let text = segment
                    .to_str_lossy()
                    .context("Error extrayendo texto del segmento de Whisper")?;
                let cleaned = text.trim();
                if cleaned.is_empty() {
                    continue;
                }
                let orig_cs = time_mapper.map_centiseconds_to_original(segment.start_timestamp());
                let ts = format_centiseconds_hms(orig_cs);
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

fn init_whisper_context(
    path_str: &str,
    gpu_mode: GpuMode,
    plan: BackendPlan,
) -> Result<(WhisperContext, WhisperBackend)> {
    match plan {
        BackendPlan::MissingCompiledGpuBackend => Err(anyhow!(
            "WHISPER_USE_GPU=true, pero este binario fue compilado solo para CPU. Recompila con '--features cuda' o '--features vulkan'."
        )),
        BackendPlan::CpuOnly => {
            if gpu_mode == GpuMode::Auto {
                info!(
                    "Backend activo: CPU (binario compilado sin features GPU cuda/vulkan)"
                );
            } else {
                info!("Backend activo: CPU (forzado por WHISPER_USE_GPU=false)");
            }
            let mut params = WhisperContextParameters::default();
            params.use_gpu(false);
            let ctx = WhisperContext::new_with_params(path_str, params).with_context(|| {
                format!("Error cargando el modelo Whisper en CPU: '{path_str}'")
            })?;
            Ok((ctx, WhisperBackend::Cpu))
        }
        BackendPlan::RequireGpu(name) => {
            let mut params = WhisperContextParameters::default();
            params.use_gpu(true);
            let ctx = WhisperContext::new_with_params(path_str, params).with_context(|| {
                format!(
                    "No se pudo inicializar Whisper en GPU ({name}) con WHISPER_USE_GPU=true"
                )
            })?;
            info!(backend = name, "Backend activo: GPU");
            Ok((ctx, WhisperBackend::Gpu(name)))
        }
        BackendPlan::TryGpuWithCpuFallback(name) => {
            let mut gpu_params = WhisperContextParameters::default();
            gpu_params.use_gpu(true);
            match WhisperContext::new_with_params(path_str, gpu_params) {
                Ok(ctx) => {
                    info!(backend = name, "Backend activo: GPU (detección automática)");
                    Ok((ctx, WhisperBackend::Gpu(name)))
                }
                Err(err) => {
                    warn!(
                        backend = name,
                        error = %err,
                        "No se pudo inicializar GPU; haciendo fallback automático a CPU"
                    );
                    let mut cpu_params = WhisperContextParameters::default();
                    cpu_params.use_gpu(false);
                    let ctx = WhisperContext::new_with_params(path_str, cpu_params)
                        .with_context(|| {
                            format!("Error cargando el modelo Whisper en fallback CPU: '{path_str}'")
                        })?;
                    info!("Backend activo: CPU (fallback tras fallo de GPU)");
                    Ok((ctx, WhisperBackend::Cpu))
                }
            }
        }
    }
}

#[async_trait]
impl Transcriber for WhisperTranscriber {
    async fn transcribe(&self, pcm_16khz_mono: &[f32]) -> Result<TranscriptionResult> {
        self.transcribe_owned(pcm_16khz_mono.to_vec()).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gpu_mode_values() {
        assert_eq!(GpuMode::parse("auto").unwrap(), GpuMode::Auto);
        assert_eq!(GpuMode::parse("").unwrap(), GpuMode::Auto);
        assert_eq!(GpuMode::parse("true").unwrap(), GpuMode::ForceGpu);
        assert_eq!(GpuMode::parse("1").unwrap(), GpuMode::ForceGpu);
        assert_eq!(GpuMode::parse("false").unwrap(), GpuMode::ForceCpu);
        assert_eq!(GpuMode::parse("0").unwrap(), GpuMode::ForceCpu);
        assert!(GpuMode::parse("invalido").is_err());
    }

    #[test]
    fn resolves_backend_plan_for_all_combinations() {
        assert_eq!(
            resolve_backend_plan(GpuMode::Auto, None),
            BackendPlan::CpuOnly
        );
        assert_eq!(
            resolve_backend_plan(GpuMode::Auto, Some("CUDA")),
            BackendPlan::TryGpuWithCpuFallback("CUDA")
        );
        assert_eq!(
            resolve_backend_plan(GpuMode::ForceGpu, Some("Vulkan")),
            BackendPlan::RequireGpu("Vulkan")
        );
        assert_eq!(
            resolve_backend_plan(GpuMode::ForceGpu, None),
            BackendPlan::MissingCompiledGpuBackend
        );
        assert_eq!(
            resolve_backend_plan(GpuMode::ForceCpu, Some("CUDA")),
            BackendPlan::CpuOnly
        );
    }

    #[test]
    fn computes_half_cores_with_minimum_two() {
        assert_eq!(default_thread_count_from_cores(1), 2);
        assert_eq!(default_thread_count_from_cores(2), 2);
        assert_eq!(default_thread_count_from_cores(4), 2);
        assert_eq!(default_thread_count_from_cores(8), 4);
        assert_eq!(default_thread_count_from_cores(16), 8);
    }

    #[test]
    fn normalizes_whisper_language_defaulting_to_es() {
        assert_eq!(normalize_whisper_language(None), Some("es".to_string()));
        assert_eq!(normalize_whisper_language(Some("")), Some("es".to_string()));
        assert_eq!(normalize_whisper_language(Some("EN")), Some("en".to_string()));
        assert_eq!(normalize_whisper_language(Some("auto")), None);
    }
}
