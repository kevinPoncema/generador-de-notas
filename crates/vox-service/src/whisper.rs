use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use std::path::PathBuf;
use std::sync::{Arc, Once};
use tracing::{info, warn};
use vox_core::domain::{Transcriber, TranscriptionResult};
use vox_core::dsp::{is_silence, TARGET_SAMPLE_RATE};
use whisper_rs::{
    get_lang_str, install_logging_hooks, FullParams, SamplingStrategy, WhisperContext,
    WhisperContextParameters,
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

/// Configuración del filtro de silencios previo a Whisper (en memoria, sin modificar el WAV).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SilenceFilterConfig {
    pub enabled: bool,
    pub rms_threshold: f32,
    pub frame_ms: usize,
    pub pre_roll_frames: usize,
    pub post_roll_frames: usize,
}

impl Default for SilenceFilterConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            rms_threshold: 0.008,
            frame_ms: 100,
            pre_roll_frames: 3,
            post_roll_frames: 6,
        }
    }
}

impl SilenceFilterConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(raw) = std::env::var("WHISPER_FILTER_SILENCE") {
            let v = raw.trim().to_ascii_lowercase();
            if matches!(v.as_str(), "false" | "0" | "no" | "off") {
                cfg.enabled = false;
            }
        }
        cfg
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeMapSegment {
    pub compacted_start_sample: usize,
    pub original_start_sample: usize,
    pub len_samples: usize,
}

/// Resultado de compactar silencios largos preservando el mapeo exacto al reloj del audio original.
#[derive(Debug, Clone)]
pub struct CompactedAudio {
    pub samples: Vec<f32>,
    pub original_len_samples: usize,
    pub segments: Vec<TimeMapSegment>,
}

impl CompactedAudio {
    pub fn removed_seconds(&self) -> f64 {
        let removed = self.original_len_samples.saturating_sub(self.samples.len());
        removed as f64 / TARGET_SAMPLE_RATE as f64
    }

    /// Remapea un timestamp en centisegundos del audio compactado al timestamp real del WAV original.
    pub fn map_centiseconds_to_original(&self, compacted_cs: i64) -> i64 {
        if self.segments.is_empty() {
            return compacted_cs.max(0);
        }
        let target_sample = ((compacted_cs.max(0) as u64) * (TARGET_SAMPLE_RATE as u64) / 100) as usize;

        let idx = match self
            .segments
            .binary_search_by_key(&target_sample, |s| s.compacted_start_sample)
        {
            Ok(exact) => exact,
            Err(0) => 0,
            Err(pos) => pos - 1,
        };

        let seg = self.segments[idx];
        let offset = target_sample
            .saturating_sub(seg.compacted_start_sample)
            .min(seg.len_samples);
        let original_sample = seg.original_start_sample + offset;
        ((original_sample as u64) * 100 / (TARGET_SAMPLE_RATE as u64)) as i64
    }
}

/// Elimina silencios prolongados en memoria antes de Whisper y construye un mapa de offsets
/// para que todos los timestamps `[HH:MM:SS]` sigan coincidiendo con el audio WAV original.
pub fn compact_silence_with_time_map(
    samples: Vec<f32>,
    config: SilenceFilterConfig,
) -> CompactedAudio {
    let original_len = samples.len();
    if !config.enabled || original_len == 0 {
        return CompactedAudio {
            samples,
            original_len_samples: original_len,
            segments: vec![TimeMapSegment {
                compacted_start_sample: 0,
                original_start_sample: 0,
                len_samples: original_len,
            }],
        };
    }

    let frame_samples = ((TARGET_SAMPLE_RATE as usize) * config.frame_ms.max(20) / 1_000).max(1);
    let num_frames = original_len.div_ceil(frame_samples);
    let mut voice_frames = vec![false; num_frames];

    for (i, chunk) in samples.chunks(frame_samples).enumerate() {
        if !is_silence(chunk, config.rms_threshold) {
            voice_frames[i] = true;
        }
    }

    let mut keep_frames = vec![false; num_frames];
    for (i, &is_voice) in voice_frames.iter().enumerate() {
        if is_voice {
            let start = i.saturating_sub(config.pre_roll_frames);
            let end = (i + config.post_roll_frames + 1).min(num_frames);
            for slot in &mut keep_frames[start..end] {
                *slot = true;
            }
        }
    }

    if keep_frames.iter().all(|&k| k) {
        return CompactedAudio {
            samples,
            original_len_samples: original_len,
            segments: vec![TimeMapSegment {
                compacted_start_sample: 0,
                original_start_sample: 0,
                len_samples: original_len,
            }],
        };
    }

    if keep_frames.iter().all(|&k| !k) {
        return CompactedAudio {
            samples: Vec::new(),
            original_len_samples: original_len,
            segments: Vec::new(),
        };
    }

    let kept_frames_count = keep_frames.iter().filter(|&&k| k).count();
    let mut compacted = Vec::with_capacity((kept_frames_count * frame_samples).min(original_len));
    let mut segments = Vec::new();

    let mut frame_idx = 0usize;
    while frame_idx < num_frames {
        if !keep_frames[frame_idx] {
            frame_idx += 1;
            continue;
        }
        let run_start_frame = frame_idx;
        while frame_idx < num_frames && keep_frames[frame_idx] {
            frame_idx += 1;
        }
        let orig_start = run_start_frame * frame_samples;
        let orig_end = (frame_idx * frame_samples).min(original_len);
        let len = orig_end - orig_start;
        let compacted_start = compacted.len();
        compacted.extend_from_slice(&samples[orig_start..orig_end]);
        segments.push(TimeMapSegment {
            compacted_start_sample: compacted_start,
            original_start_sample: orig_start,
            len_samples: len,
        });
    }

    drop(samples);

    CompactedAudio {
        samples: compacted,
        original_len_samples: original_len,
        segments,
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

    #[test]
    fn compacts_long_silence_and_remaps_timestamps_back_to_original_audio() {
        let sr = TARGET_SAMPLE_RATE as usize;
        // 2s voz + 10s silencio + 2s voz = 14s total (segundo bloque empieza en 12.0s)
        let mut pcm = Vec::with_capacity(14 * sr);
        pcm.extend(std::iter::repeat_n(0.3_f32, 2 * sr));
        pcm.extend(std::iter::repeat_n(0.0_f32, 10 * sr));
        pcm.extend(std::iter::repeat_n(0.3_f32, 2 * sr));

        let compacted = compact_silence_with_time_map(
            pcm,
            SilenceFilterConfig {
                enabled: true,
                rms_threshold: 0.01,
                frame_ms: 100,
                pre_roll_frames: 2,
                post_roll_frames: 2,
            },
        );

        assert_eq!(compacted.segments.len(), 2);
        // Debe haber eliminado ~9.6s de silencio
        assert!(compacted.removed_seconds() > 9.0);

        // El primer segundo sigue mapeando a ~1.0s (100 cs)
        assert_eq!(compacted.map_centiseconds_to_original(100), 100);

        // El inicio del segundo bloque compactado (tras 2.2s = 220 cs) debe mapear al pre-roll en 11.8s (1180 cs)
        let second_start_cs =
            (compacted.segments[1].compacted_start_sample as i64 * 100) / sr as i64;
        let mapped_second_start = compacted.map_centiseconds_to_original(second_start_cs);
        assert_eq!(mapped_second_start, 1180);

        // 0.2s después del pre-roll (inicio real de voz en 12.0s) debe mapear exactamente a 1200 cs (00:00:12)
        assert_eq!(
            compacted.map_centiseconds_to_original(second_start_cs + 20),
            1200
        );
    }
}
