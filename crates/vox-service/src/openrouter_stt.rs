use anyhow::{anyhow, Context, Result};
use hound::{SampleFormat, WavSpec, WavWriter};
use reqwest::multipart::{Form, Part};
use reqwest::{Client, StatusCode};
use serde::Deserialize;
use std::io::Cursor;
use std::path::Path;
use tracing::{info, warn};
use vox_core::dsp::TARGET_SAMPLE_RATE;
use vox_core::TranscriptionResult;

use crate::audio_file::load_wav_as_16khz_mono;
use crate::error::ServiceError;
use crate::llm_chain::parse_model_list;
use crate::silence::{
    compact_silence_with_time_map, format_centiseconds_hms, CompactedAudio, SilenceFilterConfig,
};

pub const OPENROUTER_STT_URL: &str = "https://openrouter.ai/api/v1/audio/transcriptions";
pub const DEFAULT_OPENROUTER_STT_MODELS: &[&str] = &["openai/whisper-large-v3-turbo"];

/// 8 minutos a 16 kHz mono 16-bit = ~15.36 MB (muy por debajo del límite multipart de 25 MB).
pub const DEFAULT_STT_CHUNK_SECONDS: usize = 480;

#[derive(Debug, Clone)]
pub struct OpenRouterSttConfig {
    pub api_key: String,
    pub models: Vec<String>,
    pub default_language: Option<String>,
    pub chunk_seconds: usize,
    pub silence_filter: SilenceFilterConfig,
    pub endpoint_url: String,
}

impl OpenRouterSttConfig {
    /// Construye la configuración desde variables de entorno si `OPENROUTER_API_KEY` es válida.
    pub fn from_env(default_language: Option<String>) -> Option<Self> {
        let key = std::env::var("OPENROUTER_API_KEY")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty() && !v.contains("your_openrouter_api_key"))?;

        let raw_models = std::env::var("OPENROUTER_STT_MODELS")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                std::env::var("OPENROUTER_STT_MODEL")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            });

        let models = parse_model_list(raw_models.as_deref(), DEFAULT_OPENROUTER_STT_MODELS);

        Some(Self {
            api_key: key,
            models,
            default_language,
            chunk_seconds: DEFAULT_STT_CHUNK_SECONDS,
            silence_filter: SilenceFilterConfig::from_env(),
            endpoint_url: OPENROUTER_STT_URL.to_string(),
        })
    }
}

/// Resultado enriquecido de transcripción con metadatos del proveedor y costo real/estimado.
#[derive(Debug, Clone)]
pub struct AudioTranscriptionOutput {
    pub result: TranscriptionResult,
    pub provider: String,
    pub cost_usd: f64,
}

/// Cliente para el endpoint STT dedicado de OpenRouter (`POST /api/v1/audio/transcriptions`).
///
/// Compacta silencios largos en memoria, divide audios extensos en bloques <= 15 MB (16 kHz mono WAV),
/// envía cada bloque con `response_format=verbose_json` y remapea todos los timestamps `[HH:MM:SS]`
/// al segundo exacto del archivo de audio original.
pub struct OpenRouterSttService {
    client: Client,
    config: OpenRouterSttConfig,
}

impl OpenRouterSttService {
    pub fn new(config: OpenRouterSttConfig) -> Self {
        Self {
            client: Client::new(),
            config,
        }
    }

    pub async fn transcribe_wav(
        &self,
        wav_path: &Path,
        language_override: Option<&str>,
    ) -> Result<AudioTranscriptionOutput, ServiceError> {
        if !wav_path.exists() {
            return Err(ServiceError::fatal(format!(
                "No se encontró el archivo de audio '{}'",
                wav_path.display()
            )));
        }

        let path_owned = wav_path.to_path_buf();
        let pcm = tokio::task::spawn_blocking(move || load_wav_as_16khz_mono(&path_owned))
            .await
            .map_err(|e| ServiceError::fatal(format!("Error leyendo audio WAV: {e}")))?
            .map_err(|e| ServiceError::fatal(format!("Error leyendo audio WAV: {e}")))?;

        if pcm.is_empty() {
            return Err(ServiceError::fatal(
                "El archivo de audio está vacío y no se puede transcribir",
            ));
        }

        let original_duration_s =
            (pcm.len() as f64 / TARGET_SAMPLE_RATE as f64).round().max(1.0) as i64;

        let silence_cfg = self.config.silence_filter;
        let compacted = tokio::task::spawn_blocking(move || {
            compact_silence_with_time_map(pcm, silence_cfg)
        })
        .await
        .map_err(|e| ServiceError::fatal(format!("Error filtrando silencios: {e}")))?;

        if compacted.samples.is_empty() {
            return Ok(AudioTranscriptionOutput {
                result: TranscriptionResult {
                    detected_lang: resolve_effective_lang(
                        language_override,
                        self.config.default_language.as_deref(),
                    )
                    .unwrap_or_else(|| "es".to_string()),
                    text: String::new(),
                    audio_duration_s: original_duration_s,
                },
                provider: format!(
                    "openrouter-stt:{}",
                    self.config
                        .models
                        .first()
                        .map(String::as_str)
                        .unwrap_or("openai/whisper-large-v3-turbo")
                ),
                cost_usd: 0.0,
            });
        }

        let removed_s = compacted.removed_seconds();
        if removed_s >= 1.0 {
            info!(
                removed_silence_s = format!("{removed_s:.1}"),
                "Silencios filtrados antes de enviar audio a OpenRouter STT (ahorra costo y preserva timestamps)"
            );
        }

        let effective_lang =
            resolve_effective_lang(language_override, self.config.default_language.as_deref());

        let chunk_samples = (self.config.chunk_seconds.max(60)) * TARGET_SAMPLE_RATE as usize;
        let total_chunks = compacted.samples.len().div_ceil(chunk_samples);

        info!(
            total_chunks,
            models = ?self.config.models,
            language = %effective_lang.as_deref().unwrap_or("auto"),
            "Enviando audio a OpenRouter STT (/api/v1/audio/transcriptions)"
        );

        let mut all_lines = Vec::new();
        let mut detected_lang: Option<String> = None;
        let mut active_provider = String::new();
        let mut total_cost_usd = 0.0_f64;

        for chunk_idx in 0..total_chunks {
            let start_sample = chunk_idx * chunk_samples;
            let end_sample = (start_sample + chunk_samples).min(compacted.samples.len());
            let chunk_slice = &compacted.samples[start_sample..end_sample];
            let chunk_offset_cs =
                ((start_sample as u64) * 100 / (TARGET_SAMPLE_RATE as u64)) as i64;
            let chunk_duration_s = chunk_slice.len() as f64 / TARGET_SAMPLE_RATE as f64;

            let wav_bytes = encode_pcm_16khz_to_wav_bytes(chunk_slice)
                .map_err(|e| ServiceError::fatal(format!("Error codificando bloque WAV: {e}")))?;

            let (model_used, parsed) = self
                .transcribe_chunk_with_fallback(
                    &wav_bytes,
                    chunk_idx + 1,
                    total_chunks,
                    effective_lang.as_deref(),
                )
                .await?;

            active_provider = format!("openrouter-stt:{model_used}");
            if detected_lang.is_none() {
                detected_lang = parsed
                    .language
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_lowercase);
            }
            if let Some(c) = parsed.cost_usd {
                total_cost_usd += c;
            } else {
                total_cost_usd += estimate_stt_cost_usd(&model_used, chunk_duration_s);
            }

            let lines = format_parsed_chunk_lines(&parsed, chunk_offset_cs, &compacted);
            all_lines.extend(lines);
        }

        Ok(AudioTranscriptionOutput {
            result: TranscriptionResult {
                detected_lang: detected_lang
                    .or(effective_lang)
                    .unwrap_or_else(|| "es".to_string()),
                text: all_lines.join("\n"),
                audio_duration_s: original_duration_s,
            },
            provider: active_provider,
            cost_usd: total_cost_usd,
        })
    }

    async fn transcribe_chunk_with_fallback(
        &self,
        wav_bytes: &[u8],
        chunk_num: usize,
        total_chunks: usize,
        language: Option<&str>,
    ) -> Result<(String, ParsedSttResponse), ServiceError> {
        let mut errors = Vec::new();
        let mut any_retryable = false;

        for model in &self.config.models {
            match self
                .send_single_request(model, wav_bytes, chunk_num, total_chunks, language)
                .await
            {
                Ok(parsed) => {
                    info!(
                        model,
                        chunk = chunk_num,
                        total_chunks,
                        segments = parsed.segments.len(),
                        "Bloque transcrito vía OpenRouter STT"
                    );
                    return Ok((model.clone(), parsed));
                }
                Err(err) => {
                    any_retryable |= err.is_retryable();
                    warn!(
                        model,
                        chunk = chunk_num,
                        error = %err,
                        "Fallo en modelo STT de OpenRouter; probando siguiente si existe"
                    );
                    errors.push(format!("{model}: {err}"));
                }
            }
        }

        let summary = errors.join(" | ");
        if any_retryable {
            Err(ServiceError::retryable(summary))
        } else {
            Err(ServiceError::fatal(summary))
        }
    }

    async fn send_single_request(
        &self,
        model: &str,
        wav_bytes: &[u8],
        chunk_num: usize,
        total_chunks: usize,
        language: Option<&str>,
    ) -> Result<ParsedSttResponse, ServiceError> {
        let filename = format!("chunk_{chunk_num}_of_{total_chunks}.wav");
        let file_part = Part::bytes(wav_bytes.to_vec())
            .file_name(filename)
            .mime_str("audio/wav")
            .map_err(|e| ServiceError::fatal(format!("MIME inválido: {e}")))?;

        let mut form = Form::new()
            .part("file", file_part)
            .text("model", model.to_string())
            .text("response_format", "verbose_json".to_string());

        if let Some(lang) = language {
            form = form.text("language", lang.to_string());
        }

        let response = self
            .client
            .post(&self.config.endpoint_url)
            .bearer_auth(&self.config.api_key)
            .header("HTTP-Referer", "https://github.com/vox-pipe/vox-pipe")
            .header("X-Title", "vox-pipe")
            .multipart(form)
            .send()
            .await
            .map_err(|e| ServiceError::retryable(format!("Error de red OpenRouter STT: {e}")))?;

        let status = response.status();
        let body = response
            .text()
            .await
            .map_err(|e| ServiceError::retryable(format!("Error leyendo respuesta STT: {e}")))?;

        if !status.is_success() {
            return Err(classify_stt_http_error(status, &body));
        }

        parse_stt_response(&body).map_err(|e| ServiceError::fatal(e.to_string()))
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RawSttSegment {
    #[serde(default)]
    start: f64,
    #[serde(default)]
    text: String,
}

#[derive(Debug, Clone, Deserialize)]
struct RawSttResponse {
    #[serde(default)]
    text: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    segments: Vec<RawSttSegment>,
    #[serde(default)]
    usage: Option<serde_json::Value>,
    #[serde(default)]
    cost: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedSttSegment {
    pub start_s: f64,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedSttResponse {
    pub text: String,
    pub language: Option<String>,
    pub segments: Vec<ParsedSttSegment>,
    pub cost_usd: Option<f64>,
}

pub fn parse_stt_response(body: &str) -> Result<ParsedSttResponse> {
    let raw: RawSttResponse = serde_json::from_str(body).with_context(|| {
        format!(
            "No se pudo parsear respuesta JSON de OpenRouter STT: {}",
            truncate_body(body)
        )
    })?;

    let cost_usd = raw.cost.or_else(|| {
        raw.usage
            .as_ref()
            .and_then(|u| u.get("cost").and_then(|v| v.as_f64()))
    });

    let segments = raw
        .segments
        .into_iter()
        .filter_map(|s| {
            let cleaned = s.text.trim().to_string();
            if cleaned.is_empty() {
                None
            } else {
                Some(ParsedSttSegment {
                    start_s: s.start.max(0.0),
                    text: cleaned,
                })
            }
        })
        .collect();

    Ok(ParsedSttResponse {
        text: raw.text.trim().to_string(),
        language: raw.language,
        segments,
        cost_usd,
    })
}

pub fn format_parsed_chunk_lines(
    parsed: &ParsedSttResponse,
    chunk_offset_cs: i64,
    compacted: &CompactedAudio,
) -> Vec<String> {
    if !parsed.segments.is_empty() {
        return parsed
            .segments
            .iter()
            .map(|seg| {
                let seg_cs = chunk_offset_cs + (seg.start_s * 100.0).round() as i64;
                let orig_cs = compacted.map_centiseconds_to_original(seg_cs);
                let ts = format_centiseconds_hms(orig_cs);
                format!("[{ts}] {}", seg.text)
            })
            .collect();
    }

    if parsed.text.is_empty() {
        return Vec::new();
    }

    let orig_cs = compacted.map_centiseconds_to_original(chunk_offset_cs);
    let ts = format_centiseconds_hms(orig_cs);
    vec![format!("[{ts}] {}", parsed.text)]
}

/// Codifica muestras PCM 16 kHz mono f32 en un archivo WAV 16-bit completo en memoria.
pub fn encode_pcm_16khz_to_wav_bytes(samples: &[f32]) -> Result<Vec<u8>> {
    let spec = WavSpec {
        channels: 1,
        sample_rate: TARGET_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut cursor = Cursor::new(Vec::with_capacity(samples.len() * 2 + 64));
    {
        let mut writer = WavWriter::new(&mut cursor, spec)
            .context("No se pudo crear WavWriter en memoria")?;
        for &sample in samples {
            let q = (sample.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
            writer.write_sample(q)?;
        }
        writer.finalize()?;
    }
    Ok(cursor.into_inner())
}

fn resolve_effective_lang(override_lang: Option<&str>, default_lang: Option<&str>) -> Option<String> {
    let raw = override_lang
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| default_lang.map(str::trim).filter(|s| !s.is_empty()));

    match raw.map(|s| s.to_ascii_lowercase()) {
        Some(ref l) if l == "auto" => None,
        other => other,
    }
}

fn classify_stt_http_error(status: StatusCode, body: &str) -> ServiceError {
    let detail = format!("HTTP {} en OpenRouter STT: {}", status.as_u16(), truncate_body(body));
    if status == StatusCode::TOO_MANY_REQUESTS
        || status == StatusCode::REQUEST_TIMEOUT
        || status.is_server_error()
    {
        ServiceError::retryable(detail)
    } else {
        ServiceError::fatal(detail)
    }
}

fn estimate_stt_cost_usd(model: &str, duration_s: f64) -> f64 {
    let hours = (duration_s.max(0.0)) / 3_600.0;
    let m = model.to_ascii_lowercase();
    let rate_per_hour = if m.contains("whisper-large-v3-turbo") {
        0.04
    } else if m.contains("whisper-large-v3") {
        0.111
    } else if m.contains("nova-3") {
        0.258
    } else if m.contains("gpt-4o-mini-transcribe") {
        0.18
    } else {
        0.10
    };
    hours * rate_per_hour
}

fn truncate_body(body: &str) -> String {
    let trimmed = body.trim();
    if trimmed.chars().count() <= 240 {
        trimmed.to_string()
    } else {
        format!("{}...", trimmed.chars().take(240).collect::<String>())
    }
}

/// Helper para validar el valor de `TRANSCRIBE_PROVIDER`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscribeProviderMode {
    /// Usa OpenRouter STT si hay `OPENROUTER_API_KEY`; si no, usa Whisper local.
    Auto,
    /// Usa únicamente OpenRouter STT (`/api/v1/audio/transcriptions`).
    OpenRouter,
    /// Usa únicamente Whisper local (`whisper.cpp`).
    Local,
}

impl Default for TranscribeProviderMode {
    fn default() -> Self {
        Self::Auto
    }
}

impl TranscribeProviderMode {
    pub fn from_use_openrouter(use_openrouter_stt: bool) -> Self {
        if use_openrouter_stt {
            Self::OpenRouter
        } else {
            Self::Local
        }
    }

    pub fn parse_bool_flag(raw: &str) -> Result<bool> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => Ok(true),
            "false" | "0" | "no" | "off" | "" => Ok(false),
            other => Err(anyhow!(
                "Valor booleano inválido para USE_OPENROUTER_STT: '{other}' (usa true o false)"
            )),
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "openrouter" | "cloud" | "stt" => Ok(Self::OpenRouter),
            "local" | "whisper" => Ok(Self::Local),
            other => Err(anyhow!(
                "Valor inválido para TRANSCRIBE_PROVIDER: '{other}' (usa auto, openrouter o local)"
            )),
        }
    }

    pub fn from_env() -> Self {
        if let Ok(raw) = std::env::var("USE_OPENROUTER_STT") {
            if let Ok(enabled) = Self::parse_bool_flag(&raw) {
                return Self::from_use_openrouter(enabled);
            }
        }
        match std::env::var("TRANSCRIBE_PROVIDER") {
            Ok(raw) => Self::parse(&raw).unwrap_or(Self::Local),
            Err(_) => Self::Local,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::silence::TimeMapSegment;

    #[test]
    fn encodes_valid_16khz_mono_wav_in_memory() -> Result<()> {
        let pcm = vec![0.25_f32; 16_000];
        let bytes = encode_pcm_16khz_to_wav_bytes(&pcm)?;
        assert!(bytes.starts_with(b"RIFF"));
        assert!(bytes.len() > 32_000);
        Ok(())
    }

    #[test]
    fn parses_verbose_json_segments_and_remaps_timestamps_with_chunk_offset() -> Result<()> {
        let json = r#"{
            "text": "Hola mundo. Segundo segmento.",
            "language": "spanish",
            "segments": [
                { "start": 0.5, "end": 2.0, "text": " Hola mundo. " },
                { "start": 10.0, "end": 12.5, "text": "Segundo segmento." }
            ],
            "usage": { "cost": 0.0012 }
        }"#;

        let parsed = parse_stt_response(json)?;
        assert_eq!(parsed.segments.len(), 2);
        assert_eq!(parsed.cost_usd, Some(0.0012));

        // Supongamos bloque 2 empezando en t=60s compactado, que corresponde a t=120s original
        let compacted = CompactedAudio {
            samples: Vec::new(),
            original_len_samples: 200 * TARGET_SAMPLE_RATE as usize,
            segments: vec![TimeMapSegment {
                compacted_start_sample: 60 * TARGET_SAMPLE_RATE as usize,
                original_start_sample: 120 * TARGET_SAMPLE_RATE as usize,
                len_samples: 60 * TARGET_SAMPLE_RATE as usize,
            }],
        };

        let lines = format_parsed_chunk_lines(&parsed, 6_000, &compacted);
        assert_eq!(lines[0], "[00:02:00] Hola mundo.");
        assert_eq!(lines[1], "[00:02:10] Segundo segmento.");
        Ok(())
    }

    #[test]
    fn parses_transcribe_provider_modes_and_bool_flag() {
        assert_eq!(
            TranscribeProviderMode::from_use_openrouter(true),
            TranscribeProviderMode::OpenRouter
        );
        assert_eq!(
            TranscribeProviderMode::from_use_openrouter(false),
            TranscribeProviderMode::Local
        );
        assert!(TranscribeProviderMode::parse_bool_flag("true").unwrap());
        assert!(TranscribeProviderMode::parse_bool_flag("1").unwrap());
        assert!(!TranscribeProviderMode::parse_bool_flag("false").unwrap());
        assert!(!TranscribeProviderMode::parse_bool_flag("0").unwrap());
        assert!(TranscribeProviderMode::parse_bool_flag("quizas").is_err());

        assert_eq!(
            TranscribeProviderMode::parse("openrouter").unwrap(),
            TranscribeProviderMode::OpenRouter
        );
        assert_eq!(
            TranscribeProviderMode::parse("local").unwrap(),
            TranscribeProviderMode::Local
        );
        assert_eq!(
            TranscribeProviderMode::parse("auto").unwrap(),
            TranscribeProviderMode::Auto
        );
        assert!(TranscribeProviderMode::parse("otro").is_err());
    }
}
