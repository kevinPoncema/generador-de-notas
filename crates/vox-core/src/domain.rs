use anyhow::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

use crate::profile::Profile;

/// Fuente de verdad inmutable producida por el motor de transcripción (whisper.cpp).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Transcript {
    pub id: i64,
    pub title: String,
    pub context: Option<String>,
    pub source_app: String,
    pub profile: String,
    pub detected_lang: String,
    pub raw_text: String,
    pub audio_duration_s: i64,
    pub created_at: String,
}

/// Datos requeridos para registrar una nueva transcripción.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewTranscript {
    pub title: String,
    pub context: Option<String>,
    pub source_app: String,
    pub profile: String,
    pub detected_lang: String,
    pub raw_text: String,
    pub audio_duration_s: i64,
}

/// Tipos de trabajos soportados en la cola de procesamiento.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum JobType {
    Translate,
    SynthesizeMd,
}

impl JobType {
    pub fn as_str(&self) -> &'static str {
        match self {
            JobType::Translate => "TRANSLATE",
            JobType::SynthesizeMd => "SYNTHESIZE_MD",
        }
    }
}

impl fmt::Display for JobType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for JobType {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "TRANSLATE" => Ok(JobType::Translate),
            "SYNTHESIZE_MD" => Ok(JobType::SynthesizeMd),
            other => Err(anyhow::anyhow!("Tipo de job desconocido: {other}")),
        }
    }
}

/// Estados del ciclo de vida de un job en la cola SQLite.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum JobStatus {
    Pending,
    Processing,
    Done,
    Failed,
}

impl JobStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            JobStatus::Pending => "PENDING",
            JobStatus::Processing => "PROCESSING",
            JobStatus::Done => "DONE",
            JobStatus::Failed => "FAILED",
        }
    }
}

impl fmt::Display for JobStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for JobStatus {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "PENDING" => Ok(JobStatus::Pending),
            "PROCESSING" => Ok(JobStatus::Processing),
            "DONE" => Ok(JobStatus::Done),
            "FAILED" => Ok(JobStatus::Failed),
            other => Err(anyhow::anyhow!("Estado de job desconocido: {other}")),
        }
    }
}

/// Trabajo encolado sobre una transcripción.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Job {
    pub id: i64,
    pub transcript_id: i64,
    pub job_type: JobType,
    pub target_lang: Option<String>,
    pub input_text: String,
    pub status: JobStatus,
    pub attempts: i64,
    pub error_log: Option<String>,
    pub created_at: String,
    pub finished_at: Option<String>,
}

/// Datos para encolar un nuevo trabajo.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewJob {
    pub transcript_id: i64,
    pub job_type: JobType,
    pub target_lang: Option<String>,
    pub input_text: String,
}

/// Registro de telemetría de costos, tokens y artefactos generados.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Metric {
    pub id: i64,
    pub job_id: i64,
    pub provider: String,
    pub tokens_in: i64,
    pub tokens_out: i64,
    pub cost_usd: f64,
    pub output_path: Option<String>,
    pub created_at: String,
}

/// Datos para insertar una métrica de telemetría.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewMetric {
    pub job_id: i64,
    pub provider: String,
    pub tokens_in: i64,
    pub tokens_out: i64,
    pub cost_usd: f64,
    pub output_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProviderStat {
    pub provider: String,
    pub calls: i64,
    pub tokens_in: i64,
    pub tokens_out: i64,
    pub cost_usd: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProfileStat {
    pub profile: String,
    pub transcripts_count: i64,
    pub total_audio_s: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DashboardStats {
    pub total_transcripts: i64,
    pub total_audio_duration_s: i64,
    pub jobs_pending: i64,
    pub jobs_processing: i64,
    pub jobs_done: i64,
    pub jobs_failed: i64,
    pub total_tokens_in: i64,
    pub total_tokens_out: i64,
    pub total_cost_usd: f64,
    pub by_provider: Vec<ProviderStat>,
    pub by_profile: Vec<ProfileStat>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct JobSummary {
    pub id: i64,
    pub transcript_id: i64,
    pub transcript_title: String,
    pub profile: String,
    pub context: Option<String>,
    pub job_type: String,
    pub status: String,
    pub attempts: i64,
    pub error_log: Option<String>,
    pub provider: Option<String>,
    pub output_path: Option<String>,
    pub created_at: String,
    pub finished_at: Option<String>,
}

/// Fragmento de audio PCM en formato f32.
#[derive(Debug, Clone)]
pub struct AudioChunk {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

/// Resultado de una transcripción local.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptionResult {
    pub detected_lang: String,
    pub text: String,
    pub audio_duration_s: i64,
}

/// Solicitud de síntesis de nota Markdown hacia un proveedor LLM.
#[derive(Debug, Clone)]
pub struct SynthesisRequest {
    pub transcript: String,
    pub profile: Profile,
    pub related_notes: Vec<String>,
}

/// Resultado de la síntesis generada por el LLM.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynthesisResult {
    pub provider: String,
    pub markdown: String,
    pub tokens_in: i64,
    pub tokens_out: i64,
    pub cost_usd: f64,
}

/// Captura de audio dependiente del sistema operativo (PulseAudio / WASAPI).
pub trait AudioCapturer: Send {
    fn source_name(&self) -> &str;
    fn read_chunk(&mut self) -> Result<Option<AudioChunk>>;
}

impl AudioCapturer for Box<dyn AudioCapturer> {
    fn source_name(&self) -> &str {
        (**self).source_name()
    }

    fn read_chunk(&mut self) -> Result<Option<AudioChunk>> {
        (**self).read_chunk()
    }
}

/// Motor de transcripción de audio 16kHz Mono a texto con timestamps.
#[async_trait]
pub trait Transcriber: Send + Sync {
    async fn transcribe(&self, pcm_16khz_mono: &[f32]) -> Result<TranscriptionResult>;
}

/// Adaptador para traducir texto entre idiomas (modelo local u otro backend).
#[async_trait]
pub trait Translator: Send + Sync {
    async fn translate(
        &self,
        text: &str,
        source_lang: &str,
        target_lang: &str,
    ) -> Result<String>;
}

/// Generador de notas estructuradas en Markdown a partir de transcripciones.
#[async_trait]
pub trait Synthesizer: Send + Sync {
    async fn synthesize(&self, request: &SynthesisRequest) -> Result<SynthesisResult>;
}
