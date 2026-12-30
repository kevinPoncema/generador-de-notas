use anyhow::{anyhow, Result};
use async_trait::async_trait;
use std::path::{Path, PathBuf};
use tracing::{error, info, warn};
use vox_core::{
    Job, JobType, NewJob, NewMetric, NewNoteArtifact, NewTranscript, Recording,
    TranscribeJobOptions, Transcript, Translator,
};
use vox_rag::RagService;
use vox_service::{
    AudioTranscriptionOutput, HybridTranscriptionService, LazyWhisperService, LlmSynthesizer,
    NoteSynthesisService, NoteWriter, ServiceError, SynthesizeNoteInput, SynthesizedNoteOutput,
    WriteMode, WrittenNote,
};

use crate::repository::WorkerRepository;

#[derive(Debug, Clone)]
pub struct WorkerConfig {
    pub max_attempts: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobExecutionOutcome {
    Idle,
    Transcribed {
        job_id: i64,
        recording_id: i64,
        transcript_id: i64,
        chained_job_id: Option<i64>,
    },
    Translated {
        job_id: i64,
        next_job_id: i64,
    },
    Synthesized {
        job_id: i64,
        provider: String,
        written_notes: Vec<WrittenNote>,
    },
    Requeued {
        job_id: i64,
        attempt: i64,
        reason: String,
    },
    Failed {
        job_id: i64,
        reason: String,
    },
}

/// Puerto desacoplado de transcripción usado por la cola del worker.
#[async_trait]
pub trait AudioTranscriptionPipeline: Send + Sync {
    async fn transcribe_wav(
        &self,
        wav_path: &Path,
        language_override: Option<&str>,
    ) -> Result<AudioTranscriptionOutput, ServiceError>;
}

#[async_trait]
impl AudioTranscriptionPipeline for LazyWhisperService {
    async fn transcribe_wav(
        &self,
        wav_path: &Path,
        language_override: Option<&str>,
    ) -> Result<AudioTranscriptionOutput, ServiceError> {
        let result = LazyWhisperService::transcribe_wav(self, wav_path, language_override).await?;
        Ok(AudioTranscriptionOutput {
            result,
            provider: "whisper-local".to_string(),
            cost_usd: 0.0,
        })
    }
}

#[async_trait]
impl AudioTranscriptionPipeline for HybridTranscriptionService {
    async fn transcribe_wav(
        &self,
        wav_path: &Path,
        language_override: Option<&str>,
    ) -> Result<AudioTranscriptionOutput, ServiceError> {
        HybridTranscriptionService::transcribe_wav(self, wav_path, language_override).await
    }
}

/// Puerto desacoplado de traducción y síntesis de notas usado por la cola del worker.
#[async_trait]
pub trait NotePipeline: Send + Sync {
    async fn translate(
        &self,
        text: &str,
        source_lang: &str,
        target_lang: &str,
    ) -> Result<String, ServiceError>;

    async fn synthesize_notes(
        &self,
        input: SynthesizeNoteInput<'_>,
    ) -> Result<SynthesizedNoteOutput, ServiceError>;
}

#[async_trait]
impl<G, Tr, L, W> NotePipeline for NoteSynthesisService<G, Tr, L, W>
where
    G: RagService + Sync,
    Tr: Translator,
    L: LlmSynthesizer,
    W: NoteWriter + Sync,
{
    async fn translate(
        &self,
        text: &str,
        source_lang: &str,
        target_lang: &str,
    ) -> Result<String, ServiceError> {
        NoteSynthesisService::translate(self, text, source_lang, target_lang).await
    }

    async fn synthesize_notes(
        &self,
        input: SynthesizeNoteInput<'_>,
    ) -> Result<SynthesizedNoteOutput, ServiceError> {
        NoteSynthesisService::synthesize_notes(self, input).await
    }
}

/// Consumidor delgado de la cola SQLite.
///
/// Toda la lógica de negocio vive en `vox-service`.
pub struct WorkerOrchestrator<R, A, N> {
    repository: R,
    transcription_service: A,
    note_service: N,
    config: WorkerConfig,
}

impl<R, A, N> WorkerOrchestrator<R, A, N>
where
    R: WorkerRepository,
    A: AudioTranscriptionPipeline,
    N: NotePipeline,
{
    pub fn new(
        repository: R,
        transcription_service: A,
        note_service: N,
        config: WorkerConfig,
    ) -> Self {
        Self {
            repository,
            transcription_service,
            note_service,
            config,
        }
    }

    pub fn recover_on_startup(&self) -> Result<usize> {
        let recovered = self.repository.recover_stuck_jobs()?;
        if recovered > 0 {
            warn!(recovered, "Jobs atascados en PROCESSING devueltos a PENDING");
        }
        Ok(recovered)
    }

    pub async fn process_next_job(&self) -> Result<JobExecutionOutcome> {
        let Some(job) = self.repository.claim_next_job()? else {
            return Ok(JobExecutionOutcome::Idle);
        };

        info!(
            job_id = job.id,
            recording_id = ?job.recording_id,
            transcript_id = ?job.transcript_id,
            job_type = %job.job_type,
            attempt = job.attempts,
            "Job reclamado de la cola"
        );

        match self.dispatch_job(&job).await {
            Ok(outcome) => Ok(outcome),
            Err(failure) => self.handle_job_failure(&job, failure),
        }
    }

    async fn dispatch_job(&self, job: &Job) -> Result<JobExecutionOutcome, ServiceError> {
        match job.job_type {
            JobType::Transcribe => self.execute_transcribe_job(job).await,
            JobType::Translate => self.execute_translate_job(job).await,
            JobType::SynthesizeMd => self.execute_synthesize_job(job).await,
        }
    }

    async fn execute_transcribe_job(&self, job: &Job) -> Result<JobExecutionOutcome, ServiceError> {
        let recording_id = job.recording_id.ok_or_else(|| {
            ServiceError::fatal(format!(
                "El job TRANSCRIBE #{} no tiene recording_id asociado",
                job.id
            ))
        })?;

        let recording = self.load_recording(recording_id)?;
        let options = parse_transcribe_options(&job.input_text, job.target_lang.as_deref());

        let output = self
            .transcription_service
            .transcribe_wav(Path::new(&recording.audio_path), options.language.as_deref())
            .await?;
        let result = output.result;

        if result.text.trim().is_empty() {
            return Err(ServiceError::fatal(
                "El motor de transcripción no detectó voz inteligible en la grabación",
            ));
        }

        let effective_profile = options
            .profile
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&recording.profile)
            .to_string();
        let effective_context = options
            .context
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .or_else(|| recording.context.clone());

        let transcript_id = self
            .repository
            .insert_transcript(&NewTranscript {
                recording_id: Some(recording.id),
                title: recording.title.clone(),
                context: effective_context,
                source_app: recording.source_app.clone(),
                profile: effective_profile,
                detected_lang: result.detected_lang,
                raw_text: result.text.clone(),
                audio_duration_s: if result.audio_duration_s > 0 {
                    result.audio_duration_s
                } else {
                    recording.duration_s
                },
            })
            .map_err(|e| ServiceError::retryable(e.to_string()))?;

        let chained_job_id = if options.auto_note {
            let (next_type, next_lang) = match options.translate_to.as_deref() {
                Some(lang) if !lang.trim().is_empty() => {
                    (JobType::Translate, Some(lang.trim().to_string()))
                }
                _ => (JobType::SynthesizeMd, None),
            };
            Some(
                self.repository
                    .enqueue_job(&NewJob {
                        recording_id: Some(recording.id),
                        transcript_id: Some(transcript_id),
                        job_type: next_type,
                        target_lang: next_lang,
                        input_text: result.text,
                    })
                    .map_err(|e| ServiceError::retryable(e.to_string()))?,
            )
        } else {
            None
        };

        self.repository
            .mark_job_done(job.id)
            .map_err(|e| ServiceError::retryable(e.to_string()))?;
        self.repository
            .insert_metric(&NewMetric {
                job_id: job.id,
                provider: output.provider.clone(),
                tokens_in: 0,
                tokens_out: 0,
                cost_usd: output.cost_usd,
                output_path: Some(recording.audio_path),
            })
            .map_err(|e| ServiceError::retryable(e.to_string()))?;

        info!(
            job_id = job.id,
            recording_id,
            transcript_id,
            provider = %output.provider,
            cost_usd = output.cost_usd,
            chained_job_id = ?chained_job_id,
            "Transcripción completada desde la cola"
        );

        Ok(JobExecutionOutcome::Transcribed {
            job_id: job.id,
            recording_id,
            transcript_id,
            chained_job_id,
        })
    }

    async fn execute_translate_job(&self, job: &Job) -> Result<JobExecutionOutcome, ServiceError> {
        let transcript_id = job.transcript_id.ok_or_else(|| {
            ServiceError::fatal(format!(
                "El job TRANSLATE #{} no tiene transcript_id asociado",
                job.id
            ))
        })?;
        let transcript = self.load_transcript(transcript_id)?;
        let target_lang = job.target_lang.as_deref().unwrap_or("es");

        let translated = self
            .note_service
            .translate(&job.input_text, &transcript.detected_lang, target_lang)
            .await?;

        let next_job_id = self
            .repository
            .enqueue_job(&NewJob {
                recording_id: job.recording_id.or(transcript.recording_id),
                transcript_id: Some(transcript.id),
                job_type: JobType::SynthesizeMd,
                target_lang: None,
                input_text: translated,
            })
            .map_err(|e| ServiceError::retryable(e.to_string()))?;

        self.repository
            .mark_job_done(job.id)
            .map_err(|e| ServiceError::retryable(e.to_string()))?;
        self.repository
            .insert_metric(&NewMetric {
                job_id: job.id,
                provider: "local-translator".to_string(),
                tokens_in: 0,
                tokens_out: 0,
                cost_usd: 0.0,
                output_path: None,
            })
            .map_err(|e| ServiceError::retryable(e.to_string()))?;

        info!(
            job_id = job.id,
            next_job_id,
            "Traducción completada y job SYNTHESIZE_MD encadenado"
        );

        Ok(JobExecutionOutcome::Translated {
            job_id: job.id,
            next_job_id,
        })
    }

    async fn execute_synthesize_job(&self, job: &Job) -> Result<JobExecutionOutcome, ServiceError> {
        let transcript_id = job.transcript_id.ok_or_else(|| {
            ServiceError::fatal(format!(
                "El job SYNTHESIZE_MD #{} no tiene transcript_id asociado",
                job.id
            ))
        })?;
        let transcript = self.load_transcript(transcript_id)?;

        let (profile_override, context_override) =
            parse_synthesize_overrides(job.target_lang.as_deref());

        let synthesis = self
            .note_service
            .synthesize_notes(SynthesizeNoteInput {
                transcript: &transcript,
                input_text: &job.input_text,
                profile_override: profile_override.as_deref(),
                context_override: context_override.as_deref(),
            })
            .await?;

        self.record_synthesis_completion(job, &transcript, &synthesis)
            .map_err(|e| ServiceError::retryable(e.to_string()))?;

        Ok(JobExecutionOutcome::Synthesized {
            job_id: job.id,
            provider: synthesis.provider,
            written_notes: synthesis.written_notes,
        })
    }

    fn load_recording(&self, recording_id: i64) -> Result<Recording, ServiceError> {
        self.repository
            .get_recording(recording_id)
            .map_err(|e| ServiceError::retryable(e.to_string()))?
            .ok_or_else(|| {
                ServiceError::fatal(format!("No existe la grabación #{recording_id}"))
            })
    }

    fn load_transcript(&self, transcript_id: i64) -> Result<Transcript, ServiceError> {
        self.repository
            .get_transcript(transcript_id)
            .map_err(|e| ServiceError::retryable(e.to_string()))?
            .ok_or_else(|| {
                ServiceError::fatal(format!("No existe la transcripción #{transcript_id}"))
            })
    }

    fn record_synthesis_completion(
        &self,
        job: &Job,
        transcript: &Transcript,
        synthesis: &SynthesizedNoteOutput,
    ) -> Result<()> {
        let recording_id = job.recording_id.or(transcript.recording_id);
        for note in &synthesis.written_notes {
            let mode = match note.mode {
                WriteMode::Created => "created",
                WriteMode::Appended => "appended",
            };
            self.repository.insert_note(&NewNoteArtifact {
                recording_id,
                transcript_id: Some(transcript.id),
                title: note.title.clone(),
                file_path: note.path.display().to_string(),
                provider: synthesis.provider.clone(),
                write_mode: mode.to_string(),
            })?;
        }

        let output_paths = synthesis
            .written_notes
            .iter()
            .map(|n| n.path.display().to_string())
            .collect::<Vec<_>>()
            .join(";");

        self.repository.mark_job_done(job.id)?;
        self.repository.insert_metric(&NewMetric {
            job_id: job.id,
            provider: synthesis.provider.clone(),
            tokens_in: synthesis.tokens_in,
            tokens_out: synthesis.tokens_out,
            cost_usd: synthesis.cost_usd,
            output_path: if output_paths.is_empty() {
                None
            } else {
                Some(output_paths)
            },
        })?;
        Ok(())
    }

    fn handle_job_failure(
        &self,
        job: &Job,
        failure: ServiceError,
    ) -> Result<JobExecutionOutcome> {
        match failure {
            ServiceError::Retryable(reason) if job.attempts < self.config.max_attempts => {
                warn!(
                    job_id = job.id,
                    attempt = job.attempts,
                    max_attempts = self.config.max_attempts,
                    reason = %reason,
                    "Error reintentable; devolviendo job a PENDING"
                );
                self.repository.requeue_job_with_error(job.id, &reason)?;
                Ok(JobExecutionOutcome::Requeued {
                    job_id: job.id,
                    attempt: job.attempts,
                    reason,
                })
            }
            ServiceError::Retryable(reason) | ServiceError::Fatal(reason) => {
                error!(job_id = job.id, reason = %reason, "Job marcado como FAILED");
                self.repository.mark_job_failed(job.id, &reason)?;
                Ok(JobExecutionOutcome::Failed {
                    job_id: job.id,
                    reason,
                })
            }
        }
    }
}

fn parse_transcribe_options(input_text: &str, target_lang: Option<&str>) -> TranscribeJobOptions {
    let mut opts = if input_text.trim().starts_with('{') {
        serde_json::from_str::<TranscribeJobOptions>(input_text).unwrap_or_default()
    } else {
        TranscribeJobOptions::default()
    };
    if opts.language.is_none() {
        opts.language = target_lang
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
    }
    opts
}

fn parse_synthesize_overrides(target_lang: Option<&str>) -> (Option<String>, Option<String>) {
    let Some(raw) = target_lang.map(str::trim).filter(|s| s.starts_with('{')) else {
        return (None, None);
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(raw) else {
        return (None, None);
    };
    let profile = value
        .get("profile")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let context = value
        .get("context")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    (profile, context)
}

pub fn ensure_profiles_dir_exists(dir: &PathBuf) -> Result<()> {
    if !dir.is_dir() {
        return Err(anyhow!(
            "El directorio de perfiles no existe: {}",
            dir.display()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::{Arc, Mutex};
    use std::time::{SystemTime, UNIX_EPOCH};
    use vox_core::{Database, NewRecording, SynthesisResult};
    use vox_rag::{LocalVaultRag, RagConfig, RagQuery, VaultContext};
    use vox_service::{LlmError, LocalTranslator, ObsidianNoteWriter, SynthesisPrompt};

    use crate::repository::SqliteWorkerRepository;

    struct FakeAudioPipeline {
        response: Result<vox_core::TranscriptionResult, ServiceError>,
    }

    #[async_trait]
    impl AudioTranscriptionPipeline for FakeAudioPipeline {
        async fn transcribe_wav(
            &self,
            _wav_path: &Path,
            _language_override: Option<&str>,
        ) -> Result<AudioTranscriptionOutput, ServiceError> {
            self.response.clone().map(|r| AudioTranscriptionOutput {
                result: vox_core::TranscriptionResult {
                    detected_lang: r.detected_lang,
                    text: r.text,
                    audio_duration_s: r.audio_duration_s,
                },
                provider: "fake-stt".to_string(),
                cost_usd: 0.001,
            })
        }
    }

    struct FakeSynthesizer {
        response: Result<SynthesisResult, LlmError>,
        captured_prompts: Arc<Mutex<Vec<SynthesisPrompt>>>,
    }

    impl FakeSynthesizer {
        fn ok(provider: &str, markdown: &str) -> (Self, Arc<Mutex<Vec<SynthesisPrompt>>>) {
            let captured = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    response: Ok(SynthesisResult {
                        provider: provider.to_string(),
                        markdown: markdown.to_string(),
                        tokens_in: 500,
                        tokens_out: 250,
                        cost_usd: 0.0,
                    }),
                    captured_prompts: Arc::clone(&captured),
                },
                captured,
            )
        }

        fn err(err: LlmError) -> (Self, Arc<Mutex<Vec<SynthesisPrompt>>>) {
            let captured = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    response: Err(err),
                    captured_prompts: Arc::clone(&captured),
                },
                captured,
            )
        }
    }

    #[async_trait]
    impl LlmSynthesizer for FakeSynthesizer {
        async fn synthesize(&self, prompt: &SynthesisPrompt) -> Result<SynthesisResult, LlmError> {
            self.captured_prompts.lock().unwrap().push(prompt.clone());
            self.response.clone()
        }
    }

    struct FailingRag;

    impl RagService for FailingRag {
        fn retrieve(&self, _query: &RagQuery) -> Result<VaultContext> {
            Err(anyhow!("Filesystem read error"))
        }
    }

    struct FailingWriter;

    impl NoteWriter for FailingWriter {
        fn write_notes(
            &self,
            _notes: &[vox_service::ParsedNote],
            _ctx: &vox_service::WriteNoteContext<'_>,
        ) -> Result<Vec<WrittenNote>> {
            Err(anyhow!("Permiso denegado en el Vault"))
        }
    }

    fn profiles_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../profiles")
    }

    fn create_temp_vault(tag: &str) -> Result<PathBuf> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir = std::env::temp_dir().join(format!("vox_worker_orch_{tag}_{nanos}"));
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    fn fake_audio_ok() -> FakeAudioPipeline {
        FakeAudioPipeline {
            response: Ok(vox_core::TranscriptionResult {
                detected_lang: "es".to_string(),
                text: "[00:00:00] Audio transcrito desde el worker".to_string(),
                audio_duration_s: 60,
            }),
        }
    }

    fn seed_job(
        db: &Database,
        profile: &str,
        context: Option<&str>,
        job_type: JobType,
        target_lang: Option<&str>,
        text: &str,
    ) -> Result<(i64, i64)> {
        let tid = db.insert_transcript(&NewTranscript {
            recording_id: None,
            title: "Sesión Sistemas".to_string(),
            context: context.map(str::to_string),
            source_app: "chrome".to_string(),
            profile: profile.to_string(),
            detected_lang: "es".to_string(),
            raw_text: text.to_string(),
            audio_duration_s: 180,
        })?;
        let jid = db.enqueue_job(&NewJob {
            recording_id: None,
            transcript_id: Some(tid),
            job_type,
            target_lang: target_lang.map(str::to_string),
            input_text: text.to_string(),
        })?;
        Ok((tid, jid))
    }

    #[tokio::test]
    async fn happy_path_transcribes_recording_and_chains_note_when_requested() -> Result<()> {
        let vault = create_temp_vault("transcribe_chain")?;
        let db = Database::open_in_memory()?;
        let rid = db.insert_recording(&NewRecording {
            title: "Clase Raft".to_string(),
            context: Some("Sistemas".to_string()),
            source_app: "system".to_string(),
            profile: "clase".to_string(),
            audio_path: "/tmp/fake.wav".to_string(),
            sample_rate: 48_000,
            channels: 2,
            bits_per_sample: 16,
            duration_s: 60,
            file_size_bytes: 1_000_000,
        })?;
        let opts = serde_json::to_string(&TranscribeJobOptions {
            language: Some("es".to_string()),
            auto_note: true,
            translate_to: None,
            profile: None,
            context: None,
        })?;
        db.enqueue_job(&NewJob {
            recording_id: Some(rid),
            transcript_id: None,
            job_type: JobType::Transcribe,
            target_lang: Some("es".to_string()),
            input_text: opts,
        })?;

        let (synth, _) = FakeSynthesizer::ok("gemini:flash", "# Raft\nResumen.");
        let note_service = NoteSynthesisService::new(
            LocalVaultRag::new(&vault, RagConfig::default()),
            LocalTranslator::new("local-nllb"),
            synth,
            ObsidianNoteWriter::new(&vault),
            profiles_dir(),
        );
        let orch = WorkerOrchestrator::new(
            SqliteWorkerRepository::new(db),
            fake_audio_ok(),
            note_service,
            WorkerConfig { max_attempts: 3 },
        );

        let first = orch.process_next_job().await?;
        assert!(matches!(
            first,
            JobExecutionOutcome::Transcribed {
                chained_job_id: Some(_),
                ..
            }
        ));

        let second = orch.process_next_job().await?;
        assert!(matches!(second, JobExecutionOutcome::Synthesized { .. }));

        fs::remove_dir_all(&vault)?;
        Ok(())
    }

    #[tokio::test]
    async fn happy_path_synthesizes_linked_notes_and_appends_existing_note_using_rag() -> Result<()> {
        let vault = create_temp_vault("happy")?;
        let sd_dir = vault.join("Clases/Sistemas Distribuidos");
        fs::create_dir_all(&sd_dir)?;
        fs::write(
            sd_dir.join("consenso-raft.md"),
            "---\ntitle: \"Consenso Raft\"\ntranscript_ids: [1]\ntags:\n  - clase\n---\n\n# Consenso Raft\nNotas previas de clase 1.",
        )?;

        let db = Database::open_in_memory()?;
        seed_job(
            &db,
            "clase",
            None,
            JobType::SynthesizeMd,
            None,
            "[00:00:00] Continuamos Consenso Raft y vemos Replicación WAL",
        )?;

        let llm_response = r#"
<<<VOX_NOTE_START>>>
---
title: "Consenso Raft"
filename: "consenso-raft"
folder: "Sistemas Distribuidos"
tags:
  - raft
---
### Parte 2: Elección de líder
Conectado con [[replicacion-wal]].
<<<VOX_NOTE_END>>>

<<<VOX_NOTE_START>>>
---
title: "Replicación WAL"
filename: "replicacion-wal"
folder: "Sistemas Distribuidos"
tags:
  - sqlite
---
# Replicación WAL
Ver primero [[consenso-raft]].
<<<VOX_NOTE_END>>>
"#;

        let (synth, captured) = FakeSynthesizer::ok("gemini:gemini-2.5-flash", llm_response);
        let note_service = NoteSynthesisService::new(
            LocalVaultRag::new(&vault, RagConfig::default()),
            LocalTranslator::new("local-nllb"),
            synth,
            ObsidianNoteWriter::new(&vault),
            profiles_dir(),
        );
        let orch = WorkerOrchestrator::new(
            SqliteWorkerRepository::new(db),
            fake_audio_ok(),
            note_service,
            WorkerConfig { max_attempts: 3 },
        );

        let outcome = orch.process_next_job().await?;
        match outcome {
            JobExecutionOutcome::Synthesized { written_notes, .. } => {
                assert_eq!(written_notes.len(), 2);
                assert_eq!(written_notes[0].mode, WriteMode::Appended);
                assert_eq!(written_notes[1].mode, WriteMode::Created);
            }
            other => panic!("Esperaba Synthesized, obtuve {other:?}"),
        }

        let prompt = &captured.lock().unwrap()[0];
        assert!(prompt.user.contains("Sistemas Distribuidos"));
        assert!(prompt.user.contains("consenso-raft"));

        let raft_content = fs::read_to_string(sd_dir.join("consenso-raft.md"))?;
        let wal_content = fs::read_to_string(sd_dir.join("replicacion-wal.md"))?;
        fs::remove_dir_all(&vault)?;

        assert!(raft_content.contains("Notas previas de clase 1."));
        assert!(raft_content.contains("Parte 2: Elección de líder"));
        assert!(wal_content.contains("[[consenso-raft]]"));
        Ok(())
    }

    #[tokio::test]
    async fn happy_path_translate_chains_into_synthesize_job() -> Result<()> {
        let vault = create_temp_vault("translate")?;
        let db = Database::open_in_memory()?;
        seed_job(
            &db,
            "reunion",
            Some("Cliente Acme"),
            JobType::Translate,
            Some("es"),
            "[00:00:00] Weekly sync",
        )?;

        let (synth, _) = FakeSynthesizer::ok("openrouter:deepseek", "# Minuta\nAcuerdos.");
        let note_service = NoteSynthesisService::new(
            LocalVaultRag::new(&vault, RagConfig::default()),
            LocalTranslator::new("local-nllb"),
            synth,
            ObsidianNoteWriter::new(&vault),
            profiles_dir(),
        );
        let orch = WorkerOrchestrator::new(
            SqliteWorkerRepository::new(db),
            fake_audio_ok(),
            note_service,
            WorkerConfig { max_attempts: 3 },
        );

        let first = orch.process_next_job().await?;
        assert!(matches!(first, JobExecutionOutcome::Translated { .. }));

        let second = orch.process_next_job().await?;
        assert!(matches!(second, JobExecutionOutcome::Synthesized { .. }));

        let third = orch.process_next_job().await?;
        assert_eq!(third, JobExecutionOutcome::Idle);

        fs::remove_dir_all(&vault)?;
        Ok(())
    }

    #[tokio::test]
    async fn edge_case_rag_failure_degrades_gracefully_without_aborting_note() -> Result<()> {
        let vault = create_temp_vault("rag_fail")?;
        let db = Database::open_in_memory()?;
        seed_job(
            &db,
            "reunion",
            Some("Equipo Core"),
            JobType::SynthesizeMd,
            None,
            "[00:00:00] Acuerdos clave",
        )?;

        let (synth, _) = FakeSynthesizer::ok("gemini", "# Minuta\nAcuerdos clave.");
        let note_service = NoteSynthesisService::new(
            FailingRag,
            LocalTranslator::new("local-nllb"),
            synth,
            ObsidianNoteWriter::new(&vault),
            profiles_dir(),
        );
        let orch = WorkerOrchestrator::new(
            SqliteWorkerRepository::new(db),
            fake_audio_ok(),
            note_service,
            WorkerConfig { max_attempts: 3 },
        );

        let outcome = orch.process_next_job().await?;
        fs::remove_dir_all(&vault)?;
        assert!(matches!(outcome, JobExecutionOutcome::Synthesized { .. }));
        Ok(())
    }

    #[tokio::test]
    async fn edge_case_retryable_llm_error_requeues_until_max_attempts_then_fails() -> Result<()> {
        let vault = create_temp_vault("retry")?;
        let db = Database::open_in_memory()?;
        seed_job(
            &db,
            "clase",
            None,
            JobType::SynthesizeMd,
            None,
            "[00:00:00] Texto",
        )?;

        let (synth, _) = FakeSynthesizer::err(LlmError::Retryable("HTTP 429".to_string()));
        let note_service = NoteSynthesisService::new(
            LocalVaultRag::new(&vault, RagConfig::default()),
            LocalTranslator::new("local-nllb"),
            synth,
            ObsidianNoteWriter::new(&vault),
            profiles_dir(),
        );
        let orch = WorkerOrchestrator::new(
            SqliteWorkerRepository::new(db),
            fake_audio_ok(),
            note_service,
            WorkerConfig { max_attempts: 2 },
        );

        let attempt_1 = orch.process_next_job().await?;
        assert!(matches!(
            attempt_1,
            JobExecutionOutcome::Requeued { attempt: 1, .. }
        ));

        let attempt_2 = orch.process_next_job().await?;
        assert!(matches!(attempt_2, JobExecutionOutcome::Failed { .. }));

        let attempt_3 = orch.process_next_job().await?;
        assert_eq!(attempt_3, JobExecutionOutcome::Idle);

        fs::remove_dir_all(&vault)?;
        Ok(())
    }

    #[tokio::test]
    async fn bad_path_fatal_llm_missing_profile_and_writer_errors_mark_failed_immediately() -> Result<()> {
        let vault = create_temp_vault("fatal")?;

        let db_fatal_llm = Database::open_in_memory()?;
        seed_job(
            &db_fatal_llm,
            "clase",
            None,
            JobType::SynthesizeMd,
            None,
            "hola",
        )?;
        let (synth_fatal, _) = FakeSynthesizer::err(LlmError::Fatal("401 unauthorized".to_string()));
        let orch1 = WorkerOrchestrator::new(
            SqliteWorkerRepository::new(db_fatal_llm),
            fake_audio_ok(),
            NoteSynthesisService::new(
                LocalVaultRag::new(&vault, RagConfig::default()),
                LocalTranslator::new("local-nllb"),
                synth_fatal,
                ObsidianNoteWriter::new(&vault),
                profiles_dir(),
            ),
            WorkerConfig { max_attempts: 3 },
        );
        assert!(matches!(
            orch1.process_next_job().await?,
            JobExecutionOutcome::Failed { .. }
        ));

        let db_missing_profile = Database::open_in_memory()?;
        seed_job(
            &db_missing_profile,
            "perfil_inexistente",
            None,
            JobType::SynthesizeMd,
            None,
            "hola",
        )?;
        let (synth_ok, _) = FakeSynthesizer::ok("gemini", "# Nota");
        let orch2 = WorkerOrchestrator::new(
            SqliteWorkerRepository::new(db_missing_profile),
            fake_audio_ok(),
            NoteSynthesisService::new(
                LocalVaultRag::new(&vault, RagConfig::default()),
                LocalTranslator::new("local-nllb"),
                synth_ok,
                ObsidianNoteWriter::new(&vault),
                profiles_dir(),
            ),
            WorkerConfig { max_attempts: 3 },
        );
        assert!(matches!(
            orch2.process_next_job().await?,
            JobExecutionOutcome::Failed { .. }
        ));

        let db_writer_fail = Database::open_in_memory()?;
        seed_job(
            &db_writer_fail,
            "clase",
            None,
            JobType::SynthesizeMd,
            None,
            "hola",
        )?;
        let (synth_ok2, _) = FakeSynthesizer::ok("gemini", "# Nota");
        let orch3 = WorkerOrchestrator::new(
            SqliteWorkerRepository::new(db_writer_fail),
            fake_audio_ok(),
            NoteSynthesisService::new(
                LocalVaultRag::new(&vault, RagConfig::default()),
                LocalTranslator::new("local-nllb"),
                synth_ok2,
                FailingWriter,
                profiles_dir(),
            ),
            WorkerConfig { max_attempts: 3 },
        );
        assert!(matches!(
            orch3.process_next_job().await?,
            JobExecutionOutcome::Failed { .. }
        ));

        fs::remove_dir_all(&vault)?;
        Ok(())
    }
}
