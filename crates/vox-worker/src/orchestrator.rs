use anyhow::{anyhow, Result};
use std::path::PathBuf;
use tracing::{error, info, warn};
use vox_core::{Job, JobType, NewJob, NewMetric, Profile, Transcript, Translator};
use vox_rag::{RagQuery, RagService, VaultContext};

use crate::llm_chain::{LlmError, LlmSynthesizer};
use crate::obsidian::{NoteWriter, WriteNoteContext, WrittenNote};
use crate::parser::parse_llm_notes;
use crate::prompt::build_synthesis_prompt;
use crate::repository::WorkerRepository;

#[derive(Debug, Clone)]
pub struct WorkerConfig {
    pub profiles_dir: PathBuf,
    pub max_attempts: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobExecutionOutcome {
    Idle,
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

enum ProcessingFailure {
    Retryable(String),
    Fatal(String),
}

pub struct WorkerOrchestrator<R, G, Tr, L, W> {
    repository: R,
    rag: G,
    translator: Tr,
    synthesizer: L,
    writer: W,
    config: WorkerConfig,
}

impl<R, G, Tr, L, W> WorkerOrchestrator<R, G, Tr, L, W>
where
    R: WorkerRepository,
    G: RagService,
    Tr: Translator,
    L: LlmSynthesizer,
    W: NoteWriter,
{
    pub fn new(
        repository: R,
        rag: G,
        translator: Tr,
        synthesizer: L,
        writer: W,
        config: WorkerConfig,
    ) -> Self {
        Self {
            repository,
            rag,
            translator,
            synthesizer,
            writer,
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
            transcript_id = job.transcript_id,
            job_type = %job.job_type,
            attempt = job.attempts,
            "Job reclamado de la cola"
        );

        match self.dispatch_job(&job).await {
            Ok(outcome) => Ok(outcome),
            Err(failure) => self.handle_job_failure(&job, failure),
        }
    }

    async fn dispatch_job(&self, job: &Job) -> Result<JobExecutionOutcome, ProcessingFailure> {
        let transcript = self.load_transcript(job.transcript_id)?;

        match job.job_type {
            JobType::Translate => self.execute_translate_job(job, &transcript).await,
            JobType::SynthesizeMd => self.execute_synthesize_job(job, &transcript).await,
        }
    }

    fn load_transcript(&self, transcript_id: i64) -> Result<Transcript, ProcessingFailure> {
        self.repository
            .get_transcript(transcript_id)
            .map_err(|e| ProcessingFailure::Retryable(e.to_string()))?
            .ok_or_else(|| {
                ProcessingFailure::Fatal(format!("No existe la transcripción #{transcript_id}"))
            })
    }

    async fn execute_translate_job(
        &self,
        job: &Job,
        transcript: &Transcript,
    ) -> Result<JobExecutionOutcome, ProcessingFailure> {
        let target_lang = job.target_lang.as_deref().unwrap_or("es");
        let translated = self
            .translator
            .translate(&job.input_text, &transcript.detected_lang, target_lang)
            .await
            .map_err(|e| ProcessingFailure::Retryable(e.to_string()))?;

        let next_job_id = self
            .repository
            .enqueue_job(&NewJob {
                transcript_id: job.transcript_id,
                job_type: JobType::SynthesizeMd,
                target_lang: None,
                input_text: translated,
            })
            .map_err(|e| ProcessingFailure::Retryable(e.to_string()))?;

        self.repository
            .mark_job_done(job.id)
            .map_err(|e| ProcessingFailure::Retryable(e.to_string()))?;
        self.repository
            .insert_metric(&NewMetric {
                job_id: job.id,
                provider: "local-translator".to_string(),
                tokens_in: 0,
                tokens_out: 0,
                cost_usd: 0.0,
                output_path: None,
            })
            .map_err(|e| ProcessingFailure::Retryable(e.to_string()))?;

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

    async fn execute_synthesize_job(
        &self,
        job: &Job,
        transcript: &Transcript,
    ) -> Result<JobExecutionOutcome, ProcessingFailure> {
        let profile = Profile::load_by_name(&self.config.profiles_dir, &transcript.profile)
            .map_err(|e| ProcessingFailure::Fatal(e.to_string()))?;

        let vault_context = self.retrieve_rag_context(&profile, transcript, &job.input_text);
        let prompt = build_synthesis_prompt(&profile, transcript, &job.input_text, &vault_context);

        let synthesis = self
            .synthesizer
            .synthesize(&prompt)
            .await
            .map_err(map_llm_error)?;

        let parsed_notes = parse_llm_notes(&synthesis.markdown)
            .map_err(|e| ProcessingFailure::Fatal(e.to_string()))?;

        let written_notes = self
            .writer
            .write_notes(
                &parsed_notes,
                &WriteNoteContext {
                    profile: &profile,
                    transcript,
                    provider: &synthesis.provider,
                },
            )
            .map_err(|e| ProcessingFailure::Fatal(e.to_string()))?;

        self.record_synthesis_completion(job.id, &synthesis, &written_notes)
            .map_err(|e| ProcessingFailure::Retryable(e.to_string()))?;

        info!(
            job_id = job.id,
            provider = %synthesis.provider,
            notes_written = written_notes.len(),
            "Síntesis completada y escrita en Obsidian"
        );

        Ok(JobExecutionOutcome::Synthesized {
            job_id: job.id,
            provider: synthesis.provider,
            written_notes,
        })
    }

    fn retrieve_rag_context(
        &self,
        profile: &Profile,
        transcript: &Transcript,
        query_text: &str,
    ) -> VaultContext {
        let query = RagQuery {
            base_subdir: profile.output_subdir.clone(),
            context_folder: transcript.context.clone(),
            query_text: query_text.to_string(),
        };

        match self.rag.retrieve(&query) {
            Ok(ctx) => ctx,
            Err(err) => {
                warn!(
                    error = %err,
                    "Servicio RAG falló; continuando síntesis sin contexto previo del Vault"
                );
                VaultContext::default()
            }
        }
    }

    fn record_synthesis_completion(
        &self,
        job_id: i64,
        synthesis: &vox_core::SynthesisResult,
        written_notes: &[WrittenNote],
    ) -> Result<()> {
        let output_paths = written_notes
            .iter()
            .map(|n| n.path.display().to_string())
            .collect::<Vec<_>>()
            .join(";");

        self.repository.mark_job_done(job_id)?;
        self.repository.insert_metric(&NewMetric {
            job_id,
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
        failure: ProcessingFailure,
    ) -> Result<JobExecutionOutcome> {
        match failure {
            ProcessingFailure::Retryable(reason) if job.attempts < self.config.max_attempts => {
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
            ProcessingFailure::Retryable(reason) | ProcessingFailure::Fatal(reason) => {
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

fn map_llm_error(err: LlmError) -> ProcessingFailure {
    match err {
        LlmError::Retryable(msg) => ProcessingFailure::Retryable(msg),
        LlmError::Fatal(msg) => ProcessingFailure::Fatal(msg),
    }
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
    use async_trait::async_trait;
    use std::fs;
    use std::sync::{Arc, Mutex};
    use std::time::{SystemTime, UNIX_EPOCH};
    use vox_core::{Database, NewTranscript, SynthesisResult};
    use vox_rag::{LocalVaultRag, RagConfig};

    use crate::obsidian::{ObsidianNoteWriter, WriteMode};
    use crate::prompt::SynthesisPrompt;
    use crate::repository::SqliteWorkerRepository;
    use crate::translator::LocalTranslator;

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
            _notes: &[crate::parser::ParsedNote],
            _ctx: &WriteNoteContext<'_>,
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

    fn seed_job(
        db: &Database,
        profile: &str,
        context: Option<&str>,
        job_type: JobType,
        target_lang: Option<&str>,
        text: &str,
    ) -> Result<(i64, i64)> {
        let tid = db.insert_transcript(&NewTranscript {
            title: "Sesión Sistemas".to_string(),
            context: context.map(str::to_string),
            source_app: "chrome".to_string(),
            profile: profile.to_string(),
            detected_lang: "es".to_string(),
            raw_text: text.to_string(),
            audio_duration_s: 180,
        })?;
        let jid = db.enqueue_job(&NewJob {
            transcript_id: tid,
            job_type,
            target_lang: target_lang.map(str::to_string),
            input_text: text.to_string(),
        })?;
        Ok((tid, jid))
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
        let orch = WorkerOrchestrator::new(
            SqliteWorkerRepository::new(db),
            LocalVaultRag::new(&vault, RagConfig::default()),
            LocalTranslator::new("local-nllb"),
            synth,
            ObsidianNoteWriter::new(&vault),
            WorkerConfig {
                profiles_dir: profiles_dir(),
                max_attempts: 3,
            },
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
        let orch = WorkerOrchestrator::new(
            SqliteWorkerRepository::new(db),
            LocalVaultRag::new(&vault, RagConfig::default()),
            LocalTranslator::new("local-nllb"),
            synth,
            ObsidianNoteWriter::new(&vault),
            WorkerConfig {
                profiles_dir: profiles_dir(),
                max_attempts: 3,
            },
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
        let orch = WorkerOrchestrator::new(
            SqliteWorkerRepository::new(db),
            FailingRag,
            LocalTranslator::new("local-nllb"),
            synth,
            ObsidianNoteWriter::new(&vault),
            WorkerConfig {
                profiles_dir: profiles_dir(),
                max_attempts: 3,
            },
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
        let orch = WorkerOrchestrator::new(
            SqliteWorkerRepository::new(db),
            LocalVaultRag::new(&vault, RagConfig::default()),
            LocalTranslator::new("local-nllb"),
            synth,
            ObsidianNoteWriter::new(&vault),
            WorkerConfig {
                profiles_dir: profiles_dir(),
                max_attempts: 2,
            },
        );

        let attempt_1 = orch.process_next_job().await?;
        assert!(matches!(attempt_1, JobExecutionOutcome::Requeued { attempt: 1, .. }));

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
        seed_job(&db_fatal_llm, "clase", None, JobType::SynthesizeMd, None, "hola")?;
        let (synth_fatal, _) = FakeSynthesizer::err(LlmError::Fatal("401 unauthorized".to_string()));
        let orch1 = WorkerOrchestrator::new(
            SqliteWorkerRepository::new(db_fatal_llm),
            LocalVaultRag::new(&vault, RagConfig::default()),
            LocalTranslator::new("local-nllb"),
            synth_fatal,
            ObsidianNoteWriter::new(&vault),
            WorkerConfig {
                profiles_dir: profiles_dir(),
                max_attempts: 3,
            },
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
            LocalVaultRag::new(&vault, RagConfig::default()),
            LocalTranslator::new("local-nllb"),
            synth_ok,
            ObsidianNoteWriter::new(&vault),
            WorkerConfig {
                profiles_dir: profiles_dir(),
                max_attempts: 3,
            },
        );
        assert!(matches!(
            orch2.process_next_job().await?,
            JobExecutionOutcome::Failed { .. }
        ));

        let db_writer_fail = Database::open_in_memory()?;
        seed_job(&db_writer_fail, "clase", None, JobType::SynthesizeMd, None, "hola")?;
        let (synth_ok2, _) = FakeSynthesizer::ok("gemini", "# Nota");
        let orch3 = WorkerOrchestrator::new(
            SqliteWorkerRepository::new(db_writer_fail),
            LocalVaultRag::new(&vault, RagConfig::default()),
            LocalTranslator::new("local-nllb"),
            synth_ok2,
            FailingWriter,
            WorkerConfig {
                profiles_dir: profiles_dir(),
                max_attempts: 3,
            },
        );
        assert!(matches!(
            orch3.process_next_job().await?,
            JobExecutionOutcome::Failed { .. }
        ));

        fs::remove_dir_all(&vault)?;
        Ok(())
    }
}
