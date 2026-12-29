use anyhow::Result;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tracing::info;
use vox_core::domain::{AudioCapturer, NewTranscript, Transcriber, TranscriptionResult};
use vox_core::JobType;

use vox_service::load_wav_as_16khz_mono;
use crate::control::{SessionCommand, SessionControl};
use crate::presenter::derive_title;
use crate::progress::ProgressReporter;
use crate::recorder::{FinishedRecording, RecordingStats, SilenceTrimConfig, WavStreamRecorder};
use crate::repository::{PersistedIngestion, TranscriptRepository};
use crate::source::CaptureSource;

#[derive(Debug, Clone)]
pub struct IngestionConfig {
    pub title: Option<String>,
    pub context: Option<String>,
    pub source: CaptureSource,
    pub profile_name: String,
    pub translate_to: Option<String>,
    pub silence_trim: SilenceTrimConfig,
    pub keep_audio: Option<PathBuf>,
    pub idle_poll_interval: Duration,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum IngestionOutcome {
    EmptyAudio {
        stats: RecordingStats,
    },
    NoSpeechDetected {
        stats: RecordingStats,
        detected_lang: String,
    },
    Completed {
        title: String,
        context: Option<String>,
        profile_name: String,
        source_app: String,
        stats: RecordingStats,
        transcription: TranscriptionResult,
        transcript_id: i64,
        job_id: i64,
        job_type: JobType,
        kept_audio_path: Option<PathBuf>,
    },
}

pub struct IngestionOrchestrator<C, T, S, P, R> {
    capturer: C,
    transcriber: T,
    controller: S,
    progress: P,
    repository: R,
}

impl<C, T, S, P, R> IngestionOrchestrator<C, T, S, P, R>
where
    C: AudioCapturer,
    T: Transcriber,
    S: SessionControl,
    P: ProgressReporter,
    R: TranscriptRepository,
{
    pub fn new(
        capturer: C,
        transcriber: T,
        controller: S,
        progress: P,
        repository: R,
    ) -> Self {
        Self {
            capturer,
            transcriber,
            controller,
            progress,
            repository,
        }
    }

    pub async fn run(&mut self, config: &IngestionConfig) -> Result<IngestionOutcome> {
        let recording = self.capture_audio_until_stopped(config)?;

        if recording.stats.kept_samples == 0 {
            self.cleanup_audio_if_temporary(&recording.wav_path, config.keep_audio.is_some());
            return Ok(IngestionOutcome::EmptyAudio {
                stats: recording.stats,
            });
        }

        let transcription = self
            .transcribe_wav_with_progress(&recording.wav_path, recording.stats.kept_duration_s())
            .await;
        self.cleanup_audio_if_temporary(&recording.wav_path, config.keep_audio.is_some());
        let transcription = transcription?;

        if transcription.text.trim().is_empty() {
            return Ok(IngestionOutcome::NoSpeechDetected {
                stats: recording.stats,
                detected_lang: transcription.detected_lang,
            });
        }

        let (title, normalized_context, persisted) =
            self.persist_transcription(config, &transcription)?;

        Ok(IngestionOutcome::Completed {
            title,
            context: normalized_context,
            profile_name: config.profile_name.clone(),
            source_app: config.source.label(),
            stats: recording.stats,
            transcription,
            transcript_id: persisted.transcript_id,
            job_id: persisted.job_id,
            job_type: persisted.job_type,
            kept_audio_path: config.keep_audio.clone(),
        })
    }

    pub async fn run_for_wav_file(
        &mut self,
        config: &IngestionConfig,
        wav_path: &Path,
    ) -> Result<IngestionOutcome> {
        let pcm = load_wav_as_16khz_mono(wav_path)?;
        let stats = RecordingStats {
            total_captured_samples: pcm.len(),
            kept_samples: pcm.len(),
            trimmed_silence_samples: 0,
            paused_discarded_samples: 0,
        };

        if pcm.is_empty() {
            return Ok(IngestionOutcome::EmptyAudio { stats });
        }

        let transcription = self
            .transcribe_pcm_with_progress(&pcm, stats.kept_duration_s())
            .await?;

        if transcription.text.trim().is_empty() {
            return Ok(IngestionOutcome::NoSpeechDetected {
                stats,
                detected_lang: transcription.detected_lang,
            });
        }

        let (title, normalized_context, persisted) =
            self.persist_transcription(config, &transcription)?;

        Ok(IngestionOutcome::Completed {
            title,
            context: normalized_context,
            profile_name: config.profile_name.clone(),
            source_app: config.source.label(),
            stats,
            transcription,
            transcript_id: persisted.transcript_id,
            job_id: persisted.job_id,
            job_type: persisted.job_type,
            kept_audio_path: Some(wav_path.to_path_buf()),
        })
    }

    fn capture_audio_until_stopped(&mut self, config: &IngestionConfig) -> Result<FinishedRecording> {
        let wav_path = resolve_recording_path(config.keep_audio.as_deref());
        let mut recorder = WavStreamRecorder::create(&wav_path, config.silence_trim)?;
        let mut paused = false;

        info!(
            source = %self.capturer.source_name(),
            trim_silence = config.silence_trim.enabled,
            "Grabación iniciada. Comandos: 'p' pausar/reanudar, 'q' o Ctrl+C finalizar."
        );

        let loop_result: Result<()> = (|| {
            loop {
                if self.apply_pending_commands(&mut paused) {
                    break;
                }

                match self.capturer.read_chunk()? {
                    Some(chunk) => {
                        if paused {
                            recorder.record_paused_chunk(&chunk);
                        } else {
                            recorder.push_chunk(&chunk)?;
                        }
                    }
                    None => {
                        if !config.idle_poll_interval.is_zero() {
                            std::thread::sleep(config.idle_poll_interval);
                        }
                    }
                }
            }
            Ok(())
        })();

        if let Err(err) = loop_result {
            drop(recorder);
            self.cleanup_audio_if_temporary(&wav_path, config.keep_audio.is_some());
            return Err(err);
        }

        recorder.finish()
    }

    fn apply_pending_commands(&mut self, paused: &mut bool) -> bool {
        while let Some(command) = self.controller.poll_command() {
            match command {
                SessionCommand::Pause => {
                    *paused = true;
                    info!("Captura en pausa por solicitud del usuario");
                }
                SessionCommand::Resume => {
                    *paused = false;
                    info!("Captura reanudada por solicitud del usuario");
                }
                SessionCommand::Stop => {
                    info!("Finalización solicitada por el usuario; cerrando captura");
                    return true;
                }
            }
        }
        false
    }

    async fn transcribe_wav_with_progress(
        &mut self,
        wav_path: &Path,
        audio_duration_s: f64,
    ) -> Result<TranscriptionResult> {
        let pcm = load_wav_as_16khz_mono(wav_path)?;
        self.transcribe_pcm_with_progress(&pcm, audio_duration_s)
            .await
    }

    async fn transcribe_pcm_with_progress(
        &mut self,
        pcm: &[f32],
        audio_duration_s: f64,
    ) -> Result<TranscriptionResult> {
        let estimated_processing_s = (audio_duration_s * 0.25).max(2.0);
        self.progress
            .start("Transcribiendo audio con whisper.cpp...", estimated_processing_s);

        match self.transcriber.transcribe(pcm).await {
            Ok(result) => {
                self.progress.finish_success("Transcripción completada");
                Ok(result)
            }
            Err(err) => {
                self.progress
                    .finish_error("Error durante la transcripción con whisper.cpp");
                Err(err)
            }
        }
    }

    fn persist_transcription(
        &self,
        config: &IngestionConfig,
        transcription: &TranscriptionResult,
    ) -> Result<(String, Option<String>, PersistedIngestion)> {
        let source_app = config.source.label();
        let title = derive_title(
            config.title.as_deref(),
            &config.profile_name,
            &source_app,
            &transcription.text,
        );
        let normalized_context = config
            .context
            .as_deref()
            .map(str::trim)
            .filter(|c| !c.is_empty())
            .map(str::to_string);

        let new_transcript = NewTranscript {
            recording_id: None,
            title: title.clone(),
            context: normalized_context.clone(),
            source_app,
            profile: config.profile_name.clone(),
            detected_lang: transcription.detected_lang.clone(),
            raw_text: transcription.text.clone(),
            audio_duration_s: transcription.audio_duration_s,
        };

        let persisted = self
            .repository
            .save_and_enqueue(&new_transcript, config.translate_to.as_deref())?;
        Ok((title, normalized_context, persisted))
    }

    fn cleanup_audio_if_temporary(&self, wav_path: &Path, keep_audio: bool) {
        if !keep_audio && wav_path.exists() {
            let _ = std::fs::remove_file(wav_path);
        }
    }
}

fn resolve_recording_path(keep_audio: Option<&Path>) -> PathBuf {
    if let Some(path) = keep_audio {
        return path.to_path_buf();
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "vox_pipe_session_{}_{}.wav",
        std::process::id(),
        nanos
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::anyhow;
    use async_trait::async_trait;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};
    use vox_core::domain::AudioChunk;
    use vox_core::Database;

    use crate::repository::SqliteTranscriptRepository;

    enum ScriptedCaptureStep {
        Chunk(AudioChunk),
        Empty,
        Fail(&'static str),
    }

    struct FakeCapturer {
        name: String,
        steps: VecDeque<ScriptedCaptureStep>,
    }

    impl FakeCapturer {
        fn new(name: &str, steps: Vec<ScriptedCaptureStep>) -> Self {
            Self {
                name: name.to_string(),
                steps: steps.into(),
            }
        }
    }

    impl AudioCapturer for FakeCapturer {
        fn source_name(&self) -> &str {
            &self.name
        }

        fn read_chunk(&mut self) -> Result<Option<AudioChunk>> {
            match self.steps.pop_front() {
                Some(ScriptedCaptureStep::Chunk(chunk)) => Ok(Some(chunk)),
                Some(ScriptedCaptureStep::Empty) | None => Ok(None),
                Some(ScriptedCaptureStep::Fail(msg)) => Err(anyhow!(msg)),
            }
        }
    }

    struct ScriptedController {
        polls: VecDeque<Option<SessionCommand>>,
    }

    impl ScriptedController {
        fn new(polls: Vec<Option<SessionCommand>>) -> Self {
            Self {
                polls: polls.into(),
            }
        }
    }

    impl SessionControl for ScriptedController {
        fn poll_command(&mut self) -> Option<SessionCommand> {
            self.polls.pop_front().unwrap_or(Some(SessionCommand::Stop))
        }
    }

    struct FakeTranscriber {
        outcome: Mutex<Option<Result<TranscriptionResult>>>,
        received_samples: Arc<Mutex<Vec<usize>>>,
    }

    impl FakeTranscriber {
        fn succeeding(text: &str, lang: &str) -> (Self, Arc<Mutex<Vec<usize>>>) {
            let received = Arc::new(Mutex::new(Vec::new()));
            let transcriber = Self {
                outcome: Mutex::new(Some(Ok(TranscriptionResult {
                    detected_lang: lang.to_string(),
                    text: text.to_string(),
                    audio_duration_s: 2,
                }))),
                received_samples: Arc::clone(&received),
            };
            (transcriber, received)
        }

        fn failing(message: &str) -> (Self, Arc<Mutex<Vec<usize>>>) {
            let received = Arc::new(Mutex::new(Vec::new()));
            let transcriber = Self {
                outcome: Mutex::new(Some(Err(anyhow!(message.to_string())))),
                received_samples: Arc::clone(&received),
            };
            (transcriber, received)
        }
    }

    #[async_trait]
    impl Transcriber for FakeTranscriber {
        async fn transcribe(&self, pcm_16khz_mono: &[f32]) -> Result<TranscriptionResult> {
            self.received_samples
                .lock()
                .unwrap()
                .push(pcm_16khz_mono.len());
            self.outcome
                .lock()
                .unwrap()
                .take()
                .unwrap_or_else(|| Err(anyhow!("Transcriber called more than once")))
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum ProgressEvent {
        Started,
        Succeeded,
        Failed,
    }

    struct ProgressSpy {
        events: Arc<Mutex<Vec<ProgressEvent>>>,
    }

    impl ProgressSpy {
        fn new() -> (Self, Arc<Mutex<Vec<ProgressEvent>>>) {
            let events = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    events: Arc::clone(&events),
                },
                events,
            )
        }
    }

    impl ProgressReporter for ProgressSpy {
        fn start(&mut self, _label: &str, _estimated_duration_s: f64) {
            self.events.lock().unwrap().push(ProgressEvent::Started);
        }

        fn finish_success(&mut self, _summary: &str) {
            self.events.lock().unwrap().push(ProgressEvent::Succeeded);
        }

        fn finish_error(&mut self, _message: &str) {
            self.events.lock().unwrap().push(ProgressEvent::Failed);
        }
    }

    struct FailingRepository;

    impl TranscriptRepository for FailingRepository {
        fn save_and_enqueue(
            &self,
            _transcript: &NewTranscript,
            _translate_to: Option<&str>,
        ) -> Result<PersistedIngestion> {
            Err(anyhow!("SQLite disk full"))
        }
    }

    fn voice_chunk_16k(len: usize) -> AudioChunk {
        AudioChunk {
            sample_rate: 16_000,
            channels: 1,
            samples: vec![0.4; len],
        }
    }

    fn silence_chunk_16k(len: usize) -> AudioChunk {
        AudioChunk {
            sample_rate: 16_000,
            channels: 1,
            samples: vec![0.0; len],
        }
    }

    fn base_config(trim_silence: bool) -> IngestionConfig {
        IngestionConfig {
            title: None,
            context: None,
            source: CaptureSource::System,
            profile_name: "reunion".to_string(),
            translate_to: None,
            silence_trim: SilenceTrimConfig {
                enabled: trim_silence,
                rms_threshold: 0.01,
                max_trailing_silence_ms: 500,
            },
            keep_audio: None,
            idle_poll_interval: Duration::ZERO,
        }
    }

    #[tokio::test]
    async fn happy_path_records_transcribes_shows_progress_and_enqueues_synthesize() -> Result<()> {
        let capturer = FakeCapturer::new(
            "system",
            vec![
                ScriptedCaptureStep::Chunk(voice_chunk_16k(16_000)),
                ScriptedCaptureStep::Chunk(voice_chunk_16k(16_000)),
            ],
        );
        let controller = ScriptedController::new(vec![
            None,
            None,
            Some(SessionCommand::Stop),
        ]);
        let (transcriber, received) =
            FakeTranscriber::succeeding("[00:00:00] Reunión semanal", "es");
        let (progress, events) = ProgressSpy::new();
        let repo = SqliteTranscriptRepository::new(Database::open_in_memory()?);

        let mut orchestrator =
            IngestionOrchestrator::new(capturer, transcriber, controller, progress, repo);
        let outcome = orchestrator.run(&base_config(false)).await?;

        match outcome {
            IngestionOutcome::Completed {
                stats,
                transcription,
                job_type,
                kept_audio_path,
                ..
            } => {
                assert_eq!(stats.kept_samples, 32_000);
                assert_eq!(transcription.text, "[00:00:00] Reunión semanal");
                assert_eq!(job_type, JobType::SynthesizeMd);
                assert!(kept_audio_path.is_none());
            }
            other => panic!("Esperaba Completed, obtuve {other:?}"),
        }

        assert_eq!(*received.lock().unwrap(), vec![32_000]);
        assert_eq!(
            *events.lock().unwrap(),
            vec![ProgressEvent::Started, ProgressEvent::Succeeded]
        );
        Ok(())
    }

    #[tokio::test]
    async fn long_break_silence_does_not_stop_session_and_trims_when_enabled() -> Result<()> {
        let mut steps = vec![ScriptedCaptureStep::Chunk(voice_chunk_16k(16_000))];
        let mut polls = vec![None];

        for _ in 0..120 {
            steps.push(ScriptedCaptureStep::Chunk(silence_chunk_16k(16_000)));
            polls.push(None);
        }

        steps.push(ScriptedCaptureStep::Chunk(voice_chunk_16k(16_000)));
        polls.push(None);
        polls.push(Some(SessionCommand::Stop));

        let capturer = FakeCapturer::new("app:chrome", steps);
        let controller = ScriptedController::new(polls);
        let (transcriber, received) =
            FakeTranscriber::succeeding("[00:00:00] Antes y después del descanso", "es");
        let (progress, _) = ProgressSpy::new();
        let repo = SqliteTranscriptRepository::new(Database::open_in_memory()?);

        let mut config = base_config(true);
        config.source = CaptureSource::App("chrome".to_string());
        config.translate_to = Some("en".to_string());

        let mut orchestrator =
            IngestionOrchestrator::new(capturer, transcriber, controller, progress, repo);
        let outcome = orchestrator.run(&config).await?;

        match outcome {
            IngestionOutcome::Completed {
                stats, job_type, ..
            } => {
                assert_eq!(stats.total_captured_samples, 122 * 16_000);
                assert_eq!(stats.kept_samples, 2 * 16_000 + 8_000);
                assert_eq!(stats.trimmed_silence_samples, 119 * 16_000 + 8_000);
                assert_eq!(job_type, JobType::Translate);
            }
            other => panic!("Esperaba Completed, obtuve {other:?}"),
        }

        assert_eq!(*received.lock().unwrap(), vec![2 * 16_000 + 8_000]);
        Ok(())
    }

    #[tokio::test]
    async fn pause_and_resume_discards_only_paused_audio() -> Result<()> {
        let capturer = FakeCapturer::new(
            "system",
            vec![
                ScriptedCaptureStep::Chunk(voice_chunk_16k(16_000)),
                ScriptedCaptureStep::Chunk(voice_chunk_16k(16_000)),
                ScriptedCaptureStep::Chunk(voice_chunk_16k(16_000)),
            ],
        );
        let controller = ScriptedController::new(vec![
            None,
            Some(SessionCommand::Pause),
            None,
            Some(SessionCommand::Resume),
            None,
            Some(SessionCommand::Stop),
        ]);
        let (transcriber, received) = FakeTranscriber::succeeding("[00:00:00] Parte 1 y 2", "es");
        let (progress, _) = ProgressSpy::new();
        let repo = SqliteTranscriptRepository::new(Database::open_in_memory()?);

        let mut orchestrator =
            IngestionOrchestrator::new(capturer, transcriber, controller, progress, repo);
        let outcome = orchestrator.run(&base_config(false)).await?;

        match outcome {
            IngestionOutcome::Completed { stats, .. } => {
                assert_eq!(stats.kept_samples, 32_000);
                assert_eq!(stats.paused_discarded_samples, 16_000);
            }
            other => panic!("Esperaba Completed, obtuve {other:?}"),
        }

        assert_eq!(*received.lock().unwrap(), vec![32_000]);
        Ok(())
    }

    #[tokio::test]
    async fn keeps_wav_file_on_disk_when_keep_audio_is_set() -> Result<()> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let kept_path = std::env::temp_dir().join(format!("vox_pipe_keep_{nanos}.wav"));

        let capturer = FakeCapturer::new(
            "system",
            vec![ScriptedCaptureStep::Chunk(voice_chunk_16k(16_000))],
        );
        let controller = ScriptedController::new(vec![None, Some(SessionCommand::Stop)]);
        let (transcriber, _) = FakeTranscriber::succeeding("[00:00:00] Audio guardado", "es");
        let (progress, _) = ProgressSpy::new();
        let repo = SqliteTranscriptRepository::new(Database::open_in_memory()?);

        let mut config = base_config(false);
        config.keep_audio = Some(kept_path.clone());

        let mut orchestrator =
            IngestionOrchestrator::new(capturer, transcriber, controller, progress, repo);
        let outcome = orchestrator.run(&config).await?;

        assert!(kept_path.exists());
        std::fs::remove_file(&kept_path)?;

        assert!(matches!(outcome, IngestionOutcome::Completed { .. }));
        Ok(())
    }

    #[tokio::test]
    async fn edge_case_only_silence_returns_empty_audio_without_running_whisper() -> Result<()> {
        let capturer = FakeCapturer::new(
            "system",
            vec![
                ScriptedCaptureStep::Chunk(silence_chunk_16k(16_000)),
                ScriptedCaptureStep::Chunk(silence_chunk_16k(16_000)),
            ],
        );
        let controller = ScriptedController::new(vec![None, None, Some(SessionCommand::Stop)]);
        let (transcriber, received) = FakeTranscriber::succeeding("unused", "es");
        let (progress, events) = ProgressSpy::new();
        let repo = SqliteTranscriptRepository::new(Database::open_in_memory()?);

        let mut orchestrator =
            IngestionOrchestrator::new(capturer, transcriber, controller, progress, repo);
        let outcome = orchestrator.run(&base_config(true)).await?;

        assert!(matches!(outcome, IngestionOutcome::EmptyAudio { .. }));
        assert!(received.lock().unwrap().is_empty());
        assert!(events.lock().unwrap().is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn edge_case_blank_transcription_does_not_persist_job() -> Result<()> {
        let capturer = FakeCapturer::new(
            "system",
            vec![ScriptedCaptureStep::Chunk(voice_chunk_16k(16_000))],
        );
        let controller = ScriptedController::new(vec![None, Some(SessionCommand::Stop)]);
        let (transcriber, _) = FakeTranscriber::succeeding("   \n  ", "es");
        let (progress, events) = ProgressSpy::new();
        let db = Database::open_in_memory()?;
        let repo = SqliteTranscriptRepository::new(db);

        let mut orchestrator =
            IngestionOrchestrator::new(capturer, transcriber, controller, progress, repo);
        let outcome = orchestrator.run(&base_config(false)).await?;

        assert!(matches!(outcome, IngestionOutcome::NoSpeechDetected { .. }));
        assert_eq!(
            *events.lock().unwrap(),
            vec![ProgressEvent::Started, ProgressEvent::Succeeded]
        );
        Ok(())
    }

    #[tokio::test]
    async fn bad_path_capturer_error_aborts_before_transcription() -> Result<()> {
        let capturer = FakeCapturer::new(
            "system",
            vec![
                ScriptedCaptureStep::Chunk(voice_chunk_16k(8_000)),
                ScriptedCaptureStep::Fail("Dispositivo PulseAudio desconectado"),
            ],
        );
        let controller = ScriptedController::new(vec![None, None, Some(SessionCommand::Stop)]);
        let (transcriber, received) = FakeTranscriber::succeeding("unused", "es");
        let (progress, events) = ProgressSpy::new();
        let repo = SqliteTranscriptRepository::new(Database::open_in_memory()?);

        let mut orchestrator =
            IngestionOrchestrator::new(capturer, transcriber, controller, progress, repo);
        let err = orchestrator.run(&base_config(false)).await.unwrap_err();

        assert!(err.to_string().contains("PulseAudio desconectado"));
        assert!(received.lock().unwrap().is_empty());
        assert!(events.lock().unwrap().is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn bad_path_transcriber_error_stops_progress_with_failure() -> Result<()> {
        let capturer = FakeCapturer::new(
            "system",
            vec![ScriptedCaptureStep::Chunk(voice_chunk_16k(16_000))],
        );
        let controller = ScriptedController::new(vec![None, Some(SessionCommand::Stop)]);
        let (transcriber, _) = FakeTranscriber::failing("Modelo corrupto");
        let (progress, events) = ProgressSpy::new();
        let repo = SqliteTranscriptRepository::new(Database::open_in_memory()?);

        let mut orchestrator =
            IngestionOrchestrator::new(capturer, transcriber, controller, progress, repo);
        let err = orchestrator.run(&base_config(false)).await.unwrap_err();

        assert!(err.to_string().contains("Modelo corrupto"));
        assert_eq!(
            *events.lock().unwrap(),
            vec![ProgressEvent::Started, ProgressEvent::Failed]
        );
        Ok(())
    }

    #[tokio::test]
    async fn bad_path_repository_error_propagates_cleanly() -> Result<()> {
        let capturer = FakeCapturer::new(
            "system",
            vec![ScriptedCaptureStep::Chunk(voice_chunk_16k(16_000))],
        );
        let controller = ScriptedController::new(vec![None, Some(SessionCommand::Stop)]);
        let (transcriber, _) = FakeTranscriber::succeeding("[00:00:00] Texto", "es");
        let (progress, events) = ProgressSpy::new();

        let mut orchestrator = IngestionOrchestrator::new(
            capturer,
            transcriber,
            controller,
            progress,
            FailingRepository,
        );
        let err = orchestrator.run(&base_config(false)).await.unwrap_err();

        assert!(err.to_string().contains("SQLite disk full"));
        assert_eq!(
            *events.lock().unwrap(),
            vec![ProgressEvent::Started, ProgressEvent::Succeeded]
        );
        Ok(())
    }

    #[tokio::test]
    async fn handles_idle_none_chunks_without_stopping_until_user_stops() -> Result<()> {
        let capturer = FakeCapturer::new(
            "system",
            vec![
                ScriptedCaptureStep::Empty,
                ScriptedCaptureStep::Empty,
                ScriptedCaptureStep::Chunk(voice_chunk_16k(16_000)),
                ScriptedCaptureStep::Empty,
            ],
        );
        let controller = ScriptedController::new(vec![
            None,
            None,
            None,
            None,
            Some(SessionCommand::Stop),
        ]);
        let (transcriber, received) = FakeTranscriber::succeeding("[00:00:00] Voz tardía", "es");
        let (progress, _) = ProgressSpy::new();
        let repo = SqliteTranscriptRepository::new(Database::open_in_memory()?);

        let mut orchestrator =
            IngestionOrchestrator::new(capturer, transcriber, controller, progress, repo);
        let outcome = orchestrator.run(&base_config(false)).await?;

        assert!(matches!(outcome, IngestionOutcome::Completed { .. }));
        assert_eq!(*received.lock().unwrap(), vec![16_000]);
        Ok(())
    }

    #[tokio::test]
    async fn bad_path_run_for_missing_wav_file_returns_error() -> Result<()> {
        let capturer = FakeCapturer::new("wav", vec![]);
        let controller = ScriptedController::new(vec![]);
        let (transcriber, received) = FakeTranscriber::succeeding("unused", "es");
        let (progress, events) = ProgressSpy::new();
        let repo = SqliteTranscriptRepository::new(Database::open_in_memory()?);

        let mut orchestrator =
            IngestionOrchestrator::new(capturer, transcriber, controller, progress, repo);
        let missing = PathBuf::from("/tmp/vox_pipe_definitely_missing_file.wav");
        let err = orchestrator
            .run_for_wav_file(&base_config(false), &missing)
            .await
            .unwrap_err();

        assert!(err.to_string().contains("No se pudo abrir el archivo WAV"));
        assert!(received.lock().unwrap().is_empty());
        assert!(events.lock().unwrap().is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn happy_path_run_for_existing_wav_file_transcribes_and_persists() -> Result<()> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let wav_path = std::env::temp_dir().join(format!("vox_pipe_existing_{nanos}.wav"));
        {
            let mut recorder = WavStreamRecorder::create(&wav_path, SilenceTrimConfig::disabled(0.01))?;
            recorder.push_chunk(&voice_chunk_16k(16_000))?;
            recorder.finish()?;
        }

        let capturer = FakeCapturer::new("wav", vec![]);
        let controller = ScriptedController::new(vec![]);
        let (transcriber, received) =
            FakeTranscriber::succeeding("[00:00:00] Desde archivo", "es");
        let (progress, events) = ProgressSpy::new();
        let repo = SqliteTranscriptRepository::new(Database::open_in_memory()?);

        let mut orchestrator =
            IngestionOrchestrator::new(capturer, transcriber, controller, progress, repo);
        let outcome = orchestrator
            .run_for_wav_file(&base_config(false), &wav_path)
            .await?;
        std::fs::remove_file(&wav_path)?;

        assert!(matches!(outcome, IngestionOutcome::Completed { .. }));
        assert_eq!(*received.lock().unwrap(), vec![16_000]);
        assert_eq!(
            *events.lock().unwrap(),
            vec![ProgressEvent::Started, ProgressEvent::Succeeded]
        );
        Ok(())
    }
}
