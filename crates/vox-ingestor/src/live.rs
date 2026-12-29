use anyhow::Result;
use std::io::{self, Write};
use std::time::Duration;
use tracing::{info, warn};
use vox_core::domain::{AudioCapturer, AudioChunk, NewTranscript, Transcriber, TranscriptionResult};
use vox_core::dsp::{downmix_to_mono, is_silence, MonoResampler, TARGET_SAMPLE_RATE};
use vox_core::JobType;

use crate::control::{SessionCommand, SessionControl};
use crate::presenter::{derive_title, format_duration_hms};
use crate::repository::{PersistedIngestion, TranscriptRepository};
use crate::source::CaptureSource;

#[derive(Debug, Clone)]
pub struct LiveConfig {
    pub title: Option<String>,
    pub context: Option<String>,
    pub source: CaptureSource,
    pub profile_name: String,
    pub translate_to: Option<String>,
    pub save_note: bool,
    pub silence_rms_threshold: f32,
    pub pause_flush_ms: u64,
    pub min_speech_ms: u64,
    pub max_segment_ms: u64,
    pub idle_poll_interval: Duration,
}

#[derive(Debug, Clone)]
pub enum LiveOutcome {
    LiveOnly {
        total_duration_s: i64,
        transcribed_segments: usize,
        detected_lang: Option<String>,
    },
    EmptyLive {
        total_duration_s: i64,
    },
    Saved {
        title: String,
        context: Option<String>,
        profile_name: String,
        source_app: String,
        transcription: TranscriptionResult,
        transcript_id: i64,
        job_id: i64,
        job_type: JobType,
    },
}

pub trait LiveOutput: Send {
    fn emit_segment(&mut self, text: &str);
}

pub struct ConsoleLiveOutput;

impl LiveOutput for ConsoleLiveOutput {
    fn emit_segment(&mut self, text: &str) {
        println!("{text}");
        let _ = io::stdout().flush();
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LiveSegment {
    pub start_offset_s: i64,
    pub samples: Vec<f32>,
}

pub struct LiveSegmenter {
    silence_threshold: f32,
    pause_flush_samples: usize,
    min_speech_samples: usize,
    max_segment_samples: usize,
    resampler: Option<MonoResampler>,
    session_elapsed_samples: usize,
    buffer: Vec<f32>,
    buffer_start_sample: Option<usize>,
    speech_samples_in_buffer: usize,
    trailing_silence_samples: usize,
}

impl LiveSegmenter {
    pub fn new(
        silence_threshold: f32,
        pause_flush_ms: u64,
        min_speech_ms: u64,
        max_segment_ms: u64,
    ) -> Self {
        Self {
            silence_threshold,
            pause_flush_samples: ms_to_samples(pause_flush_ms),
            min_speech_samples: ms_to_samples(min_speech_ms),
            max_segment_samples: ms_to_samples(max_segment_ms).max(16_000),
            resampler: None,
            session_elapsed_samples: 0,
            buffer: Vec::new(),
            buffer_start_sample: None,
            speech_samples_in_buffer: 0,
            trailing_silence_samples: 0,
        }
    }

    pub fn push_chunk(&mut self, chunk: &AudioChunk) -> Result<Vec<LiveSegment>> {
        if chunk.samples.is_empty() {
            return Ok(Vec::new());
        }

        let mono = downmix_to_mono(&chunk.samples, chunk.channels.max(1) as usize);
        let pcm_16khz = self.resample_to_16khz(chunk.sample_rate, &mono)?;
        Ok(self.ingest_mono_16khz(&pcm_16khz))
    }

    pub fn flush_remaining(&mut self) -> Result<Option<LiveSegment>> {
        if let Some(resampler) = self.resampler.as_mut() {
            let tail = resampler.flush()?;
            if !tail.is_empty() {
                let emitted = self.ingest_mono_16khz(&tail);
                if let Some(seg) = emitted.into_iter().next() {
                    return Ok(Some(seg));
                }
            }
        }
        Ok(self.take_buffer_if_valid())
    }

    pub fn total_duration_s(&self) -> i64 {
        (self.session_elapsed_samples as f64 / TARGET_SAMPLE_RATE as f64).round() as i64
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

    fn ingest_mono_16khz(&mut self, samples: &[f32]) -> Vec<LiveSegment> {
        let mut emitted = Vec::new();
        if samples.is_empty() {
            return emitted;
        }

        let chunk_start_sample = self.session_elapsed_samples;
        self.session_elapsed_samples += samples.len();

        let silent = is_silence(samples, self.silence_threshold);

        if silent {
            if self.buffer_start_sample.is_some() {
                self.trailing_silence_samples += samples.len();
                self.buffer.extend_from_slice(samples);
                if self.trailing_silence_samples >= self.pause_flush_samples {
                    if let Some(segment) = self.take_buffer_if_valid() {
                        emitted.push(segment);
                    }
                }
            }
            return emitted;
        }

        if self.buffer_start_sample.is_none() {
            self.buffer_start_sample = Some(chunk_start_sample);
        }
        self.trailing_silence_samples = 0;
        self.speech_samples_in_buffer += samples.len();
        self.buffer.extend_from_slice(samples);

        if self.buffer.len() >= self.max_segment_samples {
            if let Some(segment) = self.take_buffer_if_valid() {
                emitted.push(segment);
            }
        }

        emitted
    }

    fn take_buffer_if_valid(&mut self) -> Option<LiveSegment> {
        let start_sample = self.buffer_start_sample.take()?;
        let samples = std::mem::take(&mut self.buffer);
        let speech_samples = self.speech_samples_in_buffer;
        self.speech_samples_in_buffer = 0;
        self.trailing_silence_samples = 0;

        if speech_samples < self.min_speech_samples {
            return None;
        }

        let start_offset_s = (start_sample as f64 / TARGET_SAMPLE_RATE as f64).floor() as i64;
        Some(LiveSegment {
            start_offset_s,
            samples,
        })
    }
}

struct LiveSessionState {
    segments: Vec<String>,
    detected_lang: Option<String>,
}

impl LiveSessionState {
    fn new() -> Self {
        Self {
            segments: Vec::new(),
            detected_lang: None,
        }
    }

    fn record(&mut self, shifted_text: String, lang: String) {
        if self.detected_lang.is_none() && !lang.trim().is_empty() {
            self.detected_lang = Some(lang);
        }
        self.segments.push(shifted_text);
    }

    fn merge_text(&self) -> String {
        self.segments.join("\n")
    }
}

pub struct LiveOrchestrator<C, T, S, O, R> {
    capturer: C,
    transcriber: T,
    controller: S,
    output: O,
    repository: R,
}

impl<C, T, S, O, R> LiveOrchestrator<C, T, S, O, R>
where
    C: AudioCapturer,
    T: Transcriber,
    S: SessionControl,
    O: LiveOutput,
    R: TranscriptRepository,
{
    pub fn new(
        capturer: C,
        transcriber: T,
        controller: S,
        output: O,
        repository: R,
    ) -> Self {
        Self {
            capturer,
            transcriber,
            controller,
            output,
            repository,
        }
    }

    pub async fn run(&mut self, config: &LiveConfig) -> Result<LiveOutcome> {
        let mut segmenter = LiveSegmenter::new(
            config.silence_rms_threshold,
            config.pause_flush_ms,
            config.min_speech_ms,
            config.max_segment_ms,
        );
        let mut state = LiveSessionState::new();

        self.stream_until_stopped(config, &mut segmenter, &mut state)
            .await?;

        if let Some(remaining) = segmenter.flush_remaining()? {
            self.transcribe_and_emit_segment(&remaining, &mut state)
                .await?;
        }

        let total_duration_s = segmenter.total_duration_s();

        if !config.save_note {
            return Ok(LiveOutcome::LiveOnly {
                total_duration_s,
                transcribed_segments: state.segments.len(),
                detected_lang: state.detected_lang,
            });
        }

        let merged_text = state.merge_text();
        if merged_text.trim().is_empty() {
            return Ok(LiveOutcome::EmptyLive { total_duration_s });
        }

        let detected_lang = state.detected_lang.unwrap_or_else(|| "es".to_string());
        let transcription = TranscriptionResult {
            detected_lang,
            text: merged_text,
            audio_duration_s: total_duration_s,
        };

        let (title, normalized_context, persisted) =
            self.persist_merged_transcript(config, &transcription)?;

        Ok(LiveOutcome::Saved {
            title,
            context: normalized_context,
            profile_name: config.profile_name.clone(),
            source_app: config.source.label(),
            transcription,
            transcript_id: persisted.transcript_id,
            job_id: persisted.job_id,
            job_type: persisted.job_type,
        })
    }

    async fn stream_until_stopped(
        &mut self,
        config: &LiveConfig,
        segmenter: &mut LiveSegmenter,
        state: &mut LiveSessionState,
    ) -> Result<()> {
        let mut paused = false;

        info!(
            source = %self.capturer.source_name(),
            save_note = config.save_note,
            "Transcripción en tiempo real iniciada. Comandos: 'p' pausar/reanudar, 'q' o Ctrl+C finalizar."
        );

        loop {
            if self.apply_pending_commands(&mut paused) {
                break;
            }

            match self.capturer.read_chunk()? {
                Some(chunk) => {
                    if paused {
                        continue;
                    }
                    let ready_segments = segmenter.push_chunk(&chunk)?;
                    for segment in ready_segments {
                        self.transcribe_and_emit_segment(&segment, state).await?;
                    }
                }
                None => {
                    if !config.idle_poll_interval.is_zero() {
                        tokio::time::sleep(config.idle_poll_interval).await;
                    }
                }
            }
        }

        Ok(())
    }

    fn apply_pending_commands(&mut self, paused: &mut bool) -> bool {
        while let Some(command) = self.controller.poll_command() {
            match command {
                SessionCommand::Pause => {
                    *paused = true;
                    info!("Transcripción en vivo en pausa");
                }
                SessionCommand::Resume => {
                    *paused = false;
                    info!("Transcripción en vivo reanudada");
                }
                SessionCommand::Stop => {
                    info!("Finalización solicitada por el usuario; cerrando sesión en vivo");
                    return true;
                }
            }
        }
        false
    }

    async fn transcribe_and_emit_segment(
        &mut self,
        segment: &LiveSegment,
        state: &mut LiveSessionState,
    ) -> Result<()> {
        let result = self.transcriber.transcribe(&segment.samples).await?;
        let trimmed = result.text.trim();
        if trimmed.is_empty() {
            warn!("Segmento en vivo sin texto reconocible");
            return Ok(());
        }

        let shifted = shift_transcript_timestamps(trimmed, segment.start_offset_s);
        self.output.emit_segment(&shifted);
        state.record(shifted, result.detected_lang);
        Ok(())
    }

    fn persist_merged_transcript(
        &self,
        config: &LiveConfig,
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
}

pub fn shift_transcript_timestamps(text: &str, offset_seconds: i64) -> String {
    text.lines()
        .map(|line| shift_single_line_timestamp(line, offset_seconds))
        .collect::<Vec<_>>()
        .join("\n")
}

fn shift_single_line_timestamp(line: &str, offset_seconds: i64) -> String {
    let trimmed = line.trim();
    if let Some(rest) = trimmed.strip_prefix('[') {
        if let Some(close_idx) = rest.find(']') {
            let ts_str = &rest[..close_idx];
            if let Some(base_seconds) = parse_hms_seconds(ts_str) {
                let shifted_hms = format_duration_hms(base_seconds + offset_seconds.max(0));
                let after = rest[close_idx + 1..].trim_start();
                return format!("[{shifted_hms}] {after}");
            }
        }
    }
    if trimmed.is_empty() {
        String::new()
    } else {
        format!("[{}] {}", format_duration_hms(offset_seconds.max(0)), trimmed)
    }
}

fn parse_hms_seconds(ts: &str) -> Option<i64> {
    let mut parts = ts.split(':');
    let hours: i64 = parts.next()?.parse().ok()?;
    let minutes: i64 = parts.next()?.parse().ok()?;
    let seconds: i64 = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some(hours * 3_600 + minutes * 60 + seconds)
}

fn ms_to_samples(ms: u64) -> usize {
    ((TARGET_SAMPLE_RATE as u64 * ms) / 1_000) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::anyhow;
    use async_trait::async_trait;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};
    use vox_core::Database;

    use crate::repository::SqliteTranscriptRepository;

    enum ScriptedStep {
        Chunk(AudioChunk),
        Empty,
        Fail(&'static str),
    }

    struct FakeCapturer {
        steps: VecDeque<ScriptedStep>,
    }

    impl FakeCapturer {
        fn new(steps: Vec<ScriptedStep>) -> Self {
            Self {
                steps: steps.into(),
            }
        }
    }

    impl AudioCapturer for FakeCapturer {
        fn source_name(&self) -> &str {
            "system"
        }

        fn read_chunk(&mut self) -> Result<Option<AudioChunk>> {
            match self.steps.pop_front() {
                Some(ScriptedStep::Chunk(chunk)) => Ok(Some(chunk)),
                Some(ScriptedStep::Empty) | None => Ok(None),
                Some(ScriptedStep::Fail(msg)) => Err(anyhow!(msg)),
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

    struct QueuedTranscriber {
        responses: Mutex<VecDeque<Result<TranscriptionResult>>>,
        call_count: Arc<Mutex<usize>>,
    }

    impl QueuedTranscriber {
        fn new(responses: Vec<Result<TranscriptionResult>>) -> (Self, Arc<Mutex<usize>>) {
            let calls = Arc::new(Mutex::new(0));
            (
                Self {
                    responses: Mutex::new(responses.into()),
                    call_count: Arc::clone(&calls),
                },
                calls,
            )
        }
    }

    #[async_trait]
    impl Transcriber for QueuedTranscriber {
        async fn transcribe(&self, _pcm_16khz_mono: &[f32]) -> Result<TranscriptionResult> {
            *self.call_count.lock().unwrap() += 1;
            self.responses
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| Err(anyhow!("Unexpected transcribe call")))
        }
    }

    struct OutputSpy {
        emitted: Arc<Mutex<Vec<String>>>,
    }

    impl OutputSpy {
        fn new() -> (Self, Arc<Mutex<Vec<String>>>) {
            let emitted = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    emitted: Arc::clone(&emitted),
                },
                emitted,
            )
        }
    }

    impl LiveOutput for OutputSpy {
        fn emit_segment(&mut self, text: &str) {
            self.emitted.lock().unwrap().push(text.to_string());
        }
    }

    struct RepoSpy {
        inner: SqliteTranscriptRepository,
        saved_count: Arc<Mutex<usize>>,
    }

    impl RepoSpy {
        fn new() -> Result<(Self, Arc<Mutex<usize>>)> {
            let count = Arc::new(Mutex::new(0));
            Ok((
                Self {
                    inner: SqliteTranscriptRepository::new(Database::open_in_memory()?),
                    saved_count: Arc::clone(&count),
                },
                count,
            ))
        }
    }

    impl TranscriptRepository for RepoSpy {
        fn save_and_enqueue(
            &self,
            transcript: &NewTranscript,
            translate_to: Option<&str>,
        ) -> Result<PersistedIngestion> {
            *self.saved_count.lock().unwrap() += 1;
            self.inner.save_and_enqueue(transcript, translate_to)
        }
    }

    fn voice_chunk(seconds: usize) -> AudioChunk {
        AudioChunk {
            sample_rate: 16_000,
            channels: 1,
            samples: vec![0.4; seconds * 16_000],
        }
    }

    fn silence_chunk(seconds: usize) -> AudioChunk {
        AudioChunk {
            sample_rate: 16_000,
            channels: 1,
            samples: vec![0.0; seconds * 16_000],
        }
    }

    fn base_live_config(save_note: bool) -> LiveConfig {
        LiveConfig {
            title: None,
            context: Some("Filosofia".to_string()),
            source: CaptureSource::System,
            profile_name: "clase".to_string(),
            translate_to: None,
            save_note,
            silence_rms_threshold: 0.01,
            pause_flush_ms: 800,
            min_speech_ms: 500,
            max_segment_ms: 10_000,
            idle_poll_interval: Duration::ZERO,
        }
    }

    #[test]
    fn shifts_timestamps_preserving_real_session_clock() {
        let raw = "[00:00:00] Primera frase\n[00:00:04] Segunda frase";
        let shifted = shift_transcript_timestamps(raw, 1_205);
        assert_eq!(
            shifted,
            "[00:20:05] Primera frase\n[00:20:09] Segunda frase"
        );
    }

    #[tokio::test]
    async fn happy_path_live_without_save_note_streams_only_and_never_writes_db() -> Result<()> {
        let capturer = FakeCapturer::new(vec![
            ScriptedStep::Chunk(voice_chunk(2)),
            ScriptedStep::Chunk(silence_chunk(1)),
            ScriptedStep::Chunk(voice_chunk(2)),
        ]);
        let controller = ScriptedController::new(vec![
            None,
            None,
            None,
            Some(SessionCommand::Stop),
        ]);
        let (transcriber, calls) = QueuedTranscriber::new(vec![
            Ok(TranscriptionResult {
                detected_lang: "es".to_string(),
                text: "[00:00:00] Hola en vivo".to_string(),
                audio_duration_s: 2,
            }),
            Ok(TranscriptionResult {
                detected_lang: "es".to_string(),
                text: "[00:00:00] Segundo bloque".to_string(),
                audio_duration_s: 2,
            }),
        ]);
        let (output, emitted) = OutputSpy::new();
        let (repo, saved_count) = RepoSpy::new()?;

        let mut orchestrator =
            LiveOrchestrator::new(capturer, transcriber, controller, output, repo);
        let outcome = orchestrator.run(&base_live_config(false)).await?;

        assert!(matches!(
            outcome,
            LiveOutcome::LiveOnly {
                transcribed_segments: 2,
                ..
            }
        ));
        assert_eq!(*calls.lock().unwrap(), 2);
        assert_eq!(*saved_count.lock().unwrap(), 0);
        assert_eq!(
            *emitted.lock().unwrap(),
            vec![
                "[00:00:00] Hola en vivo".to_string(),
                "[00:00:03] Segundo bloque".to_string()
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn happy_path_live_with_save_note_merges_segments_and_timestamps_without_retranscribing(
    ) -> Result<()> {
        let mut steps = vec![
            ScriptedStep::Chunk(voice_chunk(2)),
            ScriptedStep::Chunk(silence_chunk(1)),
        ];
        let mut polls = vec![None, None];

        for _ in 0..20 {
            steps.push(ScriptedStep::Chunk(silence_chunk(1)));
            polls.push(None);
        }

        steps.push(ScriptedStep::Chunk(voice_chunk(2)));
        polls.push(None);
        polls.push(Some(SessionCommand::Stop));

        let capturer = FakeCapturer::new(steps);
        let controller = ScriptedController::new(polls);
        let (transcriber, calls) = QueuedTranscriber::new(vec![
            Ok(TranscriptionResult {
                detected_lang: "es".to_string(),
                text: "[00:00:00] Antes del descanso".to_string(),
                audio_duration_s: 2,
            }),
            Ok(TranscriptionResult {
                detected_lang: "es".to_string(),
                text: "[00:00:01] Después del descanso".to_string(),
                audio_duration_s: 2,
            }),
        ]);
        let (output, emitted) = OutputSpy::new();
        let (repo, saved_count) = RepoSpy::new()?;

        let mut config = base_live_config(true);
        config.translate_to = Some("en".to_string());

        let mut orchestrator =
            LiveOrchestrator::new(capturer, transcriber, controller, output, repo);
        let outcome = orchestrator.run(&config).await?;

        assert_eq!(*calls.lock().unwrap(), 2);
        assert_eq!(*saved_count.lock().unwrap(), 1);
        assert_eq!(emitted.lock().unwrap().len(), 2);

        match outcome {
            LiveOutcome::Saved {
                transcription,
                job_type,
                ..
            } => {
                assert_eq!(job_type, JobType::Translate);
                assert_eq!(
                    transcription.text,
                    "[00:00:00] Antes del descanso\n[00:00:24] Después del descanso"
                );
            }
            other => panic!("Esperaba Saved, obtuve {other:?}"),
        }
        Ok(())
    }

    #[tokio::test]
    async fn edge_case_only_silence_with_save_note_returns_empty_live_without_touching_db(
    ) -> Result<()> {
        let capturer = FakeCapturer::new(vec![
            ScriptedStep::Chunk(silence_chunk(2)),
            ScriptedStep::Empty,
        ]);
        let controller = ScriptedController::new(vec![None, None, Some(SessionCommand::Stop)]);
        let (transcriber, calls) = QueuedTranscriber::new(vec![]);
        let (output, emitted) = OutputSpy::new();
        let (repo, saved_count) = RepoSpy::new()?;

        let mut orchestrator =
            LiveOrchestrator::new(capturer, transcriber, controller, output, repo);
        let outcome = orchestrator.run(&base_live_config(true)).await?;

        assert!(matches!(outcome, LiveOutcome::EmptyLive { .. }));
        assert_eq!(*calls.lock().unwrap(), 0);
        assert_eq!(*saved_count.lock().unwrap(), 0);
        assert!(emitted.lock().unwrap().is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn edge_case_pause_and_resume_skips_paused_audio_in_live_mode() -> Result<()> {
        let capturer = FakeCapturer::new(vec![
            ScriptedStep::Chunk(voice_chunk(2)),
            ScriptedStep::Chunk(voice_chunk(2)),
            ScriptedStep::Chunk(silence_chunk(1)),
        ]);
        let controller = ScriptedController::new(vec![
            Some(SessionCommand::Pause),
            None,
            Some(SessionCommand::Resume),
            None,
            None,
            Some(SessionCommand::Stop),
        ]);
        let (transcriber, calls) = QueuedTranscriber::new(vec![Ok(TranscriptionResult {
            detected_lang: "es".to_string(),
            text: "[00:00:00] Solo tras reanudar".to_string(),
            audio_duration_s: 2,
        })]);
        let (output, emitted) = OutputSpy::new();
        let (repo, _) = RepoSpy::new()?;

        let mut orchestrator =
            LiveOrchestrator::new(capturer, transcriber, controller, output, repo);
        let outcome = orchestrator.run(&base_live_config(true)).await?;

        assert!(matches!(outcome, LiveOutcome::Saved { .. }));
        assert_eq!(*calls.lock().unwrap(), 1);
        assert_eq!(
            *emitted.lock().unwrap(),
            vec!["[00:00:00] Solo tras reanudar".to_string()]
        );
        Ok(())
    }

    #[tokio::test]
    async fn bad_path_capturer_or_transcriber_error_aborts_without_saving_to_db() -> Result<()> {
        let capturer = FakeCapturer::new(vec![ScriptedStep::Fail("Audio perdido")]);
        let controller = ScriptedController::new(vec![None, Some(SessionCommand::Stop)]);
        let (transcriber, _) = QueuedTranscriber::new(vec![]);
        let (output, _) = OutputSpy::new();
        let (repo, saved_count) = RepoSpy::new()?;

        let mut orch = LiveOrchestrator::new(capturer, transcriber, controller, output, repo);
        let err = orch.run(&base_live_config(true)).await.unwrap_err();
        assert!(err.to_string().contains("Audio perdido"));
        assert_eq!(*saved_count.lock().unwrap(), 0);

        let capturer2 = FakeCapturer::new(vec![
            ScriptedStep::Chunk(voice_chunk(2)),
            ScriptedStep::Chunk(silence_chunk(1)),
        ]);
        let controller2 = ScriptedController::new(vec![None, None, Some(SessionCommand::Stop)]);
        let (transcriber2, _) = QueuedTranscriber::new(vec![Err(anyhow!("Whisper OOM"))]);
        let (output2, _) = OutputSpy::new();
        let (repo2, saved_count2) = RepoSpy::new()?;

        let mut orch2 = LiveOrchestrator::new(capturer2, transcriber2, controller2, output2, repo2);
        let err2 = orch2.run(&base_live_config(true)).await.unwrap_err();
        assert!(err2.to_string().contains("Whisper OOM"));
        assert_eq!(*saved_count2.lock().unwrap(), 0);
        Ok(())
    }
}
