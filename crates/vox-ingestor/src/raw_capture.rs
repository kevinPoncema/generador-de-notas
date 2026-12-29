use anyhow::Result;
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tracing::info;
use vox_core::{AudioCapturer, NewRecording, TranscribeJobOptions};

use crate::control::{SessionCommand, SessionControl};
use crate::recorder::{RawWavRecorder, SilenceTrimConfig};
use crate::repository::RecordingRepository;
use crate::source::CaptureSource;

#[derive(Debug, Clone)]
pub struct RawCaptureConfig {
    pub title: Option<String>,
    pub context: Option<String>,
    pub source: CaptureSource,
    pub profile_name: String,
    pub audio_dir: PathBuf,
    pub keep_audio: Option<PathBuf>,
    pub silence_trim: SilenceTrimConfig,
    pub auto_transcribe: bool,
    pub auto_note: bool,
    pub language: Option<String>,
    pub translate_to: Option<String>,
    pub idle_poll_interval: Duration,
}

#[derive(Debug, Clone)]
pub enum RawCaptureOutcome {
    EmptyAudio {
        trimmed_silence_s: f64,
        total_captured_s: f64,
    },
    Saved {
        recording_id: i64,
        title: String,
        context: Option<String>,
        profile_name: String,
        source_app: String,
        audio_path: PathBuf,
        sample_rate: u32,
        channels: u16,
        duration_s: i64,
        file_size_bytes: i64,
        trimmed_silence_s: f64,
        paused_discarded_s: f64,
        transcribe_job_id: Option<i64>,
        auto_note: bool,
    },
}

/// Orquestador de captura cruda en alta calidad (WAV nativo 48 kHz estéreo 16-bit).
///
/// No carga whisper.cpp ni sintetiza notas; solo guarda el artefacto de audio y,
/// si el usuario lo solicita explícitamente, encola el trabajo `TRANSCRIBE`.
pub struct RawCaptureOrchestrator<C, S, R> {
    capturer: C,
    controller: S,
    repository: R,
}

impl<C, S, R> RawCaptureOrchestrator<C, S, R>
where
    C: AudioCapturer,
    S: SessionControl,
    R: RecordingRepository,
{
    pub fn new(capturer: C, controller: S, repository: R) -> Self {
        Self {
            capturer,
            controller,
            repository,
        }
    }

    pub fn run(&mut self, config: &RawCaptureConfig) -> Result<RawCaptureOutcome> {
        let target_path = resolve_archive_audio_path(config);
        let mut recorder = RawWavRecorder::new(&target_path, config.silence_trim);
        let mut paused = false;

        info!(
            source = %self.capturer.source_name(),
            output = %target_path.display(),
            trim_silence = config.silence_trim.enabled,
            auto_transcribe = config.auto_transcribe || config.auto_note,
            auto_note = config.auto_note,
            "Grabación HQ iniciada. Comandos: 'p' pausar/reanudar, 'q' o Ctrl+C finalizar."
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
            if target_path.exists() {
                let _ = std::fs::remove_file(&target_path);
            }
            return Err(err);
        }

        let finished = recorder.finish()?;
        if finished.stats.kept_frames == 0 || !finished.wav_path.exists() {
            return Ok(RawCaptureOutcome::EmptyAudio {
                trimmed_silence_s: finished.stats.trimmed_silence_duration_s(),
                total_captured_s: finished.stats.total_duration_s(),
            });
        }

        let source_app = config.source.label();
        let title = config
            .title
            .as_deref()
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| default_recording_title(&config.profile_name, &source_app));
        let context = config
            .context
            .as_deref()
            .map(str::trim)
            .filter(|c| !c.is_empty())
            .map(str::to_string);

        let duration_s = finished.stats.kept_duration_s().round().max(1.0) as i64;
        let recording_id = self.repository.save_recording(&NewRecording {
            title: title.clone(),
            context: context.clone(),
            source_app: source_app.clone(),
            profile: config.profile_name.clone(),
            audio_path: finished.wav_path.display().to_string(),
            sample_rate: finished.sample_rate,
            channels: finished.channels,
            bits_per_sample: finished.bits_per_sample,
            duration_s,
            file_size_bytes: finished.file_size_bytes,
        })?;

        let should_transcribe = config.auto_transcribe || config.auto_note;
        let transcribe_job_id = if should_transcribe {
            let lang = config
                .language
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let opts = TranscribeJobOptions {
                language: lang,
                auto_note: config.auto_note,
                translate_to: config.translate_to.clone(),
                profile: Some(config.profile_name.clone()),
                context: context.clone(),
            };
            Some(self.repository.enqueue_transcribe_job(recording_id, &opts)?)
        } else {
            None
        };

        Ok(RawCaptureOutcome::Saved {
            recording_id,
            title,
            context,
            profile_name: config.profile_name.clone(),
            source_app,
            audio_path: finished.wav_path,
            sample_rate: finished.sample_rate,
            channels: finished.channels,
            duration_s,
            file_size_bytes: finished.file_size_bytes,
            trimmed_silence_s: finished.stats.trimmed_silence_duration_s(),
            paused_discarded_s: finished.stats.paused_discarded_duration_s(),
            transcribe_job_id,
            auto_note: config.auto_note,
        })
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
                    info!("Finalización solicitada por el usuario; guardando audio crudo");
                    return true;
                }
            }
        }
        false
    }
}

pub fn resolve_archive_audio_path(config: &RawCaptureConfig) -> PathBuf {
    if let Some(explicit) = config.keep_audio.as_deref() {
        return explicit.to_path_buf();
    }

    let label = config
        .title
        .as_deref()
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .unwrap_or(&config.profile_name);
    let slug = slugify_filename(label);
    let epoch_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let stamp = format_utc_compact(epoch_secs);
    let filename = format!("{stamp}_{slug}.wav");
    config.audio_dir.join(filename)
}

pub fn default_recording_title(profile_name: &str, source_app: &str) -> String {
    let epoch_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (y, m, d, hh, mm) = civil_datetime_from_epoch(epoch_secs);
    let profile_cap = capitalize_first(profile_name);
    format!("{profile_cap} ({source_app}) · {y:04}-{m:02}-{d:02} {hh:02}:{mm:02}")
}

fn capitalize_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}

fn slugify_filename(input: &str) -> String {
    let mut out = String::new();
    let mut last_dash = false;
    for ch in input.chars().flat_map(|c| c.to_lowercase()) {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            last_dash = false;
        } else if !last_dash && !out.is_empty() {
            out.push('-');
            last_dash = true;
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "grabacion".to_string()
    } else {
        trimmed.chars().take(48).collect()
    }
}

fn format_utc_compact(epoch_secs: u64) -> String {
    let (y, m, d, hh, mm) = civil_datetime_from_epoch(epoch_secs);
    let ss = epoch_secs % 60;
    format!("{y:04}{m:02}{d:02}_{hh:02}{mm:02}{ss:02}")
}

fn civil_datetime_from_epoch(epoch_secs: u64) -> (i64, u32, u32, u32, u32) {
    let days = (epoch_secs / 86_400) as i64;
    let secs_of_day = epoch_secs % 86_400;
    let hour = (secs_of_day / 3_600) as u32;
    let minute = ((secs_of_day % 3_600) / 60) as u32;

    // Howard Hinnant's civil_from_days
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = if m <= 2 { y + 1 } else { y };
    (year, m, d, hour, minute)
}

pub fn format_bytes(bytes: i64) -> String {
    let b = bytes.max(0) as f64;
    if b < 1024.0 {
        format!("{bytes} B")
    } else if b < 1024.0 * 1024.0 {
        format!("{:.1} KB", b / 1024.0)
    } else if b < 1024.0 * 1024.0 * 1024.0 {
        format!("{:.2} MB", b / (1024.0 * 1024.0))
    } else {
        format!("{:.2} GB", b / (1024.0 * 1024.0 * 1024.0))
    }
}

pub fn format_raw_capture_summary(outcome: &RawCaptureOutcome) -> String {
    match outcome {
        RawCaptureOutcome::EmptyAudio {
            trimmed_silence_s,
            total_captured_s,
        } => format!(
            "No se guardó audio útil (capturado: {total_captured_s:.1}s, silencio recortado: {trimmed_silence_s:.1}s)."
        ),
        RawCaptureOutcome::Saved {
            recording_id,
            title,
            context,
            profile_name,
            source_app,
            audio_path,
            sample_rate,
            channels,
            duration_s,
            file_size_bytes,
            trimmed_silence_s,
            paused_discarded_s,
            transcribe_job_id,
            auto_note,
        } => {
            let ch_label = if *channels == 1 {
                "Mono"
            } else if *channels == 2 {
                "Estéreo"
            } else {
                "Multicanal"
            };
            let mut lines = vec![
                "==================================================".to_string(),
                "         GRABACIÓN GUARDADA (AUDIO CRUDO)".to_string(),
                "==================================================".to_string(),
                format!("ID Grabación     : {recording_id}"),
                format!("Título           : {title}"),
                format!("Perfil           : {profile_name}"),
                format!("Fuente           : {source_app}"),
            ];
            if let Some(ctx) = context {
                lines.push(format!("Contexto         : {ctx}"));
            }
            lines.push(format!(
                "Calidad          : {} Hz · {} · 16-bit WAV",
                sample_rate, ch_label
            ));
            lines.push(format!("Duración         : {} s", duration_s));
            lines.push(format!("Tamaño           : {}", format_bytes(*file_size_bytes)));
            if *trimmed_silence_s >= 1.0 {
                lines.push(format!("Silencio recort. : {:.1} s", trimmed_silence_s));
            }
            if *paused_discarded_s >= 1.0 {
                lines.push(format!("Tiempo en pausa  : {:.1} s", paused_discarded_s));
            }
            lines.push(format!("Archivo          : {}", audio_path.display()));
            match transcribe_job_id {
                Some(jid) if *auto_note => {
                    lines.push(format!(
                        "Siguiente paso   : Job TRANSCRIBE #{jid} encolado (+ auto-nota)"
                    ));
                }
                Some(jid) => {
                    lines.push(format!(
                        "Siguiente paso   : Job TRANSCRIBE #{jid} encolado"
                    ));
                }
                None => {
                    lines.push(
                        "Siguiente paso   : Listo para escuchar o pedir transcripción/nota desde vox-ui"
                            .to_string(),
                    );
                }
            }
            lines.push("==================================================".to_string());
            lines.join("\n")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use vox_core::{AudioChunk, Database};

    use crate::repository::SqliteTranscriptRepository;

    struct FakeCapturer {
        steps: VecDeque<AudioChunk>,
    }

    impl AudioCapturer for FakeCapturer {
        fn source_name(&self) -> &str {
            "system"
        }

        fn read_chunk(&mut self) -> Result<Option<AudioChunk>> {
            Ok(self.steps.pop_front())
        }
    }

    struct ScriptedController {
        polls: VecDeque<Option<SessionCommand>>,
    }

    impl SessionControl for ScriptedController {
        fn poll_command(&mut self) -> Option<SessionCommand> {
            self.polls.pop_front().unwrap_or(Some(SessionCommand::Stop))
        }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("vox_raw_cap_{tag}_{nanos}"))
    }

    #[test]
    fn saves_hq_stereo_48khz_wav_without_auto_enqueueing_by_default() -> Result<()> {
        let dir = temp_dir("default");
        let capturer = FakeCapturer {
            steps: vec![
                AudioChunk {
                    sample_rate: 48_000,
                    channels: 2,
                    samples: vec![0.25; 48_000 * 2],
                },
            ]
            .into(),
        };
        let controller = ScriptedController {
            polls: vec![None, Some(SessionCommand::Stop)].into(),
        };
        let db = Database::open_in_memory()?;
        let repo = SqliteTranscriptRepository::new(db);

        let mut orch = RawCaptureOrchestrator::new(capturer, controller, repo);
        let outcome = orch.run(&RawCaptureConfig {
            title: Some("Clase Audio HQ".to_string()),
            context: Some("Arquitectura".to_string()),
            source: CaptureSource::System,
            profile_name: "clase".to_string(),
            audio_dir: dir.clone(),
            keep_audio: None,
            silence_trim: SilenceTrimConfig::disabled(0.01),
            auto_transcribe: false,
            auto_note: false,
            language: Some("es".to_string()),
            translate_to: None,
            idle_poll_interval: Duration::ZERO,
        })?;

        match outcome {
            RawCaptureOutcome::Saved {
                audio_path,
                sample_rate,
                channels,
                file_size_bytes,
                transcribe_job_id,
                ..
            } => {
                assert_eq!(sample_rate, 48_000);
                assert_eq!(channels, 2);
                assert!(file_size_bytes > 100_000);
                assert!(transcribe_job_id.is_none());
                assert!(audio_path.exists());
            }
            other => panic!("Esperaba Saved, obtuve {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn auto_note_enqueues_transcribe_job_with_auto_note_flag() -> Result<()> {
        let dir = temp_dir("autonote");
        let capturer = FakeCapturer {
            steps: vec![AudioChunk {
                sample_rate: 48_000,
                channels: 2,
                samples: vec![0.3; 48_000],
            }]
            .into(),
        };
        let controller = ScriptedController {
            polls: vec![None, Some(SessionCommand::Stop)].into(),
        };
        let db = Database::open_in_memory()?;
        let repo = SqliteTranscriptRepository::new(db);

        let mut orch = RawCaptureOrchestrator::new(capturer, controller, repo);
        let outcome = orch.run(&RawCaptureConfig {
            title: Some("Reunion".to_string()),
            context: None,
            source: CaptureSource::App("chrome".to_string()),
            profile_name: "reunion".to_string(),
            audio_dir: dir.clone(),
            keep_audio: None,
            silence_trim: SilenceTrimConfig::disabled(0.01),
            auto_transcribe: false,
            auto_note: true,
            language: Some("es".to_string()),
            translate_to: None,
            idle_poll_interval: Duration::ZERO,
        })?;

        match outcome {
            RawCaptureOutcome::Saved {
                transcribe_job_id,
                auto_note,
                ..
            } => {
                assert!(transcribe_job_id.is_some());
                assert!(auto_note);
            }
            other => panic!("Esperaba Saved, obtuve {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn slugifies_and_formats_bytes() {
        assert_eq!(slugify_filename("Clase: Sistemas Distribuidos!"), "clase-sistemas-distribuidos");
        assert_eq!(format_bytes(2048), "2.0 KB");
    }
}
