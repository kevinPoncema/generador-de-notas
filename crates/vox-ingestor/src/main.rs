mod audio_file;
mod control;
mod live;
mod orchestrator;
mod presenter;
mod progress;
mod recorder;
mod repository;
mod source;
mod whisper;

#[cfg(target_os = "linux")]
mod linux_pulse;

#[cfg(target_os = "windows")]
mod windows_wasapi;

use anyhow::{anyhow, Result};
use clap::Parser;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;
use vox_core::domain::{AudioCapturer, AudioChunk, NewTranscript, TranscriptionResult};
use vox_core::{Database, Profile};

use crate::control::CliSessionController;
use crate::live::{ConsoleLiveOutput, LiveConfig, LiveOrchestrator, LiveOutcome};
use crate::orchestrator::{IngestionConfig, IngestionOrchestrator, IngestionOutcome};
use crate::presenter::{
    derive_title, format_completion_summary, format_duration_hms, format_transcript_list,
    format_transcript_view, CompletionSummaryInput,
};
use crate::progress::SimulatedProgressBar;
use crate::recorder::{RecordingStats, SilenceTrimConfig};
use crate::repository::{SqliteTranscriptRepository, TranscriptQuery, TranscriptRepository};
use crate::source::CaptureSource;
use crate::whisper::{WhisperConfig, WhisperTranscriber};

#[derive(Debug, Parser)]
#[command(
    name = "vox-ingestor",
    about = "Captura audio diferido (sistema completo o por app), recorta silencios opcionalmente, transcribe con whisper.cpp y consulta transcripciones guardadas"
)]
struct Cli {
    #[arg(long, alias = "app", default_value = "system")]
    source: String,

    #[arg(long, default_value = "clase")]
    profile: String,

    #[arg(long)]
    title: Option<String>,

    #[arg(long)]
    context: Option<String>,

    #[arg(long)]
    translate_to: Option<String>,

    #[arg(long, default_value_t = false)]
    trim_silence: bool,

    #[arg(long, alias = "mic", default_value_t = false)]
    with_mic: bool,

    #[arg(long, default_value_t = false)]
    live: bool,

    #[arg(long, alias = "generate-note", default_value_t = false)]
    save_note: bool,

    #[arg(long, default_value_t = 1500)]
    silence_margin_ms: u64,

    #[arg(long)]
    keep_audio: Option<PathBuf>,

    #[arg(long)]
    input_wav: Option<PathBuf>,

    #[arg(long, env = "WHISPER_MODEL_PATH", default_value = "./models/ggml-base.bin")]
    model_path: PathBuf,

    #[arg(long, default_value = "auto")]
    language: String,

    #[arg(long)]
    threads: Option<i32>,

    #[arg(long, env = "VOX_DB_PATH", default_value = "./data/vox_pipe.db")]
    db_path: PathBuf,

    #[arg(long, env = "VOX_PROFILES_DIR", default_value = "./profiles")]
    profiles_dir: PathBuf,

    #[arg(long, value_name = "ID")]
    show_transcript: Option<i64>,

    #[arg(long, default_value_t = false)]
    list_transcripts: bool,

    #[arg(long, default_value_t = 20)]
    list_limit: usize,

    #[arg(long, default_value_t = false)]
    dry_run: bool,
}

struct NoopCapturer;

impl AudioCapturer for NoopCapturer {
    fn source_name(&self) -> &str {
        "wav-file"
    }

    fn read_chunk(&mut self) -> Result<Option<AudioChunk>> {
        Ok(None)
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    init_runtime();

    let cli = Cli::parse();
    let db = Database::open(&cli.db_path)?;
    let repository = SqliteTranscriptRepository::new(db);

    if let Some(transcript_id) = cli.show_transcript {
        let output = render_transcript_by_id(&repository, transcript_id)?;
        println!("{output}");
        return Ok(());
    }

    if cli.list_transcripts {
        let output = render_recent_transcripts(&repository, cli.list_limit)?;
        println!("{output}");
        return Ok(());
    }

    let source = CaptureSource::from_str(&cli.source)?;
    let profile = Profile::load_by_name(&cli.profiles_dir, &cli.profile)?;

    if cli.dry_run {
        return run_dry_run(
            &repository,
            &source,
            &profile,
            cli.title.as_deref(),
            cli.context.as_deref(),
            cli.translate_to.as_deref(),
        );
    }

    if cli.live {
        let live_config = build_live_config(&cli, &source, &profile);
        let transcriber = build_transcriber(&cli)?;
        let capturer = build_platform_capturer(source, cli.with_mic)?;
        let controller = CliSessionController::spawn();
        let mut orchestrator = LiveOrchestrator::new(
            capturer,
            transcriber,
            controller,
            ConsoleLiveOutput,
            repository,
        );
        let outcome = orchestrator.run(&live_config).await?;
        report_live_outcome(outcome);
        return Ok(());
    }

    let config = build_ingestion_config(&cli, &source, &profile);
    let transcriber = build_transcriber(&cli)?;

    let outcome = if let Some(wav_path) = &cli.input_wav {
        let controller = CliSessionController::spawn();
        let progress = SimulatedProgressBar::new();
        let mut orchestrator =
            IngestionOrchestrator::new(NoopCapturer, transcriber, controller, progress, repository);
        orchestrator.run_for_wav_file(&config, wav_path).await?
    } else {
        let capturer = build_platform_capturer(source, cli.with_mic)?;
        let controller = CliSessionController::spawn();
        let progress = SimulatedProgressBar::new();
        let mut orchestrator =
            IngestionOrchestrator::new(capturer, transcriber, controller, progress, repository);
        orchestrator.run(&config).await?
    };

    report_outcome(outcome);
    Ok(())
}

fn init_runtime() {
    let _ = dotenvy::dotenv();
    let filter = EnvFilter::from_default_env()
        .add_directive("info".parse().expect("valid log directive"));
    tracing_subscriber::fmt().with_env_filter(filter).init();
}

fn render_transcript_by_id(query: &dyn TranscriptQuery, transcript_id: i64) -> Result<String> {
    let transcript = query
        .find_transcript(transcript_id)?
        .ok_or_else(|| anyhow!("No existe ninguna transcripción con ID {transcript_id}"))?;
    Ok(format_transcript_view(&transcript))
}

fn render_recent_transcripts(query: &dyn TranscriptQuery, limit: usize) -> Result<String> {
    let items = query.list_transcripts(limit)?;
    Ok(format_transcript_list(&items))
}

fn build_live_config(cli: &Cli, source: &CaptureSource, profile: &Profile) -> LiveConfig {
    LiveConfig {
        title: cli.title.clone(),
        context: cli.context.clone(),
        source: source.clone(),
        profile_name: profile.name.clone(),
        translate_to: cli.translate_to.clone(),
        save_note: cli.save_note,
        silence_rms_threshold: profile.audio.silence_threshold_rms,
        pause_flush_ms: 800,
        min_speech_ms: 500,
        max_segment_ms: 12_000,
        idle_poll_interval: Duration::from_millis(25),
    }
}

fn build_ingestion_config(
    cli: &Cli,
    source: &CaptureSource,
    profile: &Profile,
) -> IngestionConfig {
    IngestionConfig {
        title: cli.title.clone(),
        context: cli.context.clone(),
        source: source.clone(),
        profile_name: profile.name.clone(),
        translate_to: cli.translate_to.clone(),
        silence_trim: SilenceTrimConfig {
            enabled: cli.trim_silence,
            rms_threshold: profile.audio.silence_threshold_rms,
            max_trailing_silence_ms: cli.silence_margin_ms,
        },
        keep_audio: cli.keep_audio.clone(),
        idle_poll_interval: Duration::from_millis(25),
    }
}

fn build_transcriber(cli: &Cli) -> Result<WhisperTranscriber> {
    let threads = cli.threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get().min(8) as i32)
            .unwrap_or(4)
    });

    WhisperTranscriber::new(WhisperConfig {
        model_path: cli.model_path.clone(),
        language: Some(cli.language.clone()),
        threads,
    })
}

fn run_dry_run(
    repository: &SqliteTranscriptRepository,
    source: &CaptureSource,
    profile: &Profile,
    explicit_title: Option<&str>,
    explicit_context: Option<&str>,
    translate_to: Option<&str>,
) -> Result<()> {
    let sample_text = format!(
        "[00:00:00] Transcripción de prueba desde '{}' con perfil '{}'.",
        source, profile.name
    );
    let source_app = source.label();
    let title = derive_title(explicit_title, &profile.name, &source_app, &sample_text);
    let context = explicit_context
        .map(str::trim)
        .filter(|c| !c.is_empty())
        .map(str::to_string);

    let persisted = repository.save_and_enqueue(
        &NewTranscript {
            title: title.clone(),
            context: context.clone(),
            source_app: source_app.clone(),
            profile: profile.name.clone(),
            detected_lang: profile.default_language.clone(),
            raw_text: sample_text.clone(),
            audio_duration_s: 15,
        },
        translate_to,
    )?;

    let transcription = TranscriptionResult {
        detected_lang: profile.default_language.clone(),
        text: sample_text,
        audio_duration_s: 15,
    };
    let summary = format_completion_summary(&CompletionSummaryInput {
        transcript_id: persisted.transcript_id,
        job_id: persisted.job_id,
        job_type: persisted.job_type,
        title: &title,
        context: context.as_deref(),
        profile_name: &profile.name,
        source_app: &source_app,
        stats: RecordingStats::default(),
        transcription: &transcription,
        kept_audio_path: None,
    });
    println!("\n{summary}\n");
    Ok(())
}

fn report_live_outcome(outcome: LiveOutcome) {
    match outcome {
        LiveOutcome::LiveOnly {
            total_duration_s,
            transcribed_segments,
            detected_lang,
        } => {
            info!(
                duration = %format_duration_hms(total_duration_s),
                segments = transcribed_segments,
                lang = ?detected_lang,
                "Sesión en tiempo real finalizada (sin guardar nota; usa --save-note para generar nota)"
            );
        }
        LiveOutcome::EmptyLive { total_duration_s } => {
            warn!(
                duration = %format_duration_hms(total_duration_s),
                "Sesión en tiempo real sin voz detectable; no se guardó ninguna nota"
            );
        }
        LiveOutcome::Saved {
            title,
            context,
            profile_name,
            source_app,
            transcription,
            transcript_id,
            job_id,
            job_type,
        } => {
            let summary = format_completion_summary(&CompletionSummaryInput {
                transcript_id,
                job_id,
                job_type,
                title: &title,
                context: context.as_deref(),
                profile_name: &profile_name,
                source_app: &source_app,
                stats: RecordingStats::default(),
                transcription: &transcription,
                kept_audio_path: None,
            });
            println!("\n{summary}\n");
        }
    }
}

fn report_outcome(outcome: IngestionOutcome) {
    match outcome {
        IngestionOutcome::EmptyAudio { stats } => {
            warn!(
                captured_s = format!("{:.1}", stats.total_duration_s()),
                trimmed_s = format!("{:.1}", stats.trimmed_silence_duration_s()),
                "No se detectó audio útil para transcribir"
            );
        }
        IngestionOutcome::NoSpeechDetected {
            stats,
            detected_lang,
        } => {
            warn!(
                detected_lang,
                kept_s = format!("{:.1}", stats.kept_duration_s()),
                "Whisper no detectó voz en el audio grabado; no se encoló ningún job"
            );
        }
        IngestionOutcome::Completed {
            title,
            context,
            profile_name,
            source_app,
            stats,
            transcription,
            transcript_id,
            job_id,
            job_type,
            kept_audio_path,
        } => {
            let summary = format_completion_summary(&CompletionSummaryInput {
                transcript_id,
                job_id,
                job_type,
                title: &title,
                context: context.as_deref(),
                profile_name: &profile_name,
                source_app: &source_app,
                stats,
                transcription: &transcription,
                kept_audio_path: kept_audio_path.as_deref(),
            });
            println!("\n{summary}\n");
        }
    }
}

fn build_platform_capturer(source: CaptureSource, with_mic: bool) -> Result<Box<dyn AudioCapturer>> {
    #[cfg(target_os = "linux")]
    {
        Ok(Box::new(linux_pulse::PulseAudioCapturer::new(
            source, with_mic,
        )?))
    }

    #[cfg(target_os = "windows")]
    {
        Ok(Box::new(windows_wasapi::WasapiLoopbackCapturer::new(
            source, with_mic,
        )?))
    }

    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = with_mic;
        Err(anyhow::anyhow!(
            "Captura de audio no soportada en esta plataforma para '{source}'"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_existing_transcript_and_errors_when_missing() -> Result<()> {
        let repo = SqliteTranscriptRepository::new(Database::open_in_memory()?);
        let persisted = repo.save_and_enqueue(
            &NewTranscript {
                title: "Clase Rust".to_string(),
                context: Some("Programación Sistemas".to_string()),
                source_app: "chrome".to_string(),
                profile: "clase".to_string(),
                detected_lang: "es".to_string(),
                raw_text: "[00:00:00] Propiedad y préstamos en Rust".to_string(),
                audio_duration_s: 90,
            },
            None,
        )?;

        let shown = render_transcript_by_id(&repo, persisted.transcript_id)?;
        assert!(shown.contains("Clase Rust"));
        assert!(shown.contains("[00:00:00] Propiedad y préstamos en Rust"));

        let missing = render_transcript_by_id(&repo, 999).unwrap_err();
        assert!(missing.to_string().contains("999"));

        let listed = render_recent_transcripts(&repo, 10)?;
        assert!(listed.contains("Clase Rust"));
        Ok(())
    }
}
