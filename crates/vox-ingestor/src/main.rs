mod audio_file;
mod control;
mod orchestrator;
mod progress;
mod recorder;
mod repository;
mod source;
mod whisper;

#[cfg(target_os = "linux")]
mod linux_pulse;

#[cfg(target_os = "windows")]
mod windows_wasapi;

use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;
use vox_core::domain::{AudioCapturer, AudioChunk, NewTranscript};
use vox_core::{Database, Profile};

use crate::control::CliSessionController;
use crate::orchestrator::{IngestionConfig, IngestionOrchestrator, IngestionOutcome};
use crate::progress::SimulatedProgressBar;
use crate::recorder::SilenceTrimConfig;
use crate::repository::{SqliteTranscriptRepository, TranscriptRepository};
use crate::source::CaptureSource;
use crate::whisper::{WhisperConfig, WhisperTranscriber};

#[derive(Debug, Parser)]
#[command(
    name = "vox-ingestor",
    about = "Captura audio diferido (sistema completo o por app), recorta silencios opcionalmente y transcribe al finalizar con whisper.cpp"
)]
struct Cli {
    #[arg(long, alias = "app", default_value = "system")]
    source: String,

    #[arg(long, default_value = "clase")]
    profile: String,

    #[arg(long)]
    translate_to: Option<String>,

    #[arg(long, default_value_t = false)]
    trim_silence: bool,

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
    let source = CaptureSource::from_str(&cli.source)?;
    let profile = Profile::load_by_name(&cli.profiles_dir, &cli.profile)?;
    let db = Database::open(&cli.db_path)?;
    let repository = SqliteTranscriptRepository::new(db);

    if cli.dry_run {
        return run_dry_run(&repository, &source, &profile, cli.translate_to.as_deref());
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
        let capturer = build_platform_capturer(source)?;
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

fn build_ingestion_config(
    cli: &Cli,
    source: &CaptureSource,
    profile: &Profile,
) -> IngestionConfig {
    IngestionConfig {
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
    translate_to: Option<&str>,
) -> Result<()> {
    let sample_text = format!(
        "[00:00:00] Transcripción de prueba desde '{}' con perfil '{}'.",
        source, profile.name
    );

    let persisted = repository.save_and_enqueue(
        &NewTranscript {
            source_app: source.label(),
            profile: profile.name.clone(),
            detected_lang: profile.default_language.clone(),
            raw_text: sample_text,
            audio_duration_s: 15,
        },
        translate_to,
    )?;

    info!(
        transcript_id = persisted.transcript_id,
        job_id = persisted.job_id,
        job_type = %persisted.job_type,
        "Dry-run completado"
    );
    Ok(())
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
            stats,
            transcription,
            transcript_id,
            job_id,
            job_type,
            kept_audio_path,
        } => {
            println!(
                "\n--- Transcripción ({}) ---\n{}\n",
                transcription.detected_lang, transcription.text
            );
            info!(
                transcript_id,
                job_id,
                job_type = %job_type,
                total_s = format!("{:.1}", stats.total_duration_s()),
                kept_s = format!("{:.1}", stats.kept_duration_s()),
                trimmed_silence_s = format!("{:.1}", stats.trimmed_silence_duration_s()),
                kept_audio = ?kept_audio_path,
                "Ingesta diferida completada y encolada en SQLite"
            );
        }
    }
}

fn build_platform_capturer(source: CaptureSource) -> Result<Box<dyn AudioCapturer>> {
    #[cfg(target_os = "linux")]
    {
        Ok(Box::new(linux_pulse::PulseAudioCapturer::new(source)?))
    }

    #[cfg(target_os = "windows")]
    {
        Ok(Box::new(windows_wasapi::WasapiLoopbackCapturer::new(source)?))
    }

    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        Err(anyhow::anyhow!(
            "Captura de audio no soportada en esta plataforma para '{source}'"
        ))
    }
}
