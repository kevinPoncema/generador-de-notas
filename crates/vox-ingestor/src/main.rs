mod control;
mod live;
mod orchestrator;
mod presenter;
mod progress;
mod raw_capture;
mod recorder;
mod repository;
mod source;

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
use vox_core::domain::{AudioCapturer, NewRecording, NewTranscript, TranscriptionResult};
use vox_core::{Database, Profile, TranscribeJobOptions};
use vox_service::{
    inspect_wav_metadata, normalize_whisper_language, resolve_default_threads, GpuMode,
    WhisperConfig, WhisperTranscriber,
};

use crate::control::CliSessionController;
use crate::live::{ConsoleLiveOutput, LiveConfig, LiveOrchestrator, LiveOutcome};
use crate::presenter::{
    derive_title, format_completion_summary, format_duration_hms, format_transcript_list,
    format_transcript_view, CompletionSummaryInput,
};
use crate::raw_capture::{
    default_recording_title, format_raw_capture_summary, RawCaptureConfig, RawCaptureOrchestrator,
};
use crate::recorder::{RecordingStats, SilenceTrimConfig};
use crate::repository::{
    RecordingRepository, SqliteTranscriptRepository, TranscriptQuery, TranscriptRepository,
};
use crate::source::CaptureSource;

#[derive(Debug, Parser)]
#[command(
    name = "vox-ingestor",
    about = "Captura audio crudo de alta calidad (48 kHz estéreo WAV) en la carpeta destino. Transcripción y nota se solicitan bajo demanda o con --auto-transcribe / --auto-note."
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

    /// Encola automáticamente un job TRANSCRIBE al terminar la grabación.
    #[arg(long, default_value_t = false)]
    auto_transcribe: bool,

    /// Encola automáticamente transcripción y síntesis de nota (implica --auto-transcribe).
    #[arg(long, default_value_t = false)]
    auto_note: bool,

    #[arg(long, default_value_t = 1500)]
    silence_margin_ms: u64,

    /// Carpeta destino para almacenar grabaciones de audio crudo en buena calidad.
    #[arg(long, env = "AUDIO_ARCHIVE_DIR", default_value = "./data/audio")]
    audio_dir: PathBuf,

    /// Ruta explícita opcional para guardar el WAV (sobrescribe el nombre automático en --audio-dir).
    #[arg(long)]
    keep_audio: Option<PathBuf>,

    /// Registra un archivo WAV existente como artefacto de audio (y opcionalmente encola transcripción/nota).
    #[arg(long)]
    input_wav: Option<PathBuf>,

    #[arg(long, env = "WHISPER_MODEL_PATH", default_value = "./models/ggml-small-q5_1.bin")]
    model_path: PathBuf,

    #[arg(long, env = "WHISPER_LANGUAGE", default_value = "es")]
    language: String,

    #[arg(long, env = "WHISPER_THREADS")]
    threads: Option<i32>,

    #[arg(long, env = "WHISPER_USE_GPU", default_value = "auto")]
    use_gpu: String,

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

    if let Some(wav_path) = &cli.input_wav {
        return register_existing_wav(&cli, &repository, &source, &profile, wav_path);
    }

    let config = build_raw_capture_config(&cli, &source, &profile);
    let capturer = build_platform_capturer(source, cli.with_mic)?;
    let controller = CliSessionController::spawn();
    let mut orchestrator = RawCaptureOrchestrator::new(capturer, controller, repository);
    let outcome = orchestrator.run(&config)?;
    println!("\n{}\n", format_raw_capture_summary(&outcome));
    Ok(())
}

fn init_runtime() {
    let _ = dotenvy::dotenv();
    let filter = EnvFilter::from_default_env()
        .add_directive("info".parse().expect("valid log directive"));
    tracing_subscriber::fmt().with_env_filter(filter).init();
}

fn register_existing_wav(
    cli: &Cli,
    repository: &SqliteTranscriptRepository,
    source: &CaptureSource,
    profile: &Profile,
    wav_path: &PathBuf,
) -> Result<()> {
    if !wav_path.exists() {
        return Err(anyhow!(
            "No se encontró el archivo WAV: {}",
            wav_path.display()
        ));
    }

    let canonical = std::fs::canonicalize(wav_path).unwrap_or_else(|_| wav_path.clone());
    let meta = inspect_wav_metadata(&canonical)?;
    let source_app = source.label();
    let title = cli
        .title
        .as_deref()
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            canonical
                .file_stem()
                .and_then(|s| s.to_str())
                .map(str::to_string)
                .unwrap_or_else(|| default_recording_title(&profile.name, &source_app))
        });
    let context = cli
        .context
        .as_deref()
        .map(str::trim)
        .filter(|c| !c.is_empty())
        .map(str::to_string);

    let recording_id = repository.save_recording(&NewRecording {
        title: title.clone(),
        context: context.clone(),
        source_app: source_app.clone(),
        profile: profile.name.clone(),
        audio_path: canonical.display().to_string(),
        sample_rate: meta.sample_rate,
        channels: meta.channels,
        bits_per_sample: meta.bits_per_sample,
        duration_s: meta.duration_s,
        file_size_bytes: meta.file_size_bytes,
    })?;

    let should_transcribe = cli.auto_transcribe || cli.auto_note;
    let job_info = if should_transcribe {
        let opts = TranscribeJobOptions {
            language: normalize_language(&cli.language),
            auto_note: cli.auto_note,
            translate_to: cli.translate_to.clone(),
            profile: Some(profile.name.clone()),
            context,
        };
        let jid = repository.enqueue_transcribe_job(recording_id, &opts)?;
        format!("Job TRANSCRIBE #{jid} encolado")
    } else {
        "Listo para escuchar o transcribir desde vox-ui".to_string()
    };

    println!(
        "\n==================================================\n  AUDIO REGISTRADO\n==================================================\nID Grabación : {recording_id}\nTítulo       : {title}\nArchivo      : {}\nCalidad      : {} Hz · {} ch · {} bit\nDuración     : {} s\nEstado       : {job_info}\n==================================================\n",
        canonical.display(),
        meta.sample_rate,
        meta.channels,
        meta.bits_per_sample,
        meta.duration_s
    );
    Ok(())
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

fn build_raw_capture_config(
    cli: &Cli,
    source: &CaptureSource,
    profile: &Profile,
) -> RawCaptureConfig {
    RawCaptureConfig {
        title: cli.title.clone(),
        context: cli.context.clone(),
        source: source.clone(),
        profile_name: profile.name.clone(),
        audio_dir: cli.audio_dir.clone(),
        keep_audio: cli.keep_audio.clone(),
        silence_trim: SilenceTrimConfig {
            enabled: cli.trim_silence,
            rms_threshold: profile.audio.silence_threshold_rms,
            max_trailing_silence_ms: cli.silence_margin_ms,
        },
        auto_transcribe: cli.auto_transcribe,
        auto_note: cli.auto_note,
        language: normalize_language(&cli.language),
        translate_to: cli.translate_to.clone(),
        idle_poll_interval: Duration::from_millis(25),
    }
}

fn normalize_language(raw: &str) -> Option<String> {
    let trimmed = raw.trim().to_lowercase();
    if trimmed.is_empty() || trimmed == "auto" {
        None
    } else {
        Some(trimmed)
    }
}

fn build_transcriber(cli: &Cli) -> Result<WhisperTranscriber> {
    let threads = cli
        .threads
        .filter(|&t| t > 0)
        .unwrap_or_else(resolve_default_threads);
    let gpu_mode = GpuMode::parse(&cli.use_gpu)?;

    WhisperTranscriber::new(WhisperConfig {
        model_path: cli.model_path.clone(),
        language: normalize_whisper_language(Some(&cli.language)),
        threads,
        gpu_mode,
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
            recording_id: None,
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
                recording_id: None,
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
