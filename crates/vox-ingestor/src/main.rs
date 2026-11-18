mod audio_file;
mod whisper;

#[cfg(target_os = "linux")]
mod linux_pulse;

#[cfg(target_os = "windows")]
mod windows_wasapi;

use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;
use vox_core::dsp::is_silence;
use vox_core::{AudioCapturer, Database, JobType, NewJob, NewTranscript, Profile, Transcriber};

use crate::audio_file::load_wav_as_16khz_mono;
use crate::whisper::{WhisperConfig, WhisperTranscriber};

#[derive(Debug, Parser)]
#[command(
    name = "vox-ingestor",
    about = "Captura audio por aplicación/PID (o archivo WAV), resamplea a 16kHz Mono, transcribe con whisper.cpp y encola en SQLite"
)]
struct Cli {
    /// Nombre de la aplicación o fuente de audio (ej. chrome, zoom, teams, obs, wav)
    #[arg(long, default_value = "wav")]
    app: String,

    /// Perfil TOML de reglas y prompts (ej. clase, reunion, charla)
    #[arg(long, default_value = "clase")]
    profile: String,

    /// Idioma destino opcional para encolar job de traducción antes de sintetizar
    #[arg(long)]
    translate_to: Option<String>,

    /// Ruta opcional a un archivo .wav real para transcribir con whisper.cpp
    #[arg(long)]
    input_wav: Option<PathBuf>,

    /// Ruta al modelo GGML de whisper.cpp (ej. ./models/ggml-base.bin)
    #[arg(long, env = "WHISPER_MODEL_PATH", default_value = "./models/ggml-base.bin")]
    model_path: PathBuf,

    /// Idioma del audio ('auto' para autodetectar, o ISO-639-1 como 'es', 'en')
    #[arg(long, default_value = "auto")]
    language: String,

    /// Número de hilos de CPU para whisper.cpp (por defecto: hilos disponibles)
    #[arg(long)]
    threads: Option<i32>,

    /// Ruta de la base de datos SQLite compartida
    #[arg(long, env = "VOX_DB_PATH", default_value = "./data/vox_pipe.db")]
    db_path: PathBuf,

    /// Directorio donde viven los archivos .toml de perfiles
    #[arg(long, env = "VOX_PROFILES_DIR", default_value = "./profiles")]
    profiles_dir: PathBuf,

    /// Ejecuta una prueba seca insertando una transcripción de ejemplo en SQLite
    #[arg(long, default_value_t = false)]
    dry_run: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = dotenvy::dotenv();
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env().add_directive("info".parse()?))
        .init();

    let cli = Cli::parse();
    let profile = Profile::load_by_name(&cli.profiles_dir, &cli.profile)?;
    let db = Database::open(&cli.db_path)?;

    info!(
        app = %cli.app,
        profile = %profile.name,
        translate_to = ?cli.translate_to,
        db = %cli.db_path.display(),
        "Iniciando vox-ingestor"
    );

    if cli.dry_run {
        let sample_text = format!(
            "[00:00:00] Transcripción de prueba capturada desde '{}' con perfil '{}'.",
            cli.app, profile.name
        );
        persist_and_enqueue(
            &db,
            &cli.app,
            &profile.name,
            &profile.default_language,
            &sample_text,
            15,
            cli.translate_to.as_deref(),
        )?;
        return Ok(());
    }

    if let Some(wav_path) = &cli.input_wav {
        let pcm_16khz = load_wav_as_16khz_mono(wav_path)?;
        if is_silence(&pcm_16khz, profile.audio.silence_threshold_rms) {
            warn!(
                threshold = profile.audio.silence_threshold_rms,
                "El audio parece ser silencio puro según el umbral RMS del perfil; transcribiendo igualmente"
            );
        }

        let threads = cli.threads.unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get().min(8) as i32)
                .unwrap_or(4)
        });

        let transcriber = WhisperTranscriber::new(WhisperConfig {
            model_path: cli.model_path.clone(),
            language: Some(cli.language.clone()),
            threads,
        })?;

        let result = transcriber.transcribe(&pcm_16khz).await?;
        info!(
            detected_lang = %result.detected_lang,
            duration_s = result.audio_duration_s,
            chars = result.text.len(),
            "Transcripción completada con whisper.cpp"
        );
        println!("\n--- Transcripción ({}) ---\n{}\n", result.detected_lang, result.text);

        if result.text.trim().is_empty() {
            warn!("Whisper no detectó voz en el audio; no se encoló ningún job");
            return Ok(());
        }

        persist_and_enqueue(
            &db,
            &cli.app,
            &profile.name,
            &result.detected_lang,
            &result.text,
            result.audio_duration_s,
            cli.translate_to.as_deref(),
        )?;
        return Ok(());
    }

    let mut capturer = build_platform_capturer(&cli.app)?;
    info!(source = %capturer.source_name(), "Capturador de audio inicializado");

    if let Some(chunk) = capturer.read_chunk()? {
        info!(
            sample_rate = chunk.sample_rate,
            channels = chunk.channels,
            samples = chunk.samples.len(),
            "Chunk de audio leído"
        );
    } else {
        info!("Usa --input-wav <archivo.wav> para transcribir con whisper.cpp o --dry-run para probar SQLite");
    }

    Ok(())
}

fn persist_and_enqueue(
    db: &Database,
    source_app: &str,
    profile_name: &str,
    detected_lang: &str,
    raw_text: &str,
    audio_duration_s: i64,
    translate_to: Option<&str>,
) -> Result<()> {
    let transcript_id = db.insert_transcript(&NewTranscript {
        source_app: source_app.to_string(),
        profile: profile_name.to_string(),
        detected_lang: detected_lang.to_string(),
        raw_text: raw_text.to_string(),
        audio_duration_s,
    })?;

    let (job_type, target_lang) = match translate_to {
        Some(lang) => (JobType::Translate, Some(lang.to_string())),
        None => (JobType::SynthesizeMd, None),
    };

    let job_id = db.enqueue_job(&NewJob {
        transcript_id,
        job_type,
        target_lang,
        input_text: raw_text.to_string(),
    })?;

    info!(
        transcript_id,
        job_id,
        job_type = %job_type,
        "Transcripción guardada y job encolado en SQLite"
    );
    Ok(())
}

fn build_platform_capturer(app_name: &str) -> Result<Box<dyn AudioCapturer>> {
    #[cfg(target_os = "linux")]
    {
        Ok(Box::new(linux_pulse::PulseAudioCapturer::new(app_name)?))
    }

    #[cfg(target_os = "windows")]
    {
        Ok(Box::new(windows_wasapi::WasapiLoopbackCapturer::new(app_name)?))
    }

    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        Err(anyhow::anyhow!(
            "Captura de audio no soportada en esta plataforma para '{app_name}'"
        ))
    }
}
