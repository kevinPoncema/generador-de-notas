mod orchestrator;
mod repository;

use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;
use std::time::Duration;
use tracing::info;
use tracing_subscriber::EnvFilter;
use vox_core::Database;
use vox_rag::{LocalVaultRag, RagConfig};
use vox_service::{
    normalize_whisper_language, resolve_default_threads, GpuMode, HybridTranscriptionService,
    LazyWhisperService, LlmChain, LocalTranslator, NoteSynthesisService, ObsidianNoteWriter,
    OpenRouterSttConfig, OpenRouterSttService, TranscribeProviderMode,
};

use crate::orchestrator::{
    ensure_profiles_dir_exists, AudioTranscriptionPipeline, JobExecutionOutcome, NotePipeline,
    WorkerConfig, WorkerOrchestrator,
};
use crate::repository::{SqliteWorkerRepository, WorkerRepository};

#[derive(Debug, Parser)]
#[command(
    name = "vox-worker",
    about = "Consumidor ligero de cola SQLite que delega transcripción y síntesis de notas a vox-service"
)]
struct Cli {
    #[arg(long, env = "VOX_DB_PATH", default_value = "./data/vox_pipe.db")]
    db_path: PathBuf,

    #[arg(long, env = "VOX_PROFILES_DIR", default_value = "./profiles")]
    profiles_dir: PathBuf,

    #[arg(long, env = "OBSIDIAN_VAULT_PATH", default_value = "./data/vault")]
    vault_path: PathBuf,

    #[arg(long, env = "WHISPER_MODEL_PATH", default_value = "./models/ggml-small-q5_1.bin")]
    model_path: PathBuf,

    #[arg(long, env = "WHISPER_LANGUAGE", default_value = "es")]
    language: String,

    #[arg(long, env = "WHISPER_THREADS")]
    threads: Option<i32>,

    #[arg(long, env = "WHISPER_USE_GPU", default_value = "auto")]
    use_gpu: String,

    /// Si es true usa el endpoint STT dedicado de OpenRouter; si es false usa Whisper local
    #[arg(long, env = "USE_OPENROUTER_STT", default_value = "false")]
    use_openrouter_stt: String,

    #[arg(long, default_value_t = 1500)]
    poll_interval_ms: u64,

    #[arg(long, default_value_t = 3)]
    max_attempts: i64,

    #[arg(long, default_value_t = 3)]
    rag_top_k: usize,

    #[arg(long, default_value_t = 50)]
    rag_max_catalog: usize,

    #[arg(long, default_value_t = false)]
    once: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    init_runtime();

    let cli = Cli::parse();
    ensure_profiles_dir_exists(&cli.profiles_dir)?;

    let db = Database::open(&cli.db_path)?;
    let repository = SqliteWorkerRepository::new(db);

    let threads = cli
        .threads
        .filter(|&t| t > 0)
        .unwrap_or_else(resolve_default_threads);
    let default_lang = normalize_whisper_language(Some(&cli.language));
    let gpu_mode = GpuMode::parse(&cli.use_gpu)?;
    let use_openrouter = TranscribeProviderMode::parse_bool_flag(&cli.use_openrouter_stt)?;
    let transcribe_mode = TranscribeProviderMode::from_use_openrouter(use_openrouter);

    let local_whisper =
        LazyWhisperService::new(cli.model_path.clone(), default_lang.clone(), threads, gpu_mode);
    let openrouter_stt = OpenRouterSttConfig::from_env(default_lang).map(OpenRouterSttService::new);
    let transcription_service =
        HybridTranscriptionService::new(transcribe_mode, openrouter_stt, local_whisper);
    let stt_mode_label = transcription_service.active_mode_label();

    let rag = LocalVaultRag::new(
        &cli.vault_path,
        RagConfig {
            top_k: cli.rag_top_k,
            max_catalog_titles: cli.rag_max_catalog,
            ..RagConfig::default()
        },
    );
    let note_service = NoteSynthesisService::new(
        rag,
        LocalTranslator::new("local-nllb"),
        LlmChain::from_env(),
        ObsidianNoteWriter::new(&cli.vault_path),
        cli.profiles_dir.clone(),
    );

    let orchestrator = WorkerOrchestrator::new(
        repository,
        transcription_service,
        note_service,
        WorkerConfig {
            max_attempts: cli.max_attempts.max(1),
        },
    );

    orchestrator.recover_on_startup()?;

    info!(
        db = %cli.db_path.display(),
        vault = %cli.vault_path.display(),
        stt_provider = stt_mode_label,
        whisper_model = %cli.model_path.display(),
        poll_ms = cli.poll_interval_ms,
        max_attempts = cli.max_attempts,
        "Iniciando vox-worker (cola delgada -> vox-service)"
    );

    run_worker_loop(&orchestrator, cli.poll_interval_ms, cli.once).await
}

fn init_runtime() {
    let _ = dotenvy::dotenv();
    let filter = EnvFilter::from_default_env()
        .add_directive("info".parse().expect("valid log directive"));
    tracing_subscriber::fmt().with_env_filter(filter).init();
}

async fn run_worker_loop<R, A, N>(
    orchestrator: &WorkerOrchestrator<R, A, N>,
    poll_interval_ms: u64,
    once: bool,
) -> Result<()>
where
    R: WorkerRepository,
    A: AudioTranscriptionPipeline,
    N: NotePipeline,
{
    loop {
        match orchestrator.process_next_job().await? {
            JobExecutionOutcome::Idle => {
                if once {
                    info!("Cola vacía y --once activo; finalizando vox-worker");
                    break;
                }
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_millis(poll_interval_ms)) => {}
                    _ = tokio::signal::ctrl_c() => {
                        info!("Señal de interrupción recibida; deteniendo vox-worker");
                        break;
                    }
                }
            }
            JobExecutionOutcome::Requeued { .. } => {
                if once {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(poll_interval_ms)).await;
            }
            JobExecutionOutcome::Transcribed { .. }
            | JobExecutionOutcome::Translated { .. }
            | JobExecutionOutcome::Synthesized { .. }
            | JobExecutionOutcome::Failed { .. } => {}
        }
    }

    Ok(())
}
