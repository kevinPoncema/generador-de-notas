mod llm_chain;
mod obsidian;
mod orchestrator;
mod parser;
mod prompt;
mod repository;
mod translator;

use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;
use std::time::Duration;
use tracing::info;
use tracing_subscriber::EnvFilter;
use vox_core::Database;
use vox_rag::{LocalVaultRag, RagConfig};

use crate::llm_chain::LlmChain;
use crate::obsidian::ObsidianNoteWriter;
use crate::orchestrator::{
    ensure_profiles_dir_exists, JobExecutionOutcome, WorkerConfig, WorkerOrchestrator,
};
use crate::repository::SqliteWorkerRepository;
use crate::translator::LocalTranslator;

#[derive(Debug, Parser)]
#[command(
    name = "vox-worker",
    about = "Consumidor asíncrono de cola SQLite con RAG independiente, Gemini -> OpenRouter y notas enlazadas en Obsidian"
)]
struct Cli {
    #[arg(long, env = "VOX_DB_PATH", default_value = "./data/vox_pipe.db")]
    db_path: PathBuf,

    #[arg(long, env = "VOX_PROFILES_DIR", default_value = "./profiles")]
    profiles_dir: PathBuf,

    #[arg(long, env = "OBSIDIAN_VAULT_PATH", default_value = "./data/vault")]
    vault_path: PathBuf,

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
    let rag = LocalVaultRag::new(
        &cli.vault_path,
        RagConfig {
            top_k: cli.rag_top_k,
            max_catalog_titles: cli.rag_max_catalog,
            ..RagConfig::default()
        },
    );
    let translator = LocalTranslator::new("local-nllb");
    let synthesizer = LlmChain::from_env();
    let writer = ObsidianNoteWriter::new(&cli.vault_path);

    let orchestrator = WorkerOrchestrator::new(
        repository,
        rag,
        translator,
        synthesizer,
        writer,
        WorkerConfig {
            profiles_dir: cli.profiles_dir.clone(),
            max_attempts: cli.max_attempts.max(1),
        },
    );

    orchestrator.recover_on_startup()?;

    info!(
        db = %cli.db_path.display(),
        vault = %cli.vault_path.display(),
        poll_ms = cli.poll_interval_ms,
        max_attempts = cli.max_attempts,
        "Iniciando vox-worker"
    );

    run_worker_loop(&orchestrator, cli.poll_interval_ms, cli.once).await
}

fn init_runtime() {
    let _ = dotenvy::dotenv();
    let filter = EnvFilter::from_default_env()
        .add_directive("info".parse().expect("valid log directive"));
    tracing_subscriber::fmt().with_env_filter(filter).init();
}

async fn run_worker_loop<R, G, Tr, L, W>(
    orchestrator: &WorkerOrchestrator<R, G, Tr, L, W>,
    poll_interval_ms: u64,
    once: bool,
) -> Result<()>
where
    R: crate::repository::WorkerRepository,
    G: vox_rag::RagService,
    Tr: vox_core::Translator,
    L: crate::llm_chain::LlmSynthesizer,
    W: crate::obsidian::NoteWriter,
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
            JobExecutionOutcome::Translated { .. }
            | JobExecutionOutcome::Synthesized { .. }
            | JobExecutionOutcome::Failed { .. } => {}
        }
    }

    Ok(())
}
