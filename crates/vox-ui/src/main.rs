mod catalog;
mod process;
mod routes;
mod state;

use anyhow::Result;
use clap::Parser;
use std::net::SocketAddr;
use std::path::PathBuf;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;
use vox_core::Database;

use crate::catalog::resolve_sibling_binary;
use crate::routes::build_router;
use crate::state::{AppState, UiConfig};

#[derive(Debug, Parser)]
#[command(
    name = "vox-ui",
    about = "Panel web local para gestionar audio crudo, transcripciones, notas de Obsidian, procesos y estadísticas"
)]
struct Cli {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    #[arg(long, default_value_t = 7878)]
    port: u16,

    #[arg(long, env = "VOX_DB_PATH", default_value = "./data/vox_pipe.db")]
    db_path: PathBuf,

    #[arg(long, env = "VOX_PROFILES_DIR", default_value = "./profiles")]
    profiles_dir: PathBuf,

    #[arg(long, env = "OBSIDIAN_VAULT_PATH", default_value = "./data/vault")]
    vault_path: PathBuf,

    #[arg(long, env = "AUDIO_ARCHIVE_DIR", default_value = "./data/audio")]
    audio_dir: PathBuf,

    #[arg(long, default_value = "./models")]
    models_dir: PathBuf,

    #[arg(long, env = "WHISPER_MODEL_PATH", default_value = "./models/ggml-base.bin")]
    default_model_path: PathBuf,

    #[arg(long, default_value_t = false)]
    auto_start_worker: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    init_runtime();
    let cli = Cli::parse();

    let _ = Database::open(&cli.db_path)?;

    let config = UiConfig {
        db_path: cli.db_path,
        profiles_dir: cli.profiles_dir,
        vault_path: cli.vault_path,
        audio_dir: cli.audio_dir,
        models_dir: cli.models_dir,
        default_model_path: cli.default_model_path,
        ingestor_bin: resolve_sibling_binary("vox-ingestor"),
        worker_bin: resolve_sibling_binary("vox-worker"),
    };

    let state = AppState::new(config);

    if cli.auto_start_worker {
        if let Err(err) = state.worker.lock().await.start(false) {
            warn!(error = %err, "No se pudo iniciar vox-worker automáticamente");
        }
    }

    let addr: SocketAddr = format!("{}:{}", cli.host, cli.port).parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let app = build_router(state.clone());

    info!(url = %format!("http://{addr}"), "vox-ui disponible en el navegador");
    println!("\n  vox-ui activo en: http://{addr}\n  Presiona Ctrl+C para salir.\n");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal(state))
        .await?;

    Ok(())
}

fn init_runtime() {
    let _ = dotenvy::dotenv();
    let filter = EnvFilter::from_default_env()
        .add_directive("info".parse().expect("valid log directive"));
    tracing_subscriber::fmt().with_env_filter(filter).init();
}

async fn shutdown_signal(state: AppState) {
    let _ = tokio::signal::ctrl_c().await;
    info!("Cerrando vox-ui y deteniendo procesos hijos...");
    let _ = state.worker.lock().await.stop().await;
    let _ = state.ingestor.lock().await.stop().await;
}
