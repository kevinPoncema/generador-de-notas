use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::Mutex;

use crate::process::{IngestorRunner, WorkerRunner};

#[derive(Debug, Clone)]
pub struct UiConfig {
    pub db_path: PathBuf,
    pub profiles_dir: PathBuf,
    pub vault_path: PathBuf,
    pub audio_dir: PathBuf,
    pub models_dir: PathBuf,
    pub default_model_path: PathBuf,
    pub ingestor_bin: PathBuf,
    pub worker_bin: PathBuf,
}

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<UiConfig>,
    pub ingestor: Arc<Mutex<IngestorRunner>>,
    pub worker: Arc<Mutex<WorkerRunner>>,
}

impl AppState {
    pub fn new(config: UiConfig) -> Self {
        let shared = Arc::new(config);
        Self {
            ingestor: Arc::new(Mutex::new(IngestorRunner::new(Arc::clone(&shared)))),
            worker: Arc::new(Mutex::new(WorkerRunner::new(Arc::clone(&shared)))),
            config: shared,
        }
    }
}
