use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::process::Stdio;
use std::sync::{Arc, Mutex as StdMutex};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};

use crate::state::UiConfig;

const MAX_LOG_LINES: usize = 300;

#[derive(Debug, Clone, Deserialize)]
pub struct StartIngestorRequest {
    pub source: String,
    pub profile: String,
    pub title: Option<String>,
    pub context: Option<String>,
    pub language: Option<String>,
    pub model_path: Option<String>,
    pub translate_to: Option<String>,
    pub keep_audio: Option<String>,
    #[serde(default)]
    pub trim_silence: bool,
    #[serde(default)]
    pub with_mic: bool,
    #[serde(default)]
    pub live: bool,
    #[serde(default)]
    pub save_note: bool,
    #[serde(default)]
    pub auto_transcribe: bool,
    #[serde(default)]
    pub auto_note: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum IngestorPhase {
    Idle,
    Recording,
    Paused,
    Finalizing,
}

#[derive(Debug, Clone, Serialize)]
pub struct IngestorSnapshot {
    pub phase: IngestorPhase,
    pub active_source: Option<String>,
    pub active_profile: Option<String>,
    pub live_mode: bool,
    pub logs: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkerSnapshot {
    pub running: bool,
    pub logs: Vec<String>,
}

pub struct LogBuffer {
    lines: VecDeque<String>,
    capacity: usize,
}

impl LogBuffer {
    pub fn new(capacity: usize) -> Self {
        Self {
            lines: VecDeque::with_capacity(capacity),
            capacity: capacity.max(1),
        }
    }

    pub fn push(&mut self, line: String) {
        if self.lines.len() >= self.capacity {
            self.lines.pop_front();
        }
        self.lines.push_back(line);
    }

    pub fn clear(&mut self) {
        self.lines.clear();
    }

    pub fn snapshot(&self) -> Vec<String> {
        self.lines.iter().cloned().collect()
    }
}

pub struct IngestorRunner {
    config: Arc<UiConfig>,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    phase: IngestorPhase,
    active_source: Option<String>,
    active_profile: Option<String>,
    live_mode: bool,
    logs: Arc<StdMutex<LogBuffer>>,
}

impl IngestorRunner {
    pub fn new(config: Arc<UiConfig>) -> Self {
        Self {
            config,
            child: None,
            stdin: None,
            phase: IngestorPhase::Idle,
            active_source: None,
            active_profile: None,
            live_mode: false,
            logs: Arc::new(StdMutex::new(LogBuffer::new(MAX_LOG_LINES))),
        }
    }

    pub fn start(&mut self, req: &StartIngestorRequest) -> Result<()> {
        self.refresh_state();
        if self.phase != IngestorPhase::Idle {
            return Err(anyhow!("Ya hay una sesión de captura en curso"));
        }

        let args = build_ingestor_args(&self.config, req)?;
        if let Ok(mut buf) = self.logs.lock() {
            buf.clear();
            buf.push(format!(
                "$ {} {}",
                self.config.ingestor_bin.display(),
                args.join(" ")
            ));
        }

        let mut child = Command::new(&self.config.ingestor_bin)
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| {
                format!(
                    "No se pudo iniciar '{}'. Verifica que esté compilado.",
                    self.config.ingestor_bin.display()
                )
            })?;

        let stdin = child.stdin.take();
        if let Some(stdout) = child.stdout.take() {
            spawn_log_reader(stdout, Arc::clone(&self.logs));
        }
        if let Some(stderr) = child.stderr.take() {
            spawn_log_reader(stderr, Arc::clone(&self.logs));
        }

        self.child = Some(child);
        self.stdin = stdin;
        self.phase = IngestorPhase::Recording;
        self.active_source = Some(req.source.trim().to_string());
        self.active_profile = Some(req.profile.trim().to_string());
        self.live_mode = req.live;
        Ok(())
    }

    pub async fn toggle_pause(&mut self) -> Result<IngestorPhase> {
        self.refresh_state();
        if !matches!(self.phase, IngestorPhase::Recording | IngestorPhase::Paused) {
            return Err(anyhow!("No hay ninguna grabación activa para pausar/reanudar"));
        }

        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| anyhow!("Canal de control no disponible"))?;
        stdin.write_all(b"p\n").await?;
        stdin.flush().await?;

        self.phase = if self.phase == IngestorPhase::Recording {
            IngestorPhase::Paused
        } else {
            IngestorPhase::Recording
        };
        Ok(self.phase)
    }

    pub async fn stop(&mut self) -> Result<()> {
        self.refresh_state();
        if self.phase == IngestorPhase::Idle {
            return Err(anyhow!("No hay ninguna grabación activa para detener"));
        }

        if let Some(stdin) = self.stdin.as_mut() {
            stdin.write_all(b"q\n").await?;
            stdin.flush().await?;
        }
        self.phase = IngestorPhase::Finalizing;
        Ok(())
    }

    pub fn snapshot(&mut self) -> IngestorSnapshot {
        self.refresh_state();
        let logs = self
            .logs
            .lock()
            .map(|b| b.snapshot())
            .unwrap_or_default();

        IngestorSnapshot {
            phase: self.phase,
            active_source: self.active_source.clone(),
            active_profile: self.active_profile.clone(),
            live_mode: self.live_mode,
            logs,
        }
    }

    fn refresh_state(&mut self) {
        let exited = match self.child.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(Some(_)) | Err(_)),
            None => true,
        };

        if exited && self.child.is_some() {
            self.child = None;
            self.stdin = None;
            self.phase = IngestorPhase::Idle;
            self.active_source = None;
            self.active_profile = None;
            self.live_mode = false;
        }
    }
}

pub struct WorkerRunner {
    config: Arc<UiConfig>,
    child: Option<Child>,
    logs: Arc<StdMutex<LogBuffer>>,
}

impl WorkerRunner {
    pub fn new(config: Arc<UiConfig>) -> Self {
        Self {
            config,
            child: None,
            logs: Arc::new(StdMutex::new(LogBuffer::new(MAX_LOG_LINES))),
        }
    }

    pub fn start(&mut self, once: bool) -> Result<()> {
        self.refresh_state();
        if self.child.is_some() {
            return Err(anyhow!("vox-worker ya está en ejecución"));
        }

        let args = build_worker_args(&self.config, once);
        if let Ok(mut buf) = self.logs.lock() {
            buf.push(format!(
                "$ {} {}",
                self.config.worker_bin.display(),
                args.join(" ")
            ));
        }

        let mut child = Command::new(&self.config.worker_bin)
            .args(&args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| {
                format!(
                    "No se pudo iniciar '{}'. Verifica que esté compilado.",
                    self.config.worker_bin.display()
                )
            })?;

        if let Some(stdout) = child.stdout.take() {
            spawn_log_reader(stdout, Arc::clone(&self.logs));
        }
        if let Some(stderr) = child.stderr.take() {
            spawn_log_reader(stderr, Arc::clone(&self.logs));
        }

        self.child = Some(child);
        Ok(())
    }

    pub async fn stop(&mut self) -> Result<()> {
        self.refresh_state();
        let Some(mut child) = self.child.take() else {
            return Ok(());
        };
        let _ = child.kill().await;
        let _ = child.wait().await;
        if let Ok(mut buf) = self.logs.lock() {
            buf.push("[vox-ui] vox-worker detenido por el usuario".to_string());
        }
        Ok(())
    }

    pub fn snapshot(&mut self) -> WorkerSnapshot {
        self.refresh_state();
        let logs = self
            .logs
            .lock()
            .map(|b| b.snapshot())
            .unwrap_or_default();

        WorkerSnapshot {
            running: self.child.is_some(),
            logs,
        }
    }

    fn refresh_state(&mut self) {
        let exited = match self.child.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(Some(_)) | Err(_)),
            None => false,
        };
        if exited {
            self.child = None;
        }
    }
}

pub fn build_ingestor_args(config: &UiConfig, req: &StartIngestorRequest) -> Result<Vec<String>> {
    let source = req.source.trim();
    if source.is_empty() {
        return Err(anyhow!("Debes indicar una fuente de audio"));
    }

    let profile = req.profile.trim();
    if profile.is_empty() {
        return Err(anyhow!("Debes seleccionar un perfil"));
    }

    let model_path = req
        .model_path
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| config.default_model_path.to_string_lossy().to_string());

    let mut args = vec![
        "--source".to_string(),
        source.to_string(),
        "--profile".to_string(),
        profile.to_string(),
        "--audio-dir".to_string(),
        config.audio_dir.to_string_lossy().to_string(),
        "--model-path".to_string(),
        model_path,
        "--db-path".to_string(),
        config.db_path.to_string_lossy().to_string(),
        "--profiles-dir".to_string(),
        config.profiles_dir.to_string_lossy().to_string(),
    ];

    if let Some(title) = req.title.as_deref().map(str::trim).filter(|v| !v.is_empty()) {
        args.push("--title".to_string());
        args.push(title.to_string());
    }
    if let Some(context) = req.context.as_deref().map(str::trim).filter(|v| !v.is_empty()) {
        args.push("--context".to_string());
        args.push(context.to_string());
    }
    if let Some(lang) = req.language.as_deref().map(str::trim).filter(|v| !v.is_empty()) {
        args.push("--language".to_string());
        args.push(lang.to_string());
    }
    if let Some(target) = req
        .translate_to
        .as_deref()
        .map(str::trim)
        .filter(|v| !v.is_empty())
    {
        args.push("--translate-to".to_string());
        args.push(target.to_string());
    }
    if let Some(keep) = req
        .keep_audio
        .as_deref()
        .map(str::trim)
        .filter(|v| !v.is_empty())
    {
        args.push("--keep-audio".to_string());
        args.push(keep.to_string());
    }
    if req.trim_silence {
        args.push("--trim-silence".to_string());
    }
    if req.with_mic {
        args.push("--with-mic".to_string());
    }
    if req.live {
        args.push("--live".to_string());
    }
    if req.save_note {
        args.push("--save-note".to_string());
    }
    if req.auto_transcribe {
        args.push("--auto-transcribe".to_string());
    }
    if req.auto_note {
        args.push("--auto-note".to_string());
    }

    Ok(args)
}

pub fn build_worker_args(config: &UiConfig, once: bool) -> Vec<String> {
    let mut args = vec![
        "--db-path".to_string(),
        config.db_path.to_string_lossy().to_string(),
        "--profiles-dir".to_string(),
        config.profiles_dir.to_string_lossy().to_string(),
        "--vault-path".to_string(),
        config.vault_path.to_string_lossy().to_string(),
        "--model-path".to_string(),
        config.default_model_path.to_string_lossy().to_string(),
    ];
    if once {
        args.push("--once".to_string());
    }
    args
}

fn spawn_log_reader<R>(reader: R, logs: Arc<StdMutex<LogBuffer>>)
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        let mut lines = BufReader::new(reader).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let cleaned = line.trim_end_matches('\r').to_string();
            if !cleaned.is_empty() {
                if let Ok(mut buf) = logs.lock() {
                    buf.push(cleaned);
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn sample_config() -> UiConfig {
        UiConfig {
            db_path: PathBuf::from("./data/vox_pipe.db"),
            profiles_dir: PathBuf::from("./profiles"),
            vault_path: PathBuf::from("./data/vault"),
            audio_dir: PathBuf::from("./data/audio"),
            models_dir: PathBuf::from("./models"),
            default_model_path: PathBuf::from("./models/ggml-tiny.bin"),
            ingestor_bin: PathBuf::from("vox-ingestor"),
            worker_bin: PathBuf::from("vox-worker"),
        }
    }

    #[test]
    fn builds_ingestor_cli_args_with_audio_dir_and_auto_flags() -> Result<()> {
        let args = build_ingestor_args(
            &sample_config(),
            &StartIngestorRequest {
                source: "app:chrome".to_string(),
                profile: "clase".to_string(),
                title: Some("Estoicismo".to_string()),
                context: Some("Filosofia".to_string()),
                language: Some("es".to_string()),
                model_path: None,
                translate_to: None,
                keep_audio: None,
                trim_silence: true,
                with_mic: true,
                live: false,
                save_note: false,
                auto_transcribe: true,
                auto_note: true,
            },
        )?;

        assert!(args.contains(&"--audio-dir".to_string()));
        assert!(args.contains(&"./data/audio".to_string()));
        assert!(args.contains(&"app:chrome".to_string()));
        assert!(args.contains(&"--auto-transcribe".to_string()));
        assert!(args.contains(&"--auto-note".to_string()));
        Ok(())
    }

    #[test]
    fn builds_worker_args_with_whisper_model_path() {
        let args = build_worker_args(&sample_config(), true);
        assert!(args.contains(&"--model-path".to_string()));
        assert!(args.contains(&"./models/ggml-tiny.bin".to_string()));
        assert!(args.contains(&"--once".to_string()));
    }

    #[test]
    fn rejects_empty_source_or_profile() {
        let cfg = sample_config();
        let req = StartIngestorRequest {
            source: "  ".to_string(),
            profile: "clase".to_string(),
            title: None,
            context: None,
            language: None,
            model_path: None,
            translate_to: None,
            keep_audio: None,
            trim_silence: false,
            with_mic: false,
            live: false,
            save_note: false,
            auto_transcribe: false,
            auto_note: false,
        };
        assert!(build_ingestor_args(&cfg, &req).is_err());
    }

    #[test]
    fn log_buffer_evicts_oldest_entries_beyond_capacity() {
        let mut buf = LogBuffer::new(2);
        buf.push("a".to_string());
        buf.push("b".to_string());
        buf.push("c".to_string());
        assert_eq!(buf.snapshot(), vec!["b", "c"]);
    }
}
