mod llm_chain;
mod obsidian;
mod translator;

use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;
use std::time::Duration;
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;
use vox_core::{
    Database, Job, JobType, NewJob, NewMetric, Profile, SynthesisRequest, Synthesizer, Translator,
};

use crate::llm_chain::LlmChain;
use crate::obsidian::ObsidianVault;
use crate::translator::LocalTranslator;

#[derive(Debug, Parser)]
#[command(
    name = "vox-worker",
    about = "Consumidor de cola SQLite en segundo plano para traducción y síntesis de notas Obsidian"
)]
struct Cli {
    /// Ruta de la base de datos SQLite compartida
    #[arg(long, env = "VOX_DB_PATH", default_value = "./data/vox_pipe.db")]
    db_path: PathBuf,

    /// Directorio de perfiles TOML
    #[arg(long, env = "VOX_PROFILES_DIR", default_value = "./profiles")]
    profiles_dir: PathBuf,

    /// Ruta base del Vault de Obsidian
    #[arg(long, env = "OBSIDIAN_VAULT_PATH", default_value = "./data/vault")]
    vault_path: PathBuf,

    /// Intervalo de polling en milisegundos cuando la cola está vacía
    #[arg(long, default_value_t = 1500)]
    poll_interval_ms: u64,

    /// Procesa un único ciclo de cola y termina
    #[arg(long, default_value_t = false)]
    once: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = dotenvy::dotenv();
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env().add_directive("info".parse()?))
        .init();

    let cli = Cli::parse();
    let db = Database::open(&cli.db_path)?;
    let translator = LocalTranslator::new("local-nllb");
    let llm_chain = LlmChain::from_env();
    let vault = ObsidianVault::new(&cli.vault_path);

    info!(
        db = %cli.db_path.display(),
        vault = %vault.root().display(),
        poll_ms = cli.poll_interval_ms,
        "Iniciando vox-worker"
    );

    loop {
        match db.claim_next_job()? {
            Some(job) => {
                info!(
                    job_id = job.id,
                    transcript_id = job.transcript_id,
                    job_type = %job.job_type,
                    attempt = job.attempts,
                    "Job reclamado de la cola"
                );

                if let Err(err) =
                    process_job(&db, &cli.profiles_dir, &translator, &llm_chain, &vault, &job).await
                {
                    error!(job_id = job.id, error = %err, "Error procesando job");
                    db.mark_job_failed(job.id, &err.to_string())?;
                }
            }
            None => {
                if cli.once {
                    info!("Cola vacía y --once activo; finalizando vox-worker");
                    break;
                }
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_millis(cli.poll_interval_ms)) => {}
                    _ = tokio::signal::ctrl_c() => {
                        info!("Señal de interrupción recibida; deteniendo vox-worker");
                        break;
                    }
                }
            }
        }
    }

    Ok(())
}

async fn process_job(
    db: &Database,
    profiles_dir: &PathBuf,
    translator: &LocalTranslator,
    llm_chain: &LlmChain,
    vault: &ObsidianVault,
    job: &Job,
) -> Result<()> {
    let transcript = db
        .get_transcript(job.transcript_id)?
        .ok_or_else(|| anyhow::anyhow!("No existe la transcripción {}", job.transcript_id))?;

    match job.job_type {
        JobType::Translate => {
            let target_lang = job.target_lang.as_deref().unwrap_or("es");
            let translated = translator
                .translate(&job.input_text, &transcript.detected_lang, target_lang)
                .await?;

            // Encadenar el siguiente job de síntesis Markdown con el texto traducido
            let next_job_id = db.enqueue_job(&NewJob {
                transcript_id: job.transcript_id,
                job_type: JobType::SynthesizeMd,
                target_lang: None,
                input_text: translated,
            })?;

            db.mark_job_done(job.id)?;
            db.insert_metric(&NewMetric {
                job_id: job.id,
                provider: translator.provider_name().to_string(),
                tokens_in: 0,
                tokens_out: 0,
                cost_usd: 0.0,
                output_path: None,
            })?;

            info!(
                job_id = job.id,
                next_job_id,
                "Traducción completada y job SYNTHESIZE_MD encadenado"
            );
        }
        JobType::SynthesizeMd => {
            let profile = Profile::load_by_name(profiles_dir, &transcript.profile)?;
            let related = vault
                .search_bm25(&job.input_text, 3)
                .unwrap_or_else(|err| {
                    warn!(error = %err, "Búsqueda BM25 falló; continuando sin contexto previo");
                    Vec::new()
                })
                .into_iter()
                .map(|hit| format!("[[{}]]: {}", hit.title, hit.snippet))
                .collect();

            let synthesis = llm_chain
                .synthesize(&SynthesisRequest {
                    transcript: job.input_text.clone(),
                    profile: profile.clone(),
                    related_notes: related,
                })
                .await?;

            let output_path = vault.write_note(
                &profile,
                transcript.id,
                &transcript.source_app,
                &synthesis.markdown,
            )?;

            db.mark_job_done(job.id)?;
            db.insert_metric(&NewMetric {
                job_id: job.id,
                provider: synthesis.provider,
                tokens_in: synthesis.tokens_in,
                tokens_out: synthesis.tokens_out,
                cost_usd: synthesis.cost_usd,
                output_path: Some(output_path.display().to_string()),
            })?;

            info!(
                job_id = job.id,
                output = %output_path.display(),
                "Nota Markdown sintetizada y guardada en Obsidian"
            );
        }
    }

    Ok(())
}
