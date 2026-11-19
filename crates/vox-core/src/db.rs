use anyhow::{Context, Result};
use rusqlite::{params, Connection, OptionalExtension, Row};
use std::path::Path;
use std::str::FromStr;

use crate::domain::{
    DashboardStats, Job, JobStatus, JobSummary, JobType, Metric, NewJob, NewMetric, NewTranscript,
    ProfileStat, ProviderStat, Transcript,
};

/// Configuración inicial y esquema relacional de SQLite para vox-pipe.
pub const SCHEMA_SQL: &str = r#"
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 5000;
PRAGMA foreign_keys = ON;

-- 1. Fuente de verdad inmutable (lo que sale de whisper.cpp)
CREATE TABLE IF NOT EXISTS transcripts (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    title            TEXT NOT NULL DEFAULT '',
    context          TEXT,
    source_app       TEXT NOT NULL,              -- "chrome", "zoom", "teams", "obs"
    profile          TEXT NOT NULL DEFAULT 'general', -- "clase", "reunion", "charla"
    detected_lang    TEXT NOT NULL DEFAULT 'es',
    raw_text         TEXT NOT NULL,              -- Con timestamps [00:12:04]
    audio_duration_s INTEGER NOT NULL,
    created_at       TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 2. Cola de trabajos extensibles sobre una transcripción
CREATE TABLE IF NOT EXISTS jobs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    transcript_id INTEGER NOT NULL REFERENCES transcripts(id),
    job_type      TEXT NOT NULL,                 -- 'TRANSLATE' | 'SYNTHESIZE_MD'
    target_lang   TEXT,                          -- ej. 'es' (si job_type = 'TRANSLATE')
    input_text    TEXT NOT NULL,                 -- Texto original o ya traducido
    status        TEXT NOT NULL DEFAULT 'PENDING', -- PENDING | PROCESSING | DONE | FAILED
    attempts      INTEGER NOT NULL DEFAULT 0,
    error_log     TEXT,
    created_at    TEXT NOT NULL DEFAULT (datetime('now')),
    finished_at   TEXT
);

-- 3. Telemetría de costos, tokens y tiempos
CREATE TABLE IF NOT EXISTS metrics (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id        INTEGER NOT NULL REFERENCES jobs(id),
    provider      TEXT NOT NULL,                 -- "local-whisper", "local-nllb", "gemini", "deepseek"
    tokens_in     INTEGER NOT NULL DEFAULT 0,
    tokens_out    INTEGER NOT NULL DEFAULT 0,
    cost_usd      REAL NOT NULL DEFAULT 0.0,
    output_path   TEXT,
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_jobs_status_id ON jobs(status, id);
CREATE INDEX IF NOT EXISTS idx_jobs_transcript_id ON jobs(transcript_id);
CREATE INDEX IF NOT EXISTS idx_metrics_job_id ON metrics(job_id);
"#;

/// Envoltorio sobre SQLite (bundled) con soporte WAL y cola atómica con RETURNING.
pub struct Database {
    conn: Connection,
}

impl Database {
    /// Abre (o crea) la base de datos SQLite en disco e inicializa PRAGMAs y tablas.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("No se pudo crear el directorio padre de SQLite: {}", parent.display())
                })?;
            }
        }

        let conn = Connection::open(path)
            .with_context(|| format!("No se pudo abrir la base de datos SQLite: {}", path.display()))?;
        let db = Self { conn };
        db.init_schema()?;
        Ok(db)
    }

    /// Crea una base de datos en memoria (útil para pruebas unitarias).
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()
            .context("No se pudo crear base de datos SQLite en memoria")?;
        let db = Self { conn };
        db.init_schema()?;
        Ok(db)
    }

    /// Aplica PRAGMAs de concurrencia (WAL, NORMAL, busy_timeout) y crea el esquema inicial.
    pub fn init_schema(&self) -> Result<()> {
        self.conn
            .execute_batch(SCHEMA_SQL)
            .context("Error al inicializar el esquema SQLite de vox-pipe")?;
        self.ensure_transcript_columns()?;
        Ok(())
    }

    fn ensure_transcript_columns(&self) -> Result<()> {
        let mut stmt = self.conn.prepare("PRAGMA table_info(transcripts)")?;
        let columns: Vec<String> = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        if !columns.iter().any(|col| col == "title") {
            self.conn.execute(
                "ALTER TABLE transcripts ADD COLUMN title TEXT NOT NULL DEFAULT ''",
                [],
            )?;
        }
        if !columns.iter().any(|col| col == "context") {
            self.conn.execute(
                "ALTER TABLE transcripts ADD COLUMN context TEXT",
                [],
            )?;
        }
        Ok(())
    }

    /// Inserta una transcripción inmutable y retorna su ID.
    pub fn insert_transcript(&self, item: &NewTranscript) -> Result<i64> {
        self.conn.execute(
            r#"
            INSERT INTO transcripts (title, context, source_app, profile, detected_lang, raw_text, audio_duration_s)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
            "#,
            params![
                item.title,
                item.context,
                item.source_app,
                item.profile,
                item.detected_lang,
                item.raw_text,
                item.audio_duration_s
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Obtiene una transcripción por su ID.
    pub fn get_transcript(&self, id: i64) -> Result<Option<Transcript>> {
        self.conn
            .query_row(
                r#"
                SELECT id, title, context, source_app, profile, detected_lang, raw_text, audio_duration_s, created_at
                FROM transcripts
                WHERE id = ?1
                "#,
                params![id],
                Self::map_transcript_row,
            )
            .optional()
            .context("Error consultando transcripción por ID")
    }

    pub fn list_transcripts(&self, limit: usize) -> Result<Vec<Transcript>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT id, title, context, source_app, profile, detected_lang, raw_text, audio_duration_s, created_at
            FROM transcripts
            ORDER BY id DESC
            LIMIT ?1
            "#,
        )?;

        let rows = stmt.query_map(params![limit as i64], Self::map_transcript_row)?;
        let mut items = Vec::new();
        for item in rows {
            items.push(item?);
        }
        Ok(items)
    }

    fn map_transcript_row(row: &Row<'_>) -> rusqlite::Result<Transcript> {
        Ok(Transcript {
            id: row.get(0)?,
            title: row.get(1)?,
            context: row.get(2)?,
            source_app: row.get(3)?,
            profile: row.get(4)?,
            detected_lang: row.get(5)?,
            raw_text: row.get(6)?,
            audio_duration_s: row.get(7)?,
            created_at: row.get(8)?,
        })
    }

    /// Encola un nuevo trabajo en estado PENDING y retorna su ID.
    pub fn enqueue_job(&self, job: &NewJob) -> Result<i64> {
        self.conn.execute(
            r#"
            INSERT INTO jobs (transcript_id, job_type, target_lang, input_text, status)
            VALUES (?1, ?2, ?3, ?4, 'PENDING')
            "#,
            params![
                job.transcript_id,
                job.job_type.as_str(),
                job.target_lang,
                job.input_text
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Toma de forma atómica el siguiente job PENDING usando `UPDATE ... RETURNING`.
    pub fn claim_next_job(&self) -> Result<Option<Job>> {
        let mut stmt = self.conn.prepare(
            r#"
            UPDATE jobs
            SET status = 'PROCESSING',
                attempts = attempts + 1
            WHERE id = (
                SELECT id
                FROM jobs
                WHERE status = 'PENDING'
                ORDER BY id ASC
                LIMIT 1
            )
            RETURNING id, transcript_id, job_type, target_lang, input_text,
                      status, attempts, error_log, created_at, finished_at
            "#,
        )?;

        let row = stmt
            .query_row([], Self::map_job_row)
            .optional()
            .context("Error reclamando el siguiente job de la cola")?;

        row.transpose()
    }

    /// Marca un job como completado con marca de tiempo `finished_at`.
    pub fn mark_job_done(&self, job_id: i64) -> Result<()> {
        self.conn.execute(
            r#"
            UPDATE jobs
            SET status = 'DONE',
                error_log = NULL,
                finished_at = datetime('now')
            WHERE id = ?1
            "#,
            params![job_id],
        )?;
        Ok(())
    }

    /// Marca un job como fallido guardando el detalle del error.
    pub fn mark_job_failed(&self, job_id: i64, error: &str) -> Result<()> {
        self.conn.execute(
            r#"
            UPDATE jobs
            SET status = 'FAILED',
                error_log = ?2,
                finished_at = datetime('now')
            WHERE id = ?1
            "#,
            params![job_id, error],
        )?;
        Ok(())
    }

    pub fn requeue_job_with_error(&self, job_id: i64, error: &str) -> Result<()> {
        self.conn.execute(
            r#"
            UPDATE jobs
            SET status = 'PENDING',
                error_log = ?2
            WHERE id = ?1
            "#,
            params![job_id, error],
        )?;
        Ok(())
    }

    pub fn recover_stuck_jobs(&self) -> Result<usize> {
        let affected = self.conn.execute(
            r#"
            UPDATE jobs
            SET status = 'PENDING'
            WHERE status = 'PROCESSING'
            "#,
            [],
        )?;
        Ok(affected)
    }

    pub fn retry_job(&self, job_id: i64) -> Result<bool> {
        let affected = self.conn.execute(
            r#"
            UPDATE jobs
            SET status = 'PENDING',
                attempts = 0,
                error_log = NULL,
                finished_at = NULL
            WHERE id = ?1 AND status = 'FAILED'
            "#,
            params![job_id],
        )?;
        Ok(affected > 0)
    }

    pub fn retry_all_failed_jobs(&self) -> Result<usize> {
        let affected = self.conn.execute(
            r#"
            UPDATE jobs
            SET status = 'PENDING',
                attempts = 0,
                error_log = NULL,
                finished_at = NULL
            WHERE status = 'FAILED'
            "#,
            [],
        )?;
        Ok(affected)
    }

    pub fn list_recent_jobs(&self, limit: usize) -> Result<Vec<JobSummary>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT
                j.id,
                j.transcript_id,
                t.title,
                t.profile,
                t.context,
                j.job_type,
                j.status,
                j.attempts,
                j.error_log,
                (SELECT m.provider FROM metrics m WHERE m.job_id = j.id ORDER BY m.id DESC LIMIT 1),
                (SELECT m.output_path FROM metrics m WHERE m.job_id = j.id ORDER BY m.id DESC LIMIT 1),
                j.created_at,
                j.finished_at
            FROM jobs j
            INNER JOIN transcripts t ON t.id = j.transcript_id
            ORDER BY j.id DESC
            LIMIT ?1
            "#,
        )?;

        let rows = stmt.query_map(params![limit as i64], |row| {
            Ok(JobSummary {
                id: row.get(0)?,
                transcript_id: row.get(1)?,
                transcript_title: row.get(2)?,
                profile: row.get(3)?,
                context: row.get(4)?,
                job_type: row.get(5)?,
                status: row.get(6)?,
                attempts: row.get(7)?,
                error_log: row.get(8)?,
                provider: row.get(9)?,
                output_path: row.get(10)?,
                created_at: row.get(11)?,
                finished_at: row.get(12)?,
            })
        })?;

        let mut items = Vec::new();
        for item in rows {
            items.push(item?);
        }
        Ok(items)
    }

    pub fn get_dashboard_stats(&self) -> Result<DashboardStats> {
        let (total_transcripts, total_audio_duration_s): (i64, i64) = self.conn.query_row(
            "SELECT COUNT(*), COALESCE(SUM(audio_duration_s), 0) FROM transcripts",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;

        let (jobs_pending, jobs_processing, jobs_done, jobs_failed): (i64, i64, i64, i64) =
            self.conn.query_row(
                r#"
                SELECT
                    COALESCE(SUM(CASE WHEN status = 'PENDING' THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN status = 'PROCESSING' THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN status = 'DONE' THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN status = 'FAILED' THEN 1 ELSE 0 END), 0)
                FROM jobs
                "#,
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )?;

        let (total_tokens_in, total_tokens_out, total_cost_usd): (i64, i64, f64) =
            self.conn.query_row(
                r#"
                SELECT
                    COALESCE(SUM(tokens_in), 0),
                    COALESCE(SUM(tokens_out), 0),
                    COALESCE(SUM(cost_usd), 0.0)
                FROM metrics
                "#,
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )?;

        let mut provider_stmt = self.conn.prepare(
            r#"
            SELECT provider, COUNT(*), COALESCE(SUM(tokens_in), 0), COALESCE(SUM(tokens_out), 0), COALESCE(SUM(cost_usd), 0.0)
            FROM metrics
            GROUP BY provider
            ORDER BY COUNT(*) DESC, provider ASC
            "#,
        )?;
        let by_provider = provider_stmt
            .query_map([], |row| {
                Ok(ProviderStat {
                    provider: row.get(0)?,
                    calls: row.get(1)?,
                    tokens_in: row.get(2)?,
                    tokens_out: row.get(3)?,
                    cost_usd: row.get(4)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let mut profile_stmt = self.conn.prepare(
            r#"
            SELECT profile, COUNT(*), COALESCE(SUM(audio_duration_s), 0)
            FROM transcripts
            GROUP BY profile
            ORDER BY COUNT(*) DESC, profile ASC
            "#,
        )?;
        let by_profile = profile_stmt
            .query_map([], |row| {
                Ok(ProfileStat {
                    profile: row.get(0)?,
                    transcripts_count: row.get(1)?,
                    total_audio_s: row.get(2)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        Ok(DashboardStats {
            total_transcripts,
            total_audio_duration_s,
            jobs_pending,
            jobs_processing,
            jobs_done,
            jobs_failed,
            total_tokens_in,
            total_tokens_out,
            total_cost_usd,
            by_provider,
            by_profile,
        })
    }

    /// Inserta un registro de telemetría asociado a un job.
    pub fn insert_metric(&self, metric: &NewMetric) -> Result<i64> {
        self.conn.execute(
            r#"
            INSERT INTO metrics (job_id, provider, tokens_in, tokens_out, cost_usd, output_path)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6)
            "#,
            params![
                metric.job_id,
                metric.provider,
                metric.tokens_in,
                metric.tokens_out,
                metric.cost_usd,
                metric.output_path
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Lista las métricas registradas para un job específico.
    pub fn list_metrics_for_job(&self, job_id: i64) -> Result<Vec<Metric>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT id, job_id, provider, tokens_in, tokens_out, cost_usd, output_path, created_at
            FROM metrics
            WHERE job_id = ?1
            ORDER BY id ASC
            "#,
        )?;

        let rows = stmt.query_map(params![job_id], |row| {
            Ok(Metric {
                id: row.get(0)?,
                job_id: row.get(1)?,
                provider: row.get(2)?,
                tokens_in: row.get(3)?,
                tokens_out: row.get(4)?,
                cost_usd: row.get(5)?,
                output_path: row.get(6)?,
                created_at: row.get(7)?,
            })
        })?;

        let mut metrics = Vec::new();
        for item in rows {
            metrics.push(item?);
        }
        Ok(metrics)
    }

    fn map_job_row(row: &Row<'_>) -> rusqlite::Result<Result<Job>> {
        let id: i64 = row.get(0)?;
        let transcript_id: i64 = row.get(1)?;
        let job_type_raw: String = row.get(2)?;
        let target_lang: Option<String> = row.get(3)?;
        let input_text: String = row.get(4)?;
        let status_raw: String = row.get(5)?;
        let attempts: i64 = row.get(6)?;
        let error_log: Option<String> = row.get(7)?;
        let created_at: String = row.get(8)?;
        let finished_at: Option<String> = row.get(9)?;

        let parsed = (|| -> Result<Job> {
            Ok(Job {
                id,
                transcript_id,
                job_type: JobType::from_str(&job_type_raw)?,
                target_lang,
                input_text,
                status: JobStatus::from_str(&status_raw)?,
                attempts,
                error_log,
                created_at,
                finished_at,
            })
        })();

        Ok(parsed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_transcript_atomic_job_queue_and_metrics() -> Result<()> {
        let db = Database::open_in_memory()?;

        let transcript_id = db.insert_transcript(&NewTranscript {
            title: "Clase sistemas distribuidos".to_string(),
            context: Some("Sistemas Distribuidos".to_string()),
            source_app: "chrome".to_string(),
            profile: "clase".to_string(),
            detected_lang: "en".to_string(),
            raw_text: "[00:00:05] Welcome to distributed systems.".to_string(),
            audio_duration_s: 120,
        })?;

        let stored = db
            .get_transcript(transcript_id)?
            .expect("La transcripción debería existir");
        assert_eq!(stored.title, "Clase sistemas distribuidos");
        assert_eq!(stored.context.as_deref(), Some("Sistemas Distribuidos"));
        assert_eq!(stored.source_app, "chrome");
        assert_eq!(stored.profile, "clase");

        let listed = db.list_transcripts(10)?;
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, transcript_id);

        let job_id = db.enqueue_job(&NewJob {
            transcript_id,
            job_type: JobType::Translate,
            target_lang: Some("es".to_string()),
            input_text: stored.raw_text.clone(),
        })?;

        let claimed = db
            .claim_next_job()?
            .expect("Debe existir un job pendiente para reclamar");
        assert_eq!(claimed.id, job_id);
        assert_eq!(claimed.status, JobStatus::Processing);
        assert_eq!(claimed.attempts, 1);
        assert_eq!(claimed.job_type, JobType::Translate);

        // No debe quedar otro job PENDING
        assert!(db.claim_next_job()?.is_none());

        db.mark_job_done(job_id)?;
        db.insert_metric(&NewMetric {
            job_id,
            provider: "local-nllb".to_string(),
            tokens_in: 42,
            tokens_out: 48,
            cost_usd: 0.0,
            output_path: None,
        })?;

        let metrics = db.list_metrics_for_job(job_id)?;
        assert_eq!(metrics.len(), 1);
        assert_eq!(metrics[0].provider, "local-nllb");
        Ok(())
    }

    #[test]
    fn test_migrates_legacy_transcripts_table_without_title() -> Result<()> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch(
            r#"
            CREATE TABLE transcripts (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                source_app       TEXT NOT NULL,
                profile          TEXT NOT NULL DEFAULT 'general',
                detected_lang    TEXT NOT NULL DEFAULT 'es',
                raw_text         TEXT NOT NULL,
                audio_duration_s INTEGER NOT NULL,
                created_at       TEXT NOT NULL DEFAULT (datetime('now'))
            );
            INSERT INTO transcripts (source_app, profile, detected_lang, raw_text, audio_duration_s)
            VALUES ('chrome', 'clase', 'es', '[00:00:00] Dato previo', 45);
            "#,
        )?;

        let db = Database { conn };
        db.init_schema()?;

        let stored = db.get_transcript(1)?.expect("Debe conservar fila previa");
        assert_eq!(stored.title, "");
        assert_eq!(stored.context, None);
        assert_eq!(stored.raw_text, "[00:00:00] Dato previo");
        Ok(())
    }

    #[test]
    fn test_recover_stuck_and_requeue_jobs() -> Result<()> {
        let db = Database::open_in_memory()?;
        let transcript_id = db.insert_transcript(&NewTranscript {
            title: "Test".to_string(),
            context: None,
            source_app: "system".to_string(),
            profile: "reunion".to_string(),
            detected_lang: "es".to_string(),
            raw_text: "[00:00:00] Hola".to_string(),
            audio_duration_s: 10,
        })?;
        let job_id = db.enqueue_job(&NewJob {
            transcript_id,
            job_type: JobType::SynthesizeMd,
            target_lang: None,
            input_text: "[00:00:00] Hola".to_string(),
        })?;

        let claimed = db.claim_next_job()?.expect("Debe reclamar el job");
        assert_eq!(claimed.id, job_id);
        assert_eq!(claimed.attempts, 1);

        assert_eq!(db.recover_stuck_jobs()?, 1);
        let reclaimed = db.claim_next_job()?.expect("Debe volver a reclamar tras recovery");
        assert_eq!(reclaimed.attempts, 2);

        db.requeue_job_with_error(job_id, "HTTP 429 rate limit")?;
        let retried = db.claim_next_job()?.expect("Debe volver a reclamar tras requeue");
        assert_eq!(retried.attempts, 3);
        assert_eq!(retried.error_log.as_deref(), Some("HTTP 429 rate limit"));
        Ok(())
    }

    #[test]
    fn test_dashboard_stats_recent_jobs_and_retry_failed() -> Result<()> {
        let db = Database::open_in_memory()?;
        let t1 = db.insert_transcript(&NewTranscript {
            title: "Clase Raft".to_string(),
            context: Some("Sistemas".to_string()),
            source_app: "chrome".to_string(),
            profile: "clase".to_string(),
            detected_lang: "es".to_string(),
            raw_text: "[00:00:00] Raft".to_string(),
            audio_duration_s: 300,
        })?;
        let t2 = db.insert_transcript(&NewTranscript {
            title: "Daily".to_string(),
            context: None,
            source_app: "system".to_string(),
            profile: "reunion".to_string(),
            detected_lang: "es".to_string(),
            raw_text: "[00:00:00] Daily".to_string(),
            audio_duration_s: 120,
        })?;

        let j1 = db.enqueue_job(&NewJob {
            transcript_id: t1,
            job_type: JobType::SynthesizeMd,
            target_lang: None,
            input_text: "Raft".to_string(),
        })?;
        let j2 = db.enqueue_job(&NewJob {
            transcript_id: t2,
            job_type: JobType::SynthesizeMd,
            target_lang: None,
            input_text: "Daily".to_string(),
        })?;

        db.mark_job_done(j1)?;
        db.insert_metric(&NewMetric {
            job_id: j1,
            provider: "openrouter:deepseek/deepseek-v3.2".to_string(),
            tokens_in: 1200,
            tokens_out: 450,
            cost_usd: 0.0025,
            output_path: Some("/vault/Clases/Sistemas/raft.md".to_string()),
        })?;
        db.mark_job_failed(j2, "Timeout")?;

        let stats = db.get_dashboard_stats()?;
        assert_eq!(stats.total_transcripts, 2);
        assert_eq!(stats.total_audio_duration_s, 420);
        assert_eq!(stats.jobs_done, 1);
        assert_eq!(stats.jobs_failed, 1);
        assert_eq!(stats.total_tokens_in, 1200);
        assert_eq!(stats.total_tokens_out, 450);
        assert_eq!(stats.by_provider.len(), 1);
        assert_eq!(stats.by_profile.len(), 2);

        let jobs = db.list_recent_jobs(10)?;
        assert_eq!(jobs.len(), 2);
        assert_eq!(jobs[1].output_path.as_deref(), Some("/vault/Clases/Sistemas/raft.md"));

        assert!(db.retry_job(j2)?);
        assert!(!db.retry_job(j2)?);
        let stats_after = db.get_dashboard_stats()?;
        assert_eq!(stats_after.jobs_failed, 0);
        assert_eq!(stats_after.jobs_pending, 1);
        Ok(())
    }
}
