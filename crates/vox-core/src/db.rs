use anyhow::{Context, Result};
use rusqlite::{params, Connection, OptionalExtension, Row};
use std::path::Path;
use std::str::FromStr;

use crate::domain::{
    DashboardStats, Job, JobStatus, JobSummary, JobType, Metric, NewJob, NewMetric,
    NewNoteArtifact, NewRecording, NewTranscript, NoteArtifact, ProfileStat, ProviderStat,
    Recording, RecordingOverview, Transcript, TranscriptSummary,
};

/// Configuración inicial y esquema relacional de SQLite para vox-pipe.
pub const SCHEMA_SQL: &str = r#"
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 5000;
PRAGMA foreign_keys = ON;

-- 1. Artefacto de audio crudo en buena calidad (WAV en disco)
CREATE TABLE IF NOT EXISTS recordings (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    title           TEXT NOT NULL DEFAULT '',
    context         TEXT,
    source_app      TEXT NOT NULL,
    profile         TEXT NOT NULL DEFAULT 'clase',
    audio_path      TEXT NOT NULL,
    sample_rate     INTEGER NOT NULL DEFAULT 48000,
    channels        INTEGER NOT NULL DEFAULT 2,
    bits_per_sample INTEGER NOT NULL DEFAULT 16,
    duration_s      INTEGER NOT NULL DEFAULT 0,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 2. Artefacto de transcripción textual (salida de whisper.cpp)
CREATE TABLE IF NOT EXISTS transcripts (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    recording_id     INTEGER REFERENCES recordings(id),
    title            TEXT NOT NULL DEFAULT '',
    context          TEXT,
    source_app       TEXT NOT NULL,
    profile          TEXT NOT NULL DEFAULT 'general',
    detected_lang    TEXT NOT NULL DEFAULT 'es',
    raw_text         TEXT NOT NULL,
    audio_duration_s INTEGER NOT NULL,
    created_at       TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 3. Artefacto de nota Markdown generada en el Vault de Obsidian
CREATE TABLE IF NOT EXISTS notes (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    recording_id  INTEGER REFERENCES recordings(id),
    transcript_id INTEGER REFERENCES transcripts(id),
    title         TEXT NOT NULL,
    file_path     TEXT NOT NULL,
    provider      TEXT NOT NULL,
    write_mode    TEXT NOT NULL DEFAULT 'created',
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 4. Cola de trabajos desacoplada sobre grabaciones y transcripciones
CREATE TABLE IF NOT EXISTS jobs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    recording_id  INTEGER REFERENCES recordings(id),
    transcript_id INTEGER REFERENCES transcripts(id),
    job_type      TEXT NOT NULL,                 -- 'TRANSCRIBE' | 'TRANSLATE' | 'SYNTHESIZE_MD'
    target_lang   TEXT,                          -- idioma destino/transcripción
    input_text    TEXT NOT NULL DEFAULT '',      -- texto fuente u opciones JSON para TRANSCRIBE
    status        TEXT NOT NULL DEFAULT 'PENDING', -- PENDING | PROCESSING | DONE | FAILED
    attempts      INTEGER NOT NULL DEFAULT 0,
    error_log     TEXT,
    created_at    TEXT NOT NULL DEFAULT (datetime('now')),
    finished_at   TEXT
);

-- 5. Telemetría de costos, tokens y tiempos
CREATE TABLE IF NOT EXISTS metrics (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id        INTEGER NOT NULL REFERENCES jobs(id),
    provider      TEXT NOT NULL,
    tokens_in     INTEGER NOT NULL DEFAULT 0,
    tokens_out    INTEGER NOT NULL DEFAULT 0,
    cost_usd      REAL NOT NULL DEFAULT 0.0,
    output_path   TEXT,
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);
"#;

const INDEXES_SQL: &str = r#"
CREATE INDEX IF NOT EXISTS idx_recordings_created_at ON recordings(id DESC);
CREATE INDEX IF NOT EXISTS idx_transcripts_recording_id ON transcripts(recording_id);
CREATE INDEX IF NOT EXISTS idx_notes_recording_id ON notes(recording_id);
CREATE INDEX IF NOT EXISTS idx_notes_transcript_id ON notes(transcript_id);
CREATE INDEX IF NOT EXISTS idx_jobs_status_id ON jobs(status, id);
CREATE INDEX IF NOT EXISTS idx_jobs_recording_id ON jobs(recording_id);
CREATE INDEX IF NOT EXISTS idx_jobs_transcript_id ON jobs(transcript_id);
CREATE INDEX IF NOT EXISTS idx_metrics_job_id ON metrics(job_id);
"#;

/// Envoltorio sobre SQLite (bundled) con soporte WAL, artefactos y cola atómica con RETURNING.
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
                    format!(
                        "No se pudo crear el directorio padre de SQLite: {}",
                        parent.display()
                    )
                })?;
            }
        }

        let conn = Connection::open(path).with_context(|| {
            format!(
                "No se pudo abrir la base de datos SQLite: {}",
                path.display()
            )
        })?;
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

    /// Aplica PRAGMAs de concurrencia (WAL, NORMAL, busy_timeout), crea tablas, migra e indexa.
    pub fn init_schema(&self) -> Result<()> {
        self.conn
            .execute_batch(SCHEMA_SQL)
            .context("Error al inicializar el esquema SQLite de vox-pipe")?;
        self.ensure_transcript_columns()?;
        self.ensure_jobs_schema()?;
        self.conn
            .execute_batch(INDEXES_SQL)
            .context("Error al crear índices SQLite de vox-pipe")?;
        Ok(())
    }

    fn ensure_transcript_columns(&self) -> Result<()> {
        let columns = self.table_columns("transcripts")?;

        if !columns.iter().any(|(name, _)| name == "title") {
            self.conn.execute(
                "ALTER TABLE transcripts ADD COLUMN title TEXT NOT NULL DEFAULT ''",
                [],
            )?;
        }
        if !columns.iter().any(|(name, _)| name == "context") {
            self.conn
                .execute("ALTER TABLE transcripts ADD COLUMN context TEXT", [])?;
        }
        if !columns.iter().any(|(name, _)| name == "recording_id") {
            self.conn.execute(
                "ALTER TABLE transcripts ADD COLUMN recording_id INTEGER REFERENCES recordings(id)",
                [],
            )?;
        }
        Ok(())
    }

    /// Migra `jobs` heredada (donde `transcript_id` era NOT NULL y no existía `recording_id`).
    fn ensure_jobs_schema(&self) -> Result<()> {
        let columns = self.table_columns("jobs")?;
        let has_recording_id = columns.iter().any(|(name, _)| name == "recording_id");
        let transcript_notnull = columns
            .iter()
            .find(|(name, _)| name == "transcript_id")
            .map(|(_, notnull)| *notnull)
            .unwrap_or(false);

        if has_recording_id && !transcript_notnull {
            return Ok(());
        }

        let recording_expr = if has_recording_id {
            "recording_id"
        } else {
            "NULL"
        };

        let sql = format!(
            r#"
            PRAGMA foreign_keys = OFF;
            BEGIN;
            CREATE TABLE jobs_new (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                recording_id  INTEGER REFERENCES recordings(id),
                transcript_id INTEGER REFERENCES transcripts(id),
                job_type      TEXT NOT NULL,
                target_lang   TEXT,
                input_text    TEXT NOT NULL DEFAULT '',
                status        TEXT NOT NULL DEFAULT 'PENDING',
                attempts      INTEGER NOT NULL DEFAULT 0,
                error_log     TEXT,
                created_at    TEXT NOT NULL DEFAULT (datetime('now')),
                finished_at   TEXT
            );
            INSERT INTO jobs_new (id, recording_id, transcript_id, job_type, target_lang, input_text, status, attempts, error_log, created_at, finished_at)
            SELECT id, {recording_expr}, transcript_id, job_type, target_lang, input_text, status, attempts, error_log, created_at, finished_at
            FROM jobs;
            DROP TABLE jobs;
            ALTER TABLE jobs_new RENAME TO jobs;
            COMMIT;
            PRAGMA foreign_keys = ON;
            "#
        );

        self.conn
            .execute_batch(&sql)
            .context("Error migrando tabla jobs para soportar recording_id y transcript_id nullable")?;
        Ok(())
    }

    fn table_columns(&self, table: &str) -> Result<Vec<(String, bool)>> {
        let mut stmt = self.conn.prepare(&format!("PRAGMA table_info({table})"))?;
        let cols = stmt
            .query_map([], |row| {
                let name: String = row.get(1)?;
                let notnull: i64 = row.get(3)?;
                Ok((name, notnull != 0))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(cols)
    }

    // -------------------------------------------------------------------------
    // Artefacto 1: Grabaciones de audio crudo
    // -------------------------------------------------------------------------

    pub fn insert_recording(&self, item: &NewRecording) -> Result<i64> {
        self.conn.execute(
            r#"
            INSERT INTO recordings (
                title, context, source_app, profile, audio_path,
                sample_rate, channels, bits_per_sample, duration_s, file_size_bytes
            )
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
            "#,
            params![
                item.title,
                item.context,
                item.source_app,
                item.profile,
                item.audio_path,
                item.sample_rate as i64,
                item.channels as i64,
                item.bits_per_sample as i64,
                item.duration_s,
                item.file_size_bytes,
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn get_recording(&self, id: i64) -> Result<Option<Recording>> {
        self.conn
            .query_row(
                r#"
                SELECT id, title, context, source_app, profile, audio_path,
                       sample_rate, channels, bits_per_sample, duration_s, file_size_bytes, created_at
                FROM recordings
                WHERE id = ?1
                "#,
                params![id],
                Self::map_recording_row,
            )
            .optional()
            .context("Error consultando grabación por ID")
    }

    pub fn list_recordings(&self, limit: usize) -> Result<Vec<Recording>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT id, title, context, source_app, profile, audio_path,
                   sample_rate, channels, bits_per_sample, duration_s, file_size_bytes, created_at
            FROM recordings
            ORDER BY id DESC
            LIMIT ?1
            "#,
        )?;
        let rows = stmt.query_map(params![limit as i64], Self::map_recording_row)?;
        let mut items = Vec::new();
        for item in rows {
            items.push(item?);
        }
        Ok(items)
    }

    pub fn list_recordings_overview(&self, limit: usize) -> Result<Vec<RecordingOverview>> {
        let recordings = self.list_recordings(limit)?;
        let mut result = Vec::with_capacity(recordings.len());
        for recording in recordings {
            result.push(self.build_recording_overview(recording)?);
        }
        Ok(result)
    }

    pub fn get_recording_overview(&self, id: i64) -> Result<Option<RecordingOverview>> {
        let Some(recording) = self.get_recording(id)? else {
            return Ok(None);
        };
        Ok(Some(self.build_recording_overview(recording)?))
    }

    fn build_recording_overview(&self, recording: Recording) -> Result<RecordingOverview> {
        let transcripts = self.list_transcripts_for_recording(recording.id)?;
        let notes = self.list_notes_for_recording(recording.id)?;

        let (active_transcribe_job_id, active_transcribe_status, active_transcribe_error) = self
            .latest_job_status_for_recording(recording.id, JobType::Transcribe)?
            .map(|(id, status, err)| (Some(id), Some(status), err))
            .unwrap_or((None, None, None));

        let (active_note_job_id, active_note_status, active_note_error) = self
            .latest_note_job_status_for_recording(recording.id)?
            .map(|(id, status, err)| (Some(id), Some(status), err))
            .unwrap_or((None, None, None));

        Ok(RecordingOverview {
            recording,
            transcripts: transcripts
                .into_iter()
                .map(|t| {
                    let word_count = t.raw_text.split_whitespace().count();
                    let preview: String = t.raw_text.chars().take(180).collect();
                    TranscriptSummary {
                        id: t.id,
                        recording_id: t.recording_id,
                        title: t.title,
                        detected_lang: t.detected_lang,
                        audio_duration_s: t.audio_duration_s,
                        word_count,
                        preview,
                        created_at: t.created_at,
                    }
                })
                .collect(),
            notes,
            active_transcribe_status,
            active_transcribe_job_id,
            active_transcribe_error,
            active_note_status,
            active_note_job_id,
            active_note_error,
        })
    }

    fn latest_job_status_for_recording(
        &self,
        recording_id: i64,
        job_type: JobType,
    ) -> Result<Option<(i64, String, Option<String>)>> {
        self.conn
            .query_row(
                r#"
                SELECT id, status, error_log
                FROM jobs
                WHERE recording_id = ?1 AND job_type = ?2
                ORDER BY
                    CASE status
                        WHEN 'PROCESSING' THEN 0
                        WHEN 'PENDING' THEN 1
                        ELSE 2
                    END ASC,
                    id DESC
                LIMIT 1
                "#,
                params![recording_id, job_type.as_str()],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()
            .context("Error consultando último job de transcripción")
    }

    fn latest_note_job_status_for_recording(
        &self,
        recording_id: i64,
    ) -> Result<Option<(i64, String, Option<String>)>> {
        self.conn
            .query_row(
                r#"
                SELECT j.id, j.status, j.error_log
                FROM jobs j
                LEFT JOIN transcripts t ON t.id = j.transcript_id
                WHERE (j.recording_id = ?1 OR t.recording_id = ?1)
                  AND j.job_type IN ('TRANSLATE', 'SYNTHESIZE_MD')
                ORDER BY
                    CASE j.status
                        WHEN 'PROCESSING' THEN 0
                        WHEN 'PENDING' THEN 1
                        ELSE 2
                    END ASC,
                    j.id DESC
                LIMIT 1
                "#,
                params![recording_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()
            .context("Error consultando último job de síntesis de nota")
    }

    /// Busca si ya existe un job activo (PENDING o PROCESSING) de transcripción para una grabación.
    pub fn find_active_transcribe_job_for_recording(
        &self,
        recording_id: i64,
    ) -> Result<Option<(i64, JobStatus)>> {
        let row: Option<(i64, String)> = self
            .conn
            .query_row(
                r#"
                SELECT id, status
                FROM jobs
                WHERE recording_id = ?1
                  AND job_type = 'TRANSCRIBE'
                  AND status IN ('PENDING', 'PROCESSING')
                ORDER BY
                    CASE status WHEN 'PROCESSING' THEN 0 ELSE 1 END ASC,
                    id ASC
                LIMIT 1
                "#,
                params![recording_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .context("Error verificando transcripción activa")?;

        match row {
            Some((id, status_raw)) => Ok(Some((id, JobStatus::from_str(&status_raw)?))),
            None => Ok(None),
        }
    }

    /// Busca si ya existe un job activo (PENDING o PROCESSING) de síntesis/traducción para una grabación o transcripción.
    pub fn find_active_note_job(
        &self,
        recording_id: Option<i64>,
        transcript_id: i64,
    ) -> Result<Option<(i64, JobStatus)>> {
        let row: Option<(i64, String)> = self
            .conn
            .query_row(
                r#"
                SELECT j.id, j.status
                FROM jobs j
                LEFT JOIN transcripts t ON t.id = j.transcript_id
                WHERE j.job_type IN ('TRANSLATE', 'SYNTHESIZE_MD')
                  AND j.status IN ('PENDING', 'PROCESSING')
                  AND (
                      j.transcript_id = ?1
                      OR (?2 IS NOT NULL AND (j.recording_id = ?2 OR t.recording_id = ?2))
                  )
                ORDER BY
                    CASE j.status WHEN 'PROCESSING' THEN 0 ELSE 1 END ASC,
                    j.id ASC
                LIMIT 1
                "#,
                params![transcript_id, recording_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .context("Error verificando generación de nota activa")?;

        match row {
            Some((id, status_raw)) => Ok(Some((id, JobStatus::from_str(&status_raw)?))),
            None => Ok(None),
        }
    }

    /// Elimina un job en estado PENDING (útil para cancelar duplicados en cola).
    pub fn cancel_pending_job(&self, job_id: i64) -> Result<bool> {
        let affected = self.conn.execute(
            r#"
            DELETE FROM jobs
            WHERE id = ?1 AND status = 'PENDING'
            "#,
            params![job_id],
        )?;
        Ok(affected > 0)
    }

    fn map_recording_row(row: &Row<'_>) -> rusqlite::Result<Recording> {
        Ok(Recording {
            id: row.get(0)?,
            title: row.get(1)?,
            context: row.get(2)?,
            source_app: row.get(3)?,
            profile: row.get(4)?,
            audio_path: row.get(5)?,
            sample_rate: row.get::<_, i64>(6)? as u32,
            channels: row.get::<_, i64>(7)? as u16,
            bits_per_sample: row.get::<_, i64>(8)? as u16,
            duration_s: row.get(9)?,
            file_size_bytes: row.get(10)?,
            created_at: row.get(11)?,
        })
    }

    // -------------------------------------------------------------------------
    // Artefacto 2: Transcripciones textuales
    // -------------------------------------------------------------------------

    /// Inserta una transcripción inmutable y retorna su ID.
    pub fn insert_transcript(&self, item: &NewTranscript) -> Result<i64> {
        self.conn.execute(
            r#"
            INSERT INTO transcripts (recording_id, title, context, source_app, profile, detected_lang, raw_text, audio_duration_s)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
            "#,
            params![
                item.recording_id,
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
                SELECT id, recording_id, title, context, source_app, profile, detected_lang, raw_text, audio_duration_s, created_at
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
            SELECT id, recording_id, title, context, source_app, profile, detected_lang, raw_text, audio_duration_s, created_at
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

    pub fn list_transcripts_for_recording(&self, recording_id: i64) -> Result<Vec<Transcript>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT id, recording_id, title, context, source_app, profile, detected_lang, raw_text, audio_duration_s, created_at
            FROM transcripts
            WHERE recording_id = ?1
            ORDER BY id DESC
            "#,
        )?;
        let rows = stmt.query_map(params![recording_id], Self::map_transcript_row)?;
        let mut items = Vec::new();
        for item in rows {
            items.push(item?);
        }
        Ok(items)
    }

    fn map_transcript_row(row: &Row<'_>) -> rusqlite::Result<Transcript> {
        Ok(Transcript {
            id: row.get(0)?,
            recording_id: row.get(1)?,
            title: row.get(2)?,
            context: row.get(3)?,
            source_app: row.get(4)?,
            profile: row.get(5)?,
            detected_lang: row.get(6)?,
            raw_text: row.get(7)?,
            audio_duration_s: row.get(8)?,
            created_at: row.get(9)?,
        })
    }

    // -------------------------------------------------------------------------
    // Artefacto 3: Notas Markdown generadas en Obsidian
    // -------------------------------------------------------------------------

    pub fn insert_note(&self, note: &NewNoteArtifact) -> Result<i64> {
        self.conn.execute(
            r#"
            INSERT INTO notes (recording_id, transcript_id, title, file_path, provider, write_mode)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6)
            "#,
            params![
                note.recording_id,
                note.transcript_id,
                note.title,
                note.file_path,
                note.provider,
                note.write_mode,
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn get_note(&self, id: i64) -> Result<Option<NoteArtifact>> {
        self.conn
            .query_row(
                r#"
                SELECT id, recording_id, transcript_id, title, file_path, provider, write_mode, created_at
                FROM notes
                WHERE id = ?1
                "#,
                params![id],
                Self::map_note_row,
            )
            .optional()
            .context("Error consultando nota por ID")
    }

    pub fn list_notes(&self, limit: usize) -> Result<Vec<NoteArtifact>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT id, recording_id, transcript_id, title, file_path, provider, write_mode, created_at
            FROM notes
            ORDER BY id DESC
            LIMIT ?1
            "#,
        )?;
        let rows = stmt.query_map(params![limit as i64], Self::map_note_row)?;
        let mut items = Vec::new();
        for item in rows {
            items.push(item?);
        }
        Ok(items)
    }

    pub fn list_notes_for_recording(&self, recording_id: i64) -> Result<Vec<NoteArtifact>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT id, recording_id, transcript_id, title, file_path, provider, write_mode, created_at
            FROM notes
            WHERE recording_id = ?1
            ORDER BY id DESC
            "#,
        )?;
        let rows = stmt.query_map(params![recording_id], Self::map_note_row)?;
        let mut items = Vec::new();
        for item in rows {
            items.push(item?);
        }
        Ok(items)
    }

    fn map_note_row(row: &Row<'_>) -> rusqlite::Result<NoteArtifact> {
        Ok(NoteArtifact {
            id: row.get(0)?,
            recording_id: row.get(1)?,
            transcript_id: row.get(2)?,
            title: row.get(3)?,
            file_path: row.get(4)?,
            provider: row.get(5)?,
            write_mode: row.get(6)?,
            created_at: row.get(7)?,
        })
    }

    // -------------------------------------------------------------------------
    // Cola de Jobs
    // -------------------------------------------------------------------------

    /// Encola un nuevo trabajo en estado PENDING y retorna su ID.
    pub fn enqueue_job(&self, job: &NewJob) -> Result<i64> {
        self.conn.execute(
            r#"
            INSERT INTO jobs (recording_id, transcript_id, job_type, target_lang, input_text, status)
            VALUES (?1, ?2, ?3, ?4, ?5, 'PENDING')
            "#,
            params![
                job.recording_id,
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
            RETURNING id, recording_id, transcript_id, job_type, target_lang, input_text,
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
                COALESCE(j.recording_id, t.recording_id),
                j.transcript_id,
                COALESCE(NULLIF(t.title, ''), NULLIF(r.title, ''), 'Sin título'),
                COALESCE(t.profile, r.profile, 'clase'),
                COALESCE(t.context, r.context),
                j.job_type,
                j.status,
                j.attempts,
                j.error_log,
                (SELECT m.provider FROM metrics m WHERE m.job_id = j.id ORDER BY m.id DESC LIMIT 1),
                (SELECT m.output_path FROM metrics m WHERE m.job_id = j.id ORDER BY m.id DESC LIMIT 1),
                j.created_at,
                j.finished_at
            FROM jobs j
            LEFT JOIN transcripts t ON t.id = j.transcript_id
            LEFT JOIN recordings r ON r.id = COALESCE(j.recording_id, t.recording_id)
            ORDER BY j.id DESC
            LIMIT ?1
            "#,
        )?;

        let rows = stmt.query_map(params![limit as i64], |row| {
            Ok(JobSummary {
                id: row.get(0)?,
                recording_id: row.get(1)?,
                transcript_id: row.get(2)?,
                transcript_title: row.get(3)?,
                profile: row.get(4)?,
                context: row.get(5)?,
                job_type: row.get(6)?,
                status: row.get(7)?,
                attempts: row.get(8)?,
                error_log: row.get(9)?,
                provider: row.get(10)?,
                output_path: row.get(11)?,
                created_at: row.get(12)?,
                finished_at: row.get(13)?,
            })
        })?;

        let mut items = Vec::new();
        for item in rows {
            items.push(item?);
        }
        Ok(items)
    }

    pub fn get_dashboard_stats(&self) -> Result<DashboardStats> {
        let (total_recordings, total_audio_bytes, rec_duration_s): (i64, i64, i64) =
            self.conn.query_row(
                "SELECT COUNT(*), COALESCE(SUM(file_size_bytes), 0), COALESCE(SUM(duration_s), 0) FROM recordings",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )?;

        let (total_transcripts, orphan_transcript_duration_s): (i64, i64) =
            self.conn.query_row(
                r#"
                SELECT
                    COUNT(*),
                    COALESCE(SUM(CASE WHEN recording_id IS NULL THEN audio_duration_s ELSE 0 END), 0)
                FROM transcripts
                "#,
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?;

        let total_notes: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM notes", [], |row| row.get(0))?;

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
            SELECT profile, COUNT(*), COALESCE(SUM(duration_s), 0)
            FROM (
                SELECT profile, duration_s FROM recordings
                UNION ALL
                SELECT profile, audio_duration_s AS duration_s FROM transcripts WHERE recording_id IS NULL
            )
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
            total_recordings,
            total_audio_bytes,
            total_transcripts,
            total_notes,
            total_audio_duration_s: rec_duration_s + orphan_transcript_duration_s,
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
        let recording_id: Option<i64> = row.get(1)?;
        let transcript_id: Option<i64> = row.get(2)?;
        let job_type_raw: String = row.get(3)?;
        let target_lang: Option<String> = row.get(4)?;
        let input_text: String = row.get(5)?;
        let status_raw: String = row.get(6)?;
        let attempts: i64 = row.get(7)?;
        let error_log: Option<String> = row.get(8)?;
        let created_at: String = row.get(9)?;
        let finished_at: Option<String> = row.get(10)?;

        let parsed = (|| -> Result<Job> {
            Ok(Job {
                id,
                recording_id,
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
    fn test_three_artifact_lifecycle_and_atomic_queue() -> Result<()> {
        let db = Database::open_in_memory()?;

        let recording_id = db.insert_recording(&NewRecording {
            title: "Clase sistemas distribuidos".to_string(),
            context: Some("Sistemas Distribuidos".to_string()),
            source_app: "chrome".to_string(),
            profile: "clase".to_string(),
            audio_path: "/data/audio/20261229_clase.wav".to_string(),
            sample_rate: 48_000,
            channels: 2,
            bits_per_sample: 16,
            duration_s: 120,
            file_size_bytes: 23_040_000,
        })?;

        let transcribe_job_id = db.enqueue_job(&NewJob {
            recording_id: Some(recording_id),
            transcript_id: None,
            job_type: JobType::Transcribe,
            target_lang: Some("es".to_string()),
            input_text: "{}".to_string(),
        })?;

        let claimed_t = db.claim_next_job()?.expect("Debe reclamar TRANSCRIBE");
        assert_eq!(claimed_t.id, transcribe_job_id);
        assert_eq!(claimed_t.job_type, JobType::Transcribe);
        assert_eq!(claimed_t.recording_id, Some(recording_id));
        assert_eq!(claimed_t.transcript_id, None);
        db.mark_job_done(transcribe_job_id)?;

        let transcript_id = db.insert_transcript(&NewTranscript {
            recording_id: Some(recording_id),
            title: "Clase sistemas distribuidos".to_string(),
            context: Some("Sistemas Distribuidos".to_string()),
            source_app: "chrome".to_string(),
            profile: "clase".to_string(),
            detected_lang: "es".to_string(),
            raw_text: "[00:00:05] Bienvenidos a sistemas distribuidos.".to_string(),
            audio_duration_s: 120,
        })?;

        let note_id = db.insert_note(&NewNoteArtifact {
            recording_id: Some(recording_id),
            transcript_id: Some(transcript_id),
            title: "Sistemas Distribuidos".to_string(),
            file_path: "/vault/Clases/Sistemas Distribuidos/sistemas.md".to_string(),
            provider: "gemini:flash".to_string(),
            write_mode: "created".to_string(),
        })?;
        assert!(note_id > 0);

        let overview = db
            .get_recording_overview(recording_id)?
            .expect("Debe existir overview");
        assert_eq!(overview.transcripts.len(), 1);
        assert_eq!(overview.notes.len(), 1);
        assert_eq!(overview.active_transcribe_status.as_deref(), Some("DONE"));

        let stats = db.get_dashboard_stats()?;
        assert_eq!(stats.total_recordings, 1);
        assert_eq!(stats.total_transcripts, 1);
        assert_eq!(stats.total_notes, 1);
        assert_eq!(stats.total_audio_duration_s, 120);
        assert_eq!(stats.total_audio_bytes, 23_040_000);
        Ok(())
    }

    #[test]
    fn test_migrates_legacy_transcripts_and_jobs_tables() -> Result<()> {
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

            CREATE TABLE jobs (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                transcript_id INTEGER NOT NULL REFERENCES transcripts(id),
                job_type      TEXT NOT NULL,
                target_lang   TEXT,
                input_text    TEXT NOT NULL,
                status        TEXT NOT NULL DEFAULT 'PENDING',
                attempts      INTEGER NOT NULL DEFAULT 0,
                error_log     TEXT,
                created_at    TEXT NOT NULL DEFAULT (datetime('now')),
                finished_at   TEXT
            );
            INSERT INTO jobs (transcript_id, job_type, input_text, status)
            VALUES (1, 'SYNTHESIZE_MD', '[00:00:00] Dato previo', 'DONE');
            "#,
        )?;

        let db = Database { conn };
        db.init_schema()?;

        let stored = db.get_transcript(1)?.expect("Debe conservar fila previa");
        assert_eq!(stored.title, "");
        assert_eq!(stored.recording_id, None);
        assert_eq!(stored.raw_text, "[00:00:00] Dato previo");

        let job_id = db.enqueue_job(&NewJob {
            recording_id: None,
            transcript_id: None,
            job_type: JobType::Transcribe,
            target_lang: Some("es".to_string()),
            input_text: "{}".to_string(),
        })?;
        assert!(job_id > 1);
        assert_eq!(db.list_recent_jobs(10)?.len(), 2);
        Ok(())
    }

    #[test]
    fn test_recover_stuck_and_requeue_jobs() -> Result<()> {
        let db = Database::open_in_memory()?;
        let transcript_id = db.insert_transcript(&NewTranscript {
            recording_id: None,
            title: "Test".to_string(),
            context: None,
            source_app: "system".to_string(),
            profile: "reunion".to_string(),
            detected_lang: "es".to_string(),
            raw_text: "[00:00:00] Hola".to_string(),
            audio_duration_s: 10,
        })?;
        let job_id = db.enqueue_job(&NewJob {
            recording_id: None,
            transcript_id: Some(transcript_id),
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
            recording_id: None,
            title: "Clase Raft".to_string(),
            context: Some("Sistemas".to_string()),
            source_app: "chrome".to_string(),
            profile: "clase".to_string(),
            detected_lang: "es".to_string(),
            raw_text: "[00:00:00] Raft".to_string(),
            audio_duration_s: 300,
        })?;
        let t2 = db.insert_transcript(&NewTranscript {
            recording_id: None,
            title: "Daily".to_string(),
            context: None,
            source_app: "system".to_string(),
            profile: "reunion".to_string(),
            detected_lang: "es".to_string(),
            raw_text: "[00:00:00] Daily".to_string(),
            audio_duration_s: 120,
        })?;

        let j1 = db.enqueue_job(&NewJob {
            recording_id: None,
            transcript_id: Some(t1),
            job_type: JobType::SynthesizeMd,
            target_lang: None,
            input_text: "Raft".to_string(),
        })?;
        let j2 = db.enqueue_job(&NewJob {
            recording_id: None,
            transcript_id: Some(t2),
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
