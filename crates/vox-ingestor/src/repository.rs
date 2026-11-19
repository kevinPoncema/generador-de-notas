use anyhow::Result;
use vox_core::{Database, JobType, NewJob, NewTranscript, Transcript};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistedIngestion {
    pub transcript_id: i64,
    pub job_id: i64,
    pub job_type: JobType,
}

pub trait TranscriptRepository: Send {
    fn save_and_enqueue(
        &self,
        transcript: &NewTranscript,
        translate_to: Option<&str>,
    ) -> Result<PersistedIngestion>;
}

pub trait TranscriptQuery: Send {
    fn find_transcript(&self, id: i64) -> Result<Option<Transcript>>;
    fn list_transcripts(&self, limit: usize) -> Result<Vec<Transcript>>;
}

pub struct SqliteTranscriptRepository {
    db: Database,
}

impl SqliteTranscriptRepository {
    pub fn new(db: Database) -> Self {
        Self { db }
    }
}

impl TranscriptRepository for SqliteTranscriptRepository {
    fn save_and_enqueue(
        &self,
        transcript: &NewTranscript,
        translate_to: Option<&str>,
    ) -> Result<PersistedIngestion> {
        let transcript_id = self.db.insert_transcript(transcript)?;

        let (job_type, target_lang) = match translate_to {
            Some(lang) => (JobType::Translate, Some(lang.to_string())),
            None => (JobType::SynthesizeMd, None),
        };

        let job_id = self.db.enqueue_job(&NewJob {
            transcript_id,
            job_type,
            target_lang,
            input_text: transcript.raw_text.clone(),
        })?;

        Ok(PersistedIngestion {
            transcript_id,
            job_id,
            job_type,
        })
    }
}

impl TranscriptQuery for SqliteTranscriptRepository {
    fn find_transcript(&self, id: i64) -> Result<Option<Transcript>> {
        self.db.get_transcript(id)
    }

    fn list_transcripts(&self, limit: usize) -> Result<Vec<Transcript>> {
        self.db.list_transcripts(limit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persists_transcript_and_enqueues_synthesize_by_default() -> Result<()> {
        let db = Database::open_in_memory()?;
        let repo = SqliteTranscriptRepository::new(db);

        let result = repo.save_and_enqueue(
            &NewTranscript {
                title: "Reunión semanal".to_string(),
                context: Some("Cliente Acme".to_string()),
                source_app: "system".to_string(),
                profile: "reunion".to_string(),
                detected_lang: "es".to_string(),
                raw_text: "[00:00:00] Hola equipo".to_string(),
                audio_duration_s: 12,
            },
            None,
        )?;

        assert_eq!(result.job_type, JobType::SynthesizeMd);
        let found = repo
            .find_transcript(result.transcript_id)?
            .expect("Debe existir la transcripción");
        assert_eq!(found.title, "Reunión semanal");
        assert_eq!(found.context.as_deref(), Some("Cliente Acme"));
        assert_eq!(repo.list_transcripts(10)?.len(), 1);
        Ok(())
    }

    #[test]
    fn persists_transcript_and_enqueues_translate_when_requested() -> Result<()> {
        let db = Database::open_in_memory()?;
        let repo = SqliteTranscriptRepository::new(db);

        let result = repo.save_and_enqueue(
            &NewTranscript {
                title: "Distributed Systems".to_string(),
                context: None,
                source_app: "chrome".to_string(),
                profile: "clase".to_string(),
                detected_lang: "en".to_string(),
                raw_text: "[00:00:00] Hello class".to_string(),
                audio_duration_s: 30,
            },
            Some("es"),
        )?;

        assert_eq!(result.job_type, JobType::Translate);
        assert!(repo.find_transcript(999)?.is_none());
        Ok(())
    }
}
