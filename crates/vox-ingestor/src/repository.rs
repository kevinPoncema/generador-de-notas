use anyhow::Result;
use vox_core::{Database, JobType, NewJob, NewTranscript};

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persists_transcript_and_enqueues_synthesize_by_default() -> Result<()> {
        let db = Database::open_in_memory()?;
        let repo = SqliteTranscriptRepository::new(db);

        let result = repo.save_and_enqueue(
            &NewTranscript {
                source_app: "system".to_string(),
                profile: "reunion".to_string(),
                detected_lang: "es".to_string(),
                raw_text: "[00:00:00] Hola equipo".to_string(),
                audio_duration_s: 12,
            },
            None,
        )?;

        assert_eq!(result.job_type, JobType::SynthesizeMd);
        assert!(result.transcript_id > 0);
        assert!(result.job_id > 0);
        Ok(())
    }

    #[test]
    fn persists_transcript_and_enqueues_translate_when_requested() -> Result<()> {
        let db = Database::open_in_memory()?;
        let repo = SqliteTranscriptRepository::new(db);

        let result = repo.save_and_enqueue(
            &NewTranscript {
                source_app: "chrome".to_string(),
                profile: "clase".to_string(),
                detected_lang: "en".to_string(),
                raw_text: "[00:00:00] Hello class".to_string(),
                audio_duration_s: 30,
            },
            Some("es"),
        )?;

        assert_eq!(result.job_type, JobType::Translate);
        Ok(())
    }
}
