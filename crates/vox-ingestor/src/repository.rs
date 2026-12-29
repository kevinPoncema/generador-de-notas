use anyhow::Result;
use vox_core::{
    Database, JobType, NewJob, NewRecording, NewTranscript, TranscribeJobOptions, Transcript,
};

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

pub trait RecordingRepository: Send {
    fn save_recording(&self, recording: &NewRecording) -> Result<i64>;
    fn enqueue_transcribe_job(
        &self,
        recording_id: i64,
        options: &TranscribeJobOptions,
    ) -> Result<i64>;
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
            recording_id: transcript.recording_id,
            transcript_id: Some(transcript_id),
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

impl RecordingRepository for SqliteTranscriptRepository {
    fn save_recording(&self, recording: &NewRecording) -> Result<i64> {
        self.db.insert_recording(recording)
    }

    fn enqueue_transcribe_job(
        &self,
        recording_id: i64,
        options: &TranscribeJobOptions,
    ) -> Result<i64> {
        let payload = serde_json::to_string(options)?;
        self.db.enqueue_job(&NewJob {
            recording_id: Some(recording_id),
            transcript_id: None,
            job_type: JobType::Transcribe,
            target_lang: options.language.clone(),
            input_text: payload,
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
                recording_id: None,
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
    fn persists_recording_and_enqueues_transcribe_job() -> Result<()> {
        let db = Database::open_in_memory()?;
        let repo = SqliteTranscriptRepository::new(db);

        let rec_id = repo.save_recording(&NewRecording {
            title: "Clase 1".to_string(),
            context: Some("Rust".to_string()),
            source_app: "chrome".to_string(),
            profile: "clase".to_string(),
            audio_path: "/data/audio/clase1.wav".to_string(),
            sample_rate: 48_000,
            channels: 2,
            bits_per_sample: 16,
            duration_s: 90,
            file_size_bytes: 17_280_000,
        })?;
        let job_id = repo.enqueue_transcribe_job(
            rec_id,
            &TranscribeJobOptions {
                language: Some("es".to_string()),
                auto_note: true,
                translate_to: None,
                profile: Some("clase".to_string()),
                context: Some("Rust".to_string()),
            },
        )?;
        assert!(rec_id > 0);
        assert!(job_id > 0);
        Ok(())
    }

    #[test]
    fn persists_transcript_and_enqueues_translate_when_requested() -> Result<()> {
        let db = Database::open_in_memory()?;
        let repo = SqliteTranscriptRepository::new(db);

        let result = repo.save_and_enqueue(
            &NewTranscript {
                recording_id: None,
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
