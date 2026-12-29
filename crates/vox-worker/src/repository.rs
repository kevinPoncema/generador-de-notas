use anyhow::Result;
use vox_core::{
    Database, Job, NewJob, NewMetric, NewNoteArtifact, NewTranscript, Recording, Transcript,
};

pub trait WorkerRepository: Send {
    fn recover_stuck_jobs(&self) -> Result<usize>;
    fn claim_next_job(&self) -> Result<Option<Job>>;
    fn get_recording(&self, id: i64) -> Result<Option<Recording>>;
    fn get_transcript(&self, id: i64) -> Result<Option<Transcript>>;
    fn insert_transcript(&self, transcript: &NewTranscript) -> Result<i64>;
    fn insert_note(&self, note: &NewNoteArtifact) -> Result<i64>;
    fn enqueue_job(&self, job: &NewJob) -> Result<i64>;
    fn mark_job_done(&self, job_id: i64) -> Result<()>;
    fn requeue_job_with_error(&self, job_id: i64, error: &str) -> Result<()>;
    fn mark_job_failed(&self, job_id: i64, error: &str) -> Result<()>;
    fn insert_metric(&self, metric: &NewMetric) -> Result<i64>;
}

pub struct SqliteWorkerRepository {
    db: Database,
}

impl SqliteWorkerRepository {
    pub fn new(db: Database) -> Self {
        Self { db }
    }
}

impl WorkerRepository for SqliteWorkerRepository {
    fn recover_stuck_jobs(&self) -> Result<usize> {
        self.db.recover_stuck_jobs()
    }

    fn claim_next_job(&self) -> Result<Option<Job>> {
        self.db.claim_next_job()
    }

    fn get_recording(&self, id: i64) -> Result<Option<Recording>> {
        self.db.get_recording(id)
    }

    fn get_transcript(&self, id: i64) -> Result<Option<Transcript>> {
        self.db.get_transcript(id)
    }

    fn insert_transcript(&self, transcript: &NewTranscript) -> Result<i64> {
        self.db.insert_transcript(transcript)
    }

    fn insert_note(&self, note: &NewNoteArtifact) -> Result<i64> {
        self.db.insert_note(note)
    }

    fn enqueue_job(&self, job: &NewJob) -> Result<i64> {
        self.db.enqueue_job(job)
    }

    fn mark_job_done(&self, job_id: i64) -> Result<()> {
        self.db.mark_job_done(job_id)
    }

    fn requeue_job_with_error(&self, job_id: i64, error: &str) -> Result<()> {
        self.db.requeue_job_with_error(job_id, error)
    }

    fn mark_job_failed(&self, job_id: i64, error: &str) -> Result<()> {
        self.db.mark_job_failed(job_id, error)
    }

    fn insert_metric(&self, metric: &NewMetric) -> Result<i64> {
        self.db.insert_metric(metric)
    }
}
