use axum::body::Body;
use axum::extract::{Path, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::io::SeekFrom;
use std::path::Path as StdPath;
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use vox_core::{
    DashboardStats, Database, JobSummary, JobType, NewJob, NoteArtifact, RecordingOverview,
    TranscribeJobOptions, Transcript,
};
use vox_service::read_vault_note_content;

use crate::catalog::{list_available_models, list_available_profiles};
use crate::process::{IngestorSnapshot, StartIngestorRequest, WorkerSnapshot};
use crate::state::AppState;

const INDEX_HTML: &str = include_str!("../assets/index.html");

#[derive(Serialize)]
struct OverviewResponse {
    vault_path: String,
    audio_dir: String,
    default_model_path: String,
    profiles: Vec<String>,
    models: Vec<String>,
    ingestor: IngestorSnapshot,
    worker: WorkerSnapshot,
    stats: DashboardStats,
    recordings: Vec<RecordingOverview>,
    recent_jobs: Vec<JobSummary>,
    recent_transcripts: Vec<Transcript>,
    recent_notes: Vec<NoteArtifact>,
}

#[derive(Debug, Default, Deserialize)]
struct AudioQuery {
    download: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct RequestTranscribeBody {
    language: Option<String>,
    #[serde(default)]
    auto_note: bool,
    translate_to: Option<String>,
    profile: Option<String>,
    context: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct RequestSynthesizeBody {
    transcript_id: Option<i64>,
    profile: Option<String>,
    context: Option<String>,
    translate_to: Option<String>,
}

#[derive(Serialize)]
struct NoteDetailResponse {
    note: NoteArtifact,
    content: String,
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(serve_index))
        .route("/api/overview", get(get_overview))
        .route("/api/recordings/:id", get(get_recording))
        .route("/api/recordings/:id/audio", get(stream_recording_audio))
        .route("/api/recordings/:id/transcribe", post(request_transcription))
        .route("/api/recordings/:id/synthesize", post(request_recording_note))
        .route("/api/transcripts/:id", get(get_transcript))
        .route("/api/transcripts/:id/synthesize", post(request_transcript_note))
        .route("/api/notes/:id", get(get_note))
        .route("/api/ingestor/start", post(start_ingestor))
        .route("/api/ingestor/pause", post(pause_ingestor))
        .route("/api/ingestor/stop", post(stop_ingestor))
        .route("/api/worker/start", post(start_worker))
        .route("/api/worker/stop", post(stop_worker))
        .route("/api/worker/run-once", post(run_worker_once))
        .route("/api/jobs/:id/retry", post(retry_single_job))
        .route("/api/jobs/:id/cancel", post(cancel_pending_job))
        .route("/api/jobs/retry-failed", post(retry_failed_jobs))
        .with_state(state)
}

async fn serve_index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn get_overview(State(state): State<AppState>) -> Response {
    let db = match Database::open(&state.config.db_path) {
        Ok(db) => db,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };

    let stats = match db.get_dashboard_stats() {
        Ok(s) => s,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };
    let recordings = match db.list_recordings_overview(50) {
        Ok(r) => r,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };
    let recent_jobs = match db.list_recent_jobs(50) {
        Ok(j) => j,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };
    let recent_transcripts = match db.list_transcripts(40) {
        Ok(t) => t,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };
    let recent_notes = match db.list_notes(40) {
        Ok(n) => n,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };

    let ingestor = state.ingestor.lock().await.snapshot();
    let worker = state.worker.lock().await.snapshot();
    let profiles = list_available_profiles(&state.config.profiles_dir);
    let models = list_available_models(&state.config.models_dir);

    Json(OverviewResponse {
        vault_path: state.config.vault_path.display().to_string(),
        audio_dir: state.config.audio_dir.display().to_string(),
        default_model_path: state.config.default_model_path.display().to_string(),
        profiles,
        models,
        ingestor,
        worker,
        stats,
        recordings,
        recent_jobs,
        recent_transcripts,
        recent_notes,
    })
    .into_response()
}

async fn get_recording(State(state): State<AppState>, Path(id): Path<i64>) -> Response {
    let db = match Database::open(&state.config.db_path) {
        Ok(db) => db,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };

    match db.get_recording_overview(id) {
        Ok(Some(overview)) => Json(overview).into_response(),
        Ok(None) => api_error(StatusCode::NOT_FOUND, format!("No existe la grabación #{id}")),
        Err(err) => api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

async fn stream_recording_audio(
    State(state): State<AppState>,
    Path(id): Path<i64>,
    Query(query): Query<AudioQuery>,
    headers: HeaderMap,
) -> Response {
    let db = match Database::open(&state.config.db_path) {
        Ok(db) => db,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };

    let recording = match db.get_recording(id) {
        Ok(Some(r)) => r,
        Ok(None) => return api_error(StatusCode::NOT_FOUND, format!("No existe la grabación #{id}")),
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };

    let audio_path = StdPath::new(&recording.audio_path);
    if !audio_path.is_file() {
        return api_error(
            StatusCode::NOT_FOUND,
            format!(
                "El archivo de audio no se encuentra en disco: {}",
                recording.audio_path
            ),
        );
    }

    let mut file = match tokio::fs::File::open(audio_path).await {
        Ok(f) => f,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };
    let total_len = match file.metadata().await {
        Ok(m) => m.len(),
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };

    let filename = audio_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("grabacion.wav");
    let download = query
        .download
        .as_deref()
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    if let Some(range_header) = headers.get(header::RANGE).and_then(|v| v.to_str().ok()) {
        if let Some((start, end)) = parse_byte_range(range_header, total_len) {
            if file.seek(SeekFrom::Start(start)).await.is_err() {
                return api_error(StatusCode::RANGE_NOT_SATISFIABLE, "Rango inválido".to_string());
            }
            let chunk_len = end - start + 1;
            let mut buffer = vec![0_u8; chunk_len as usize];
            if let Err(err) = file.read_exact(&mut buffer).await {
                return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string());
            }

            let mut res = Response::builder()
                .status(StatusCode::PARTIAL_CONTENT)
                .header(header::CONTENT_TYPE, "audio/wav")
                .header(header::ACCEPT_RANGES, "bytes")
                .header(header::CONTENT_LENGTH, chunk_len.to_string())
                .header(
                    header::CONTENT_RANGE,
                    format!("bytes {start}-{end}/{total_len}"),
                );
            if download {
                res = res.header(
                    header::CONTENT_DISPOSITION,
                    format!("attachment; filename=\"{filename}\""),
                );
            }
            return res.body(Body::from(buffer)).unwrap_or_else(|_| {
                api_error(StatusCode::INTERNAL_SERVER_ERROR, "Error construyendo stream".to_string())
            });
        }
    }

    let bytes = match tokio::fs::read(audio_path).await {
        Ok(b) => b,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };

    let mut res = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "audio/wav")
        .header(header::ACCEPT_RANGES, "bytes")
        .header(header::CONTENT_LENGTH, bytes.len().to_string());
    if download {
        res = res.header(
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"{filename}\""),
        );
    }
    res.body(Body::from(bytes)).unwrap_or_else(|_| {
        api_error(StatusCode::INTERNAL_SERVER_ERROR, "Error sirviendo audio".to_string())
    })
}

fn parse_byte_range(header_val: &str, total_len: u64) -> Option<(u64, u64)> {
    if total_len == 0 {
        return None;
    }
    let spec = header_val.strip_prefix("bytes=")?;
    let (start_s, end_s) = spec.split_once('-')?;
    let start = if start_s.is_empty() {
        let suffix: u64 = end_s.parse().ok()?;
        return Some((total_len.saturating_sub(suffix), total_len - 1));
    } else {
        start_s.parse().ok()?
    };
    if start >= total_len {
        return None;
    }
    let end = if end_s.is_empty() {
        total_len - 1
    } else {
        end_s.parse::<u64>().ok()?.min(total_len - 1)
    };
    if end < start {
        return None;
    }
    Some((start, end))
}

async fn request_transcription(
    State(state): State<AppState>,
    Path(id): Path<i64>,
    body: Option<Json<RequestTranscribeBody>>,
) -> Response {
    let req = body.map(|b| b.0).unwrap_or_default();
    let db = match Database::open(&state.config.db_path) {
        Ok(db) => db,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };

    let recording = match db.get_recording(id) {
        Ok(Some(r)) => r,
        Ok(None) => return api_error(StatusCode::NOT_FOUND, format!("No existe la grabación #{id}")),
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };

    if !StdPath::new(&recording.audio_path).is_file() {
        return api_error(
            StatusCode::BAD_REQUEST,
            format!("El archivo de audio no existe: {}", recording.audio_path),
        );
    }

    match db.find_active_transcribe_job_for_recording(recording.id) {
        Ok(Some((existing_id, status))) => {
            return api_error(
                StatusCode::CONFLICT,
                format!(
                    "Ya existe una transcripción en curso o pendiente (job #{existing_id}, {status}) para esta grabación"
                ),
            );
        }
        Ok(None) => {}
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }

    let language = req
        .language
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "auto")
        .map(str::to_string);

    let opts = TranscribeJobOptions {
        language: language.clone(),
        auto_note: req.auto_note,
        translate_to: req
            .translate_to
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        profile: req
            .profile
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        context: req
            .context
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
    };

    let payload = match serde_json::to_string(&opts) {
        Ok(p) => p,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };

    match db.enqueue_job(&NewJob {
        recording_id: Some(recording.id),
        transcript_id: None,
        job_type: JobType::Transcribe,
        target_lang: language,
        input_text: payload,
    }) {
        Ok(job_id) => Json(json!({
            "ok": true,
            "job_id": job_id,
            "recording_id": recording.id,
            "auto_note": req.auto_note
        }))
        .into_response(),
        Err(err) => api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

async fn request_recording_note(
    State(state): State<AppState>,
    Path(id): Path<i64>,
    body: Option<Json<RequestSynthesizeBody>>,
) -> Response {
    let req = body.map(|b| b.0).unwrap_or_default();
    let db = match Database::open(&state.config.db_path) {
        Ok(db) => db,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };

    let transcript = if let Some(tid) = req.transcript_id {
        match db.get_transcript(tid) {
            Ok(Some(t)) => t,
            Ok(None) => {
                return api_error(
                    StatusCode::NOT_FOUND,
                    format!("No existe la transcripción #{tid}"),
                )
            }
            Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
        }
    } else {
        match db.list_transcripts_for_recording(id) {
            Ok(list) => match list.into_iter().next() {
                Some(t) => t,
                None => {
                    return api_error(
                        StatusCode::BAD_REQUEST,
                        "Esta grabación aún no tiene transcripción. Solicita primero una transcripción o usa 'Transcribir + Nota'.".to_string(),
                    )
                }
            },
            Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
        }
    };

    enqueue_synthesize_for_transcript(&db, Some(id), &transcript, &req)
}

async fn request_transcript_note(
    State(state): State<AppState>,
    Path(id): Path<i64>,
    body: Option<Json<RequestSynthesizeBody>>,
) -> Response {
    let req = body.map(|b| b.0).unwrap_or_default();
    let db = match Database::open(&state.config.db_path) {
        Ok(db) => db,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };

    let transcript = match db.get_transcript(id) {
        Ok(Some(t)) => t,
        Ok(None) => return api_error(StatusCode::NOT_FOUND, format!("No existe la transcripción #{id}")),
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };

    enqueue_synthesize_for_transcript(&db, transcript.recording_id, &transcript, &req)
}

fn enqueue_synthesize_for_transcript(
    db: &Database,
    recording_id: Option<i64>,
    transcript: &Transcript,
    req: &RequestSynthesizeBody,
) -> Response {
    match db.find_active_note_job(recording_id.or(transcript.recording_id), transcript.id) {
        Ok(Some((existing_id, status))) => {
            return api_error(
                StatusCode::CONFLICT,
                format!(
                    "Ya existe una generación de nota en curso o pendiente (job #{existing_id}, {status})"
                ),
            );
        }
        Ok(None) => {}
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
    let translate_to = req
        .translate_to
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let (job_type, target_lang) = if let Some(lang) = translate_to {
        (JobType::Translate, Some(lang.to_string()))
    } else {
        let profile = req
            .profile
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let context = req
            .context
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let meta = if profile.is_some() || context.is_some() {
            Some(
                json!({
                    "profile": profile,
                    "context": context,
                })
                .to_string(),
            )
        } else {
            None
        };
        (JobType::SynthesizeMd, meta)
    };

    match db.enqueue_job(&NewJob {
        recording_id,
        transcript_id: Some(transcript.id),
        job_type,
        target_lang,
        input_text: transcript.raw_text.clone(),
    }) {
        Ok(job_id) => Json(json!({
            "ok": true,
            "job_id": job_id,
            "transcript_id": transcript.id,
            "job_type": job_type.as_str()
        }))
        .into_response(),
        Err(err) => api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

async fn get_transcript(State(state): State<AppState>, Path(id): Path<i64>) -> Response {
    let db = match Database::open(&state.config.db_path) {
        Ok(db) => db,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };

    match db.get_transcript(id) {
        Ok(Some(transcript)) => Json(transcript).into_response(),
        Ok(None) => api_error(
            StatusCode::NOT_FOUND,
            format!("No existe la transcripción #{id}"),
        ),
        Err(err) => api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

async fn get_note(State(state): State<AppState>, Path(id): Path<i64>) -> Response {
    let db = match Database::open(&state.config.db_path) {
        Ok(db) => db,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };

    let note = match db.get_note(id) {
        Ok(Some(n)) => n,
        Ok(None) => return api_error(StatusCode::NOT_FOUND, format!("No existe la nota #{id}")),
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };

    let content = match read_vault_note_content(
        &state.config.vault_path,
        StdPath::new(&note.file_path),
    ) {
        Ok(c) => c,
        Err(err) => return api_error(StatusCode::BAD_REQUEST, err.to_string()),
    };

    Json(NoteDetailResponse { note, content }).into_response()
}

async fn start_ingestor(
    State(state): State<AppState>,
    Json(req): Json<StartIngestorRequest>,
) -> Response {
    let mut runner = state.ingestor.lock().await;
    match runner.start(&req) {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(err) => api_error(StatusCode::BAD_REQUEST, err.to_string()),
    }
}

async fn pause_ingestor(State(state): State<AppState>) -> Response {
    let mut runner = state.ingestor.lock().await;
    match runner.toggle_pause().await {
        Ok(phase) => Json(json!({ "ok": true, "phase": phase })).into_response(),
        Err(err) => api_error(StatusCode::BAD_REQUEST, err.to_string()),
    }
}

async fn stop_ingestor(State(state): State<AppState>) -> Response {
    let mut runner = state.ingestor.lock().await;
    match runner.stop().await {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(err) => api_error(StatusCode::BAD_REQUEST, err.to_string()),
    }
}

async fn start_worker(State(state): State<AppState>) -> Response {
    let mut runner = state.worker.lock().await;
    match runner.start(false) {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(err) => api_error(StatusCode::BAD_REQUEST, err.to_string()),
    }
}

async fn stop_worker(State(state): State<AppState>) -> Response {
    let mut runner = state.worker.lock().await;
    match runner.stop().await {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(err) => api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

async fn run_worker_once(State(state): State<AppState>) -> Response {
    let mut runner = state.worker.lock().await;
    match runner.start(true) {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(err) => api_error(StatusCode::BAD_REQUEST, err.to_string()),
    }
}

async fn retry_single_job(State(state): State<AppState>, Path(id): Path<i64>) -> Response {
    let db = match Database::open(&state.config.db_path) {
        Ok(db) => db,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };

    match db.retry_job(id) {
        Ok(true) => Json(json!({ "ok": true, "job_id": id })).into_response(),
        Ok(false) => api_error(
            StatusCode::BAD_REQUEST,
            format!("El job #{id} no existe o no está en estado FAILED"),
        ),
        Err(err) => api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

async fn cancel_pending_job(State(state): State<AppState>, Path(id): Path<i64>) -> Response {
    let db = match Database::open(&state.config.db_path) {
        Ok(db) => db,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };

    match db.cancel_pending_job(id) {
        Ok(true) => Json(json!({ "ok": true, "cancelled_job_id": id })).into_response(),
        Ok(false) => api_error(
            StatusCode::BAD_REQUEST,
            format!("El job #{id} no existe o ya no está en estado PENDING"),
        ),
        Err(err) => api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

async fn retry_failed_jobs(State(state): State<AppState>) -> Response {
    let db = match Database::open(&state.config.db_path) {
        Ok(db) => db,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };

    match db.retry_all_failed_jobs() {
        Ok(requeued) => Json(json!({ "ok": true, "requeued": requeued })).into_response(),
        Err(err) => api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

fn api_error(status: StatusCode, message: String) -> Response {
    (status, Json(json!({ "error": message }))).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};
    use tower::ServiceExt;
    use vox_core::{NewMetric, NewNoteArtifact, NewRecording, NewTranscript};

    use crate::state::UiConfig;

    fn test_state(tag: &str) -> (AppState, PathBuf) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("vox_ui_routes_{tag}_{nanos}"));
        std::fs::create_dir_all(root.join("vault")).unwrap();
        std::fs::create_dir_all(root.join("audio")).unwrap();
        let db_path = root.join("vox_test.db");

        let config = UiConfig {
            db_path,
            profiles_dir: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../profiles"),
            vault_path: root.join("vault"),
            audio_dir: root.join("audio"),
            models_dir: root.join("models"),
            default_model_path: root.join("models/ggml-tiny.bin"),
            ingestor_bin: PathBuf::from("vox-ingestor"),
            worker_bin: PathBuf::from("vox-worker"),
        };
        (AppState::new(config), root)
    }

    #[tokio::test]
    async fn serves_overview_three_artifacts_and_range_audio() {
        let (state, root) = test_state("artifacts");
        let audio_file = state.config.audio_dir.join("test.wav");
        std::fs::write(&audio_file, b"RIFF1234WAVEfmt data0123456789").unwrap();
        let note_file = state.config.vault_path.join("nota.md");
        std::fs::write(&note_file, "# Nota de prueba\nContenido").unwrap();

        let db = Database::open(&state.config.db_path).unwrap();
        let rid = db
            .insert_recording(&NewRecording {
                title: "Clase Audio".to_string(),
                context: Some("Rust".to_string()),
                source_app: "system".to_string(),
                profile: "clase".to_string(),
                audio_path: audio_file.display().to_string(),
                sample_rate: 48_000,
                channels: 2,
                bits_per_sample: 16,
                duration_s: 120,
                file_size_bytes: 30,
            })
            .unwrap();
        let tid = db
            .insert_transcript(&NewTranscript {
                recording_id: Some(rid),
                title: "Clase Audio".to_string(),
                context: Some("Rust".to_string()),
                source_app: "system".to_string(),
                profile: "clase".to_string(),
                detected_lang: "es".to_string(),
                raw_text: "[00:00:00] Probando 3 artefactos".to_string(),
                audio_duration_s: 120,
            })
            .unwrap();
        let nid = db
            .insert_note(&NewNoteArtifact {
                recording_id: Some(rid),
                transcript_id: Some(tid),
                title: "Nota de prueba".to_string(),
                file_path: note_file.display().to_string(),
                provider: "gemini:flash".to_string(),
                write_mode: "created".to_string(),
            })
            .unwrap();

        let app = build_router(state);

        let api_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/overview")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(api_res.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(api_res.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["stats"]["total_recordings"], 1);
        assert_eq!(json["stats"]["total_transcripts"], 1);
        assert_eq!(json["stats"]["total_notes"], 1);
        assert_eq!(json["recordings"].as_array().unwrap().len(), 1);

        let audio_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/recordings/{rid}/audio"))
                    .header(header::RANGE, "bytes=0-7")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(audio_res.status(), StatusCode::PARTIAL_CONTENT);
        let chunk = axum::body::to_bytes(audio_res.into_body(), 1024)
            .await
            .unwrap();
        assert_eq!(&chunk[..], b"RIFF1234");

        let note_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/notes/{nid}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(note_res.status(), StatusCode::OK);

        let tr_req = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/recordings/{rid}/transcribe"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"language":"es","auto_note":true}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(tr_req.status(), StatusCode::OK);

        // Segunda solicitud mientras la primera está PENDING debe rechazarse con 409 CONFLICT
        let tr_dup = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/recordings/{rid}/transcribe"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"language":"es"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(tr_dup.status(), StatusCode::CONFLICT);

        let syn_req = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/recordings/{rid}/synthesize"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"profile":"reunion"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(syn_req.status(), StatusCode::OK);

        // Segunda síntesis mientras hay una activa debe rechazarse con 409 CONFLICT
        let syn_dup = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/recordings/{rid}/synthesize"))
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"profile":"reunion"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(syn_dup.status(), StatusCode::CONFLICT);

        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn retries_failed_job_and_rejects_non_failed_job() {
        let (state, root) = test_state("retry");
        let db = Database::open(&state.config.db_path).unwrap();
        let tid = db
            .insert_transcript(&NewTranscript {
                recording_id: None,
                title: "Test".to_string(),
                context: None,
                source_app: "system".to_string(),
                profile: "reunion".to_string(),
                detected_lang: "es".to_string(),
                raw_text: "Texto".to_string(),
                audio_duration_s: 30,
            })
            .unwrap();
        let jid = db
            .enqueue_job(&NewJob {
                recording_id: None,
                transcript_id: Some(tid),
                job_type: JobType::SynthesizeMd,
                target_lang: None,
                input_text: "Texto".to_string(),
            })
            .unwrap();
        db.mark_job_failed(jid, "Error simulado").unwrap();
        db.insert_metric(&NewMetric {
            job_id: jid,
            provider: "gemini".to_string(),
            tokens_in: 10,
            tokens_out: 5,
            cost_usd: 0.0,
            output_path: None,
        })
        .unwrap();

        let app = build_router(state);

        let ok_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/jobs/{jid}/retry"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ok_res.status(), StatusCode::OK);

        let bad_res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/jobs/{jid}/retry"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_res.status(), StatusCode::BAD_REQUEST);

        std::fs::remove_dir_all(&root).unwrap();
    }
}
