use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Serialize;
use serde_json::json;
use vox_core::{DashboardStats, Database, JobSummary, Transcript};

use crate::catalog::{list_available_models, list_available_profiles};
use crate::process::{IngestorSnapshot, StartIngestorRequest, WorkerSnapshot};
use crate::state::AppState;

const INDEX_HTML: &str = include_str!("../assets/index.html");

#[derive(Serialize)]
struct OverviewResponse {
    vault_path: String,
    default_model_path: String,
    profiles: Vec<String>,
    models: Vec<String>,
    ingestor: IngestorSnapshot,
    worker: WorkerSnapshot,
    stats: DashboardStats,
    recent_jobs: Vec<JobSummary>,
    recent_transcripts: Vec<Transcript>,
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(serve_index))
        .route("/api/overview", get(get_overview))
        .route("/api/transcripts/:id", get(get_transcript))
        .route("/api/ingestor/start", post(start_ingestor))
        .route("/api/ingestor/pause", post(pause_ingestor))
        .route("/api/ingestor/stop", post(stop_ingestor))
        .route("/api/worker/start", post(start_worker))
        .route("/api/worker/stop", post(stop_worker))
        .route("/api/worker/run-once", post(run_worker_once))
        .route("/api/jobs/:id/retry", post(retry_single_job))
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
    let recent_jobs = match db.list_recent_jobs(25) {
        Ok(j) => j,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };
    let recent_transcripts = match db.list_transcripts(25) {
        Ok(t) => t,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };

    let ingestor = state.ingestor.lock().await.snapshot();
    let worker = state.worker.lock().await.snapshot();
    let profiles = list_available_profiles(&state.config.profiles_dir);
    let models = list_available_models(&state.config.models_dir);

    Json(OverviewResponse {
        vault_path: state.config.vault_path.display().to_string(),
        default_model_path: state.config.default_model_path.display().to_string(),
        profiles,
        models,
        ingestor,
        worker,
        stats,
        recent_jobs,
        recent_transcripts,
    })
    .into_response()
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
    use vox_core::{JobType, NewJob, NewMetric, NewTranscript};

    use crate::state::UiConfig;

    fn test_state(tag: &str) -> (AppState, PathBuf) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("vox_ui_routes_{tag}_{nanos}"));
        std::fs::create_dir_all(&root).unwrap();
        let db_path = root.join("vox_test.db");

        let config = UiConfig {
            db_path,
            profiles_dir: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../profiles"),
            vault_path: root.join("vault"),
            models_dir: root.join("models"),
            default_model_path: root.join("models/ggml-tiny.bin"),
            ingestor_bin: PathBuf::from("vox-ingestor"),
            worker_bin: PathBuf::from("vox-worker"),
        };
        (AppState::new(config), root)
    }

    #[tokio::test]
    async fn serves_html_index_and_overview_with_real_stats() {
        let (state, root) = test_state("overview");
        let db = Database::open(&state.config.db_path).unwrap();
        let tid = db
            .insert_transcript(&NewTranscript {
                title: "Clase UI".to_string(),
                context: Some("Rust".to_string()),
                source_app: "system".to_string(),
                profile: "clase".to_string(),
                detected_lang: "es".to_string(),
                raw_text: "[00:00:00] Probando panel".to_string(),
                audio_duration_s: 180,
            })
            .unwrap();
        let jid = db
            .enqueue_job(&NewJob {
                transcript_id: tid,
                job_type: JobType::SynthesizeMd,
                target_lang: None,
                input_text: "[00:00:00] Probando panel".to_string(),
            })
            .unwrap();
        db.mark_job_done(jid).unwrap();
        db.insert_metric(&NewMetric {
            job_id: jid,
            provider: "gemini:gemini-3.8-flash".to_string(),
            tokens_in: 300,
            tokens_out: 150,
            cost_usd: 0.0,
            output_path: Some("/vault/Clases/Rust/ui.md".to_string()),
        })
        .unwrap();

        let app = build_router(state);

        let html_res = app
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(html_res.status(), StatusCode::OK);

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
        assert_eq!(json["stats"]["total_transcripts"], 1);
        assert_eq!(json["stats"]["jobs_done"], 1);
        assert_eq!(json["stats"]["total_tokens_in"], 300);

        let t_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/transcripts/{tid}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(t_res.status(), StatusCode::OK);

        let missing_res = app
            .oneshot(
                Request::builder()
                    .uri("/api/transcripts/9999")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(missing_res.status(), StatusCode::NOT_FOUND);

        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn retries_failed_job_and_rejects_non_failed_job() {
        let (state, root) = test_state("retry");
        let db = Database::open(&state.config.db_path).unwrap();
        let tid = db
            .insert_transcript(&NewTranscript {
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
                transcript_id: tid,
                job_type: JobType::SynthesizeMd,
                target_lang: None,
                input_text: "Texto".to_string(),
            })
            .unwrap();
        db.mark_job_failed(jid, "Error simulado").unwrap();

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
