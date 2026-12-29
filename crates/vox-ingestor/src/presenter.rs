use std::path::Path;
use vox_core::domain::{Transcript, TranscriptionResult};
use vox_core::JobType;

use crate::recorder::RecordingStats;

pub struct CompletionSummaryInput<'a> {
    pub transcript_id: i64,
    pub job_id: i64,
    pub job_type: JobType,
    pub title: &'a str,
    pub context: Option<&'a str>,
    pub profile_name: &'a str,
    pub source_app: &'a str,
    pub stats: RecordingStats,
    pub transcription: &'a TranscriptionResult,
    pub kept_audio_path: Option<&'a Path>,
}

pub fn format_duration_hms(total_seconds: i64) -> String {
    let clamped = total_seconds.max(0);
    let hours = clamped / 3_600;
    let minutes = (clamped % 3_600) / 60;
    let seconds = clamped % 60;
    format!("{hours:02}:{minutes:02}:{seconds:02}")
}

pub fn derive_title(
    explicit_title: Option<&str>,
    profile_name: &str,
    source_app: &str,
    raw_text: &str,
) -> String {
    if let Some(custom) = explicit_title.map(str::trim).filter(|t| !t.is_empty()) {
        return custom.to_string();
    }

    let first_line = raw_text
        .lines()
        .map(strip_leading_timestamp)
        .map(str::trim)
        .find(|line| !line.is_empty());

    if let Some(line) = first_line {
        let words: Vec<&str> = line.split_whitespace().take(8).collect();
        if !words.is_empty() {
            let candidate = words.join(" ");
            let truncated = if line.split_whitespace().count() > 8 {
                format!("{candidate}...")
            } else {
                candidate
            };
            return truncated;
        }
    }

    format!("{profile_name} ({source_app})")
}

pub fn format_completion_summary(input: &CompletionSummaryInput<'_>) -> String {
    let word_count = count_spoken_words(&input.transcription.text);
    let char_count = input.transcription.text.chars().count();
    let duration_hms = format_duration_hms(input.transcription.audio_duration_s);

    let mut lines = vec![
        "==================================================".to_string(),
        "           TRANSCRIPCIÓN FINALIZADA".to_string(),
        "==================================================".to_string(),
        format!("ID (DB)          : {}", input.transcript_id),
        format!("Título           : {}", input.title),
        format!("Perfil           : {}", input.profile_name),
        format!("Fuente           : {}", input.source_app),
    ];

    if let Some(ctx) = input.context {
        lines.push(format!("Contexto         : {ctx}"));
    }

    lines.push(format!(
        "Idioma detectado : {}",
        input.transcription.detected_lang
    ));
    lines.push(format!(
        "Duración         : {} ({} s)",
        duration_hms, input.transcription.audio_duration_s
    ));

    if input.stats.trimmed_silence_samples > 0 {
        lines.push(format!(
            "Silencio recort. : {}",
            format_duration_hms(input.stats.trimmed_silence_duration_s().round() as i64)
        ));
    }

    if input.stats.paused_discarded_samples > 0 {
        let paused_s =
            (input.stats.paused_discarded_samples as f64 / vox_core::dsp::TARGET_SAMPLE_RATE as f64)
                .round() as i64;
        lines.push(format!("Tiempo en pausa  : {}", format_duration_hms(paused_s)));
    }

    lines.push(format!(
        "Extensión        : {} palabras / {} caracteres",
        word_count, char_count
    ));
    lines.push(format!(
        "Job encolado     : #{} ({})",
        input.job_id, input.job_type
    ));

    if let Some(path) = input.kept_audio_path {
        lines.push(format!("Audio guardado   : {}", path.display()));
    }

    lines.push("--------------------------------------------------".to_string());
    lines.push(format!(
        "Ver texto completo: vox-ingestor --show-transcript {}",
        input.transcript_id
    ));
    lines.push("==================================================".to_string());

    lines.join("\n")
}

pub fn format_transcript_view(transcript: &Transcript) -> String {
    let display_title = if transcript.title.trim().is_empty() {
        format!("{} ({})", transcript.profile, transcript.source_app)
    } else {
        transcript.title.clone()
    };

    let duration_hms = format_duration_hms(transcript.audio_duration_s);
    let words = count_spoken_words(&transcript.raw_text);

    let mut lines = vec![
        "==================================================".to_string(),
        format!("ID (DB)   : {}", transcript.id),
        format!("Título    : {}", display_title),
        format!("Perfil    : {}", transcript.profile),
        format!("Fuente    : {}", transcript.source_app),
    ];
    if let Some(ctx) = transcript.context.as_deref() {
        lines.push(format!("Contexto  : {ctx}"));
    }
    lines.extend([
        format!("Idioma    : {}", transcript.detected_lang),
        format!(
            "Duración  : {} ({} s)",
            duration_hms, transcript.audio_duration_s
        ),
        format!("Palabras  : {}", words),
        format!("Creado    : {}", transcript.created_at),
        "--------------------------------------------------".to_string(),
        transcript.raw_text.clone(),
        "==================================================".to_string(),
    ]);
    lines.join("\n")
}

pub fn format_transcript_list(items: &[Transcript]) -> String {
    if items.is_empty() {
        return "No hay transcripciones guardadas en la base de datos.".to_string();
    }

    let mut lines = vec![format!(
        "{:<5} | {:<19} | {:<8} | {:<10} | {:<4} | {:<8} | {}",
        "ID", "FECHA", "PERFIL", "FUENTE", "LANG", "DURACIÓN", "TÍTULO"
    )];
    lines.push("-".repeat(92));

    for item in items {
        let title = if item.title.trim().is_empty() {
            derive_title(None, &item.profile, &item.source_app, &item.raw_text)
        } else {
            item.title.clone()
        };
        lines.push(format!(
            "{:<5} | {:<19} | {:<8} | {:<10} | {:<4} | {:<8} | {}",
            item.id,
            item.created_at,
            item.profile,
            item.source_app,
            item.detected_lang,
            format_duration_hms(item.audio_duration_s),
            title
        ));
    }

    lines.join("\n")
}

fn strip_leading_timestamp(line: &str) -> &str {
    let trimmed = line.trim();
    if trimmed.starts_with('[') {
        if let Some(close_idx) = trimmed.find(']') {
            return &trimmed[close_idx + 1..];
        }
    }
    trimmed
}

fn count_spoken_words(raw_text: &str) -> usize {
    raw_text
        .lines()
        .map(strip_leading_timestamp)
        .flat_map(str::split_whitespace)
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_seconds_into_hms() {
        assert_eq!(format_duration_hms(-5), "00:00:00");
        assert_eq!(format_duration_hms(11), "00:00:11");
        assert_eq!(format_duration_hms(724), "00:12:04");
        assert_eq!(format_duration_hms(3_661), "01:01:01");
    }

    #[test]
    fn derives_title_from_explicit_text_or_fallback() {
        assert_eq!(
            derive_title(Some("  Daily Backend  "), "reunion", "zoom", "[00:00:00] Hola"),
            "Daily Backend"
        );
        assert_eq!(
            derive_title(
                None,
                "clase",
                "chrome",
                "[00:00:00] Hoy revisamos consenso distribuido con Raft y replicacion de logs"
            ),
            "Hoy revisamos consenso distribuido con Raft y replicacion..."
        );
        assert_eq!(
            derive_title(None, "charla", "system", ""),
            "charla (system)"
        );
    }

    #[test]
    fn formats_completion_summary_with_db_id_title_duration_and_hint() {
        let transcription = TranscriptionResult {
            detected_lang: "es".to_string(),
            text: "[00:00:00] Hola equipo vamos a empezar".to_string(),
            audio_duration_s: 125,
        };
        let stats = RecordingStats {
            total_captured_samples: 150 * 16_000,
            kept_samples: 125 * 16_000,
            trimmed_silence_samples: 25 * 16_000,
            paused_discarded_samples: 0,
        };

        let output = format_completion_summary(&CompletionSummaryInput {
            transcript_id: 42,
            job_id: 99,
            job_type: JobType::SynthesizeMd,
            title: "Daily Sprint 12",
            context: Some("Cliente Acme"),
            profile_name: "reunion",
            source_app: "system",
            stats,
            transcription: &transcription,
            kept_audio_path: None,
        });

        assert!(output.contains("ID (DB)          : 42"));
        assert!(output.contains("Título           : Daily Sprint 12"));
        assert!(output.contains("Contexto         : Cliente Acme"));
        assert!(output.contains("Duración         : 00:02:05 (125 s)"));
        assert!(output.contains("Silencio recort. : 00:00:25"));
        assert!(output.contains("5 palabras"));
        assert!(output.contains("--show-transcript 42"));
    }

    #[test]
    fn formats_transcript_view_and_empty_list() {
        let transcript = Transcript {
            id: 7,
            recording_id: None,
            title: "Clase SQLite WAL".to_string(),
            context: Some("Bases de Datos".to_string()),
            source_app: "chrome".to_string(),
            profile: "clase".to_string(),
            detected_lang: "es".to_string(),
            raw_text: "[00:00:00] Contenido completo".to_string(),
            audio_duration_s: 60,
            created_at: "2026-11-18 17:30:00".to_string(),
        };

        let view = format_transcript_view(&transcript);
        assert!(view.contains("ID (DB)   : 7"));
        assert!(view.contains("Título    : Clase SQLite WAL"));
        assert!(view.contains("Contexto  : Bases de Datos"));
        assert!(view.contains("[00:00:00] Contenido completo"));

        let list = format_transcript_list(&[transcript]);
        assert!(list.contains("Clase SQLite WAL"));
        assert!(format_transcript_list(&[]).contains("No hay transcripciones"));
    }
}
