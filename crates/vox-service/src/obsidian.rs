use anyhow::{Context, Result};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use vox_core::{Profile, Transcript};

use crate::parser::ParsedNote;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WriteMode {
    Created,
    Appended,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrittenNote {
    pub title: String,
    pub path: PathBuf,
    pub mode: WriteMode,
}

pub struct WriteNoteContext<'a> {
    pub profile: &'a Profile,
    pub transcript: &'a Transcript,
    pub provider: &'a str,
}

pub trait NoteWriter: Send + Sync {
    fn write_notes(
        &self,
        notes: &[ParsedNote],
        ctx: &WriteNoteContext<'_>,
    ) -> Result<Vec<WrittenNote>>;
}

pub struct ObsidianNoteWriter {
    vault_root: PathBuf,
}

impl ObsidianNoteWriter {
    pub fn new(vault_root: impl Into<PathBuf>) -> Self {
        Self {
            vault_root: vault_root.into(),
        }
    }

    fn write_single_note(
        &self,
        note: &ParsedNote,
        index: usize,
        total: usize,
        ctx: &WriteNoteContext<'_>,
    ) -> Result<WrittenNote> {
        let target_dir = self.resolve_target_dir(note, ctx);
        fs::create_dir_all(&target_dir).with_context(|| {
            format!(
                "No se pudo crear el directorio en el Vault: {}",
                target_dir.display()
            )
        })?;

        let stem = resolve_filename_stem(note, index, total, ctx);
        let full_path = target_dir.join(format!("{stem}.md"));

        let merged_tags = merge_tags(&ctx.profile.tags, &note.tags);
        let title = note
            .title
            .as_deref()
            .filter(|t| !t.trim().is_empty())
            .or_else(|| {
                let t = ctx.transcript.title.trim();
                if t.is_empty() { None } else { Some(t) }
            })
            .unwrap_or(&stem);
        let date_label = extract_date_label(&ctx.transcript.created_at);

        if full_path.exists() {
            let existing = fs::read_to_string(&full_path).with_context(|| {
                format!("No se pudo leer la nota existente {}", full_path.display())
            })?;
            let updated = append_to_existing_note(
                &existing,
                &note.body,
                &merged_tags,
                ctx.transcript.id,
                &ctx.profile.name,
                date_label,
            );
            fs::write(&full_path, updated).with_context(|| {
                format!("Error actualizando nota en {}", full_path.display())
            })?;
            Ok(WrittenNote {
                title: title.to_string(),
                path: full_path,
                mode: WriteMode::Appended,
            })
        } else {
            let content = render_new_note(
                title,
                &note.body,
                &merged_tags,
                ctx,
                date_label,
                note.folder.as_deref(),
            );
            fs::write(&full_path, content).with_context(|| {
                format!("Error escribiendo nota nueva en {}", full_path.display())
            })?;
            Ok(WrittenNote {
                title: title.to_string(),
                path: full_path,
                mode: WriteMode::Created,
            })
        }
    }

    fn resolve_target_dir(&self, note: &ParsedNote, ctx: &WriteNoteContext<'_>) -> PathBuf {
        let base_subdir = sanitize_path_segment(&ctx.profile.output_subdir)
            .unwrap_or_else(|| "General".to_string());
        let mut dir = self.vault_root.join(base_subdir);

        let chosen_folder = ctx
            .transcript
            .context
            .as_deref()
            .and_then(sanitize_path_segment)
            .or_else(|| note.folder.as_deref().and_then(sanitize_path_segment));

        if let Some(folder) = chosen_folder {
            if !folder.eq_ignore_ascii_case(&ctx.profile.output_subdir) {
                dir = dir.join(folder);
            }
        }

        dir
    }
}

impl NoteWriter for ObsidianNoteWriter {
    fn write_notes(
        &self,
        notes: &[ParsedNote],
        ctx: &WriteNoteContext<'_>,
    ) -> Result<Vec<WrittenNote>> {
        let mut written = Vec::with_capacity(notes.len());
        for (idx, note) in notes.iter().enumerate() {
            written.push(self.write_single_note(note, idx, notes.len(), ctx)?);
        }
        Ok(written)
    }
}

fn resolve_filename_stem(
    note: &ParsedNote,
    index: usize,
    total: usize,
    ctx: &WriteNoteContext<'_>,
) -> String {
    if let Some(candidate) = note.filename.as_deref().and_then(sanitize_filename_stem) {
        return candidate;
    }

    if let Some(title) = note.title.as_deref().and_then(sanitize_filename_stem) {
        return title;
    }

    let base = sanitize_filename_stem(&ctx.transcript.title)
        .unwrap_or_else(|| format!("{}_t{}", ctx.profile.name, ctx.transcript.id));

    if total > 1 {
        format!("{base}-{}", index + 1)
    } else {
        base
    }
}

pub fn sanitize_path_segment(raw: &str) -> Option<String> {
    let cleaned: String = raw
        .trim()
        .replace(['/', '\\'], "-")
        .chars()
        .filter(|c| !matches!(c, ':' | '*' | '?' | '"' | '<' | '>' | '|'))
        .collect();

    let collapsed = cleaned
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_matches('.')
        .trim()
        .to_string();

    if collapsed.is_empty() || collapsed == "." || collapsed == ".." {
        None
    } else {
        Some(collapsed)
    }
}

pub fn sanitize_filename_stem(raw: &str) -> Option<String> {
    let stripped = raw
        .trim()
        .trim_end_matches(".md")
        .trim_end_matches(".MD");

    let mut slug = String::new();
    let mut prev_dash = false;

    for ch in stripped.chars() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                slug.push(lower);
            }
            prev_dash = false;
        } else if matches!(ch, ' ' | '-' | '_' | '/') && !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
    }

    let final_slug = slug.trim_matches('-').to_string();
    if final_slug.is_empty() {
        None
    } else {
        Some(final_slug)
    }
}

fn merge_tags(profile_tags: &[String], note_tags: &[String]) -> Vec<String> {
    let mut unique = BTreeSet::new();
    for tag in profile_tags.iter().chain(note_tags.iter()) {
        let cleaned = tag.trim().trim_start_matches('#').to_lowercase();
        if !cleaned.is_empty() {
            unique.insert(cleaned);
        }
    }
    unique.into_iter().collect()
}

fn extract_date_label(created_at: &str) -> &str {
    created_at
        .split_whitespace()
        .next()
        .filter(|d| !d.is_empty())
        .unwrap_or("hoy")
}

fn render_new_note(
    title: &str,
    body: &str,
    tags: &[String],
    ctx: &WriteNoteContext<'_>,
    date_label: &str,
    inferred_folder: Option<&str>,
) -> String {
    let escaped_title = title.replace('"', "\\\"");
    let context_value = ctx
        .transcript
        .context
        .as_deref()
        .or(inferred_folder)
        .unwrap_or("");

    let mut fm = vec![
        "---".to_string(),
        format!("title: \"{escaped_title}\""),
        format!("profile: {}", ctx.profile.name),
        format!("source_app: {}", ctx.transcript.source_app),
    ];

    if !context_value.trim().is_empty() {
        fm.push(format!("context: \"{}\"", context_value.replace('"', "\\\"")));
    }

    fm.push(format!("provider: {}", ctx.provider));
    fm.push(format!("created_at: {date_label}"));
    fm.push(format!("updated_at: {date_label}"));
    fm.push(format!("transcript_ids: [{}]", ctx.transcript.id));

    if !tags.is_empty() {
        fm.push("tags:".to_string());
        for tag in tags {
            fm.push(format!("  - {tag}"));
        }
    }

    fm.push("---".to_string());

    format!("{}\n\n{}\n", fm.join("\n"), body.trim())
}

fn append_to_existing_note(
    existing_content: &str,
    new_body: &str,
    new_tags: &[String],
    transcript_id: i64,
    profile_name: &str,
    date_label: &str,
) -> String {
    let (frontmatter_opt, existing_body) = split_existing_frontmatter(existing_content);
    let updated_frontmatter = frontmatter_opt.map(|fm| {
        merge_existing_frontmatter(fm, new_tags, transcript_id, date_label)
    });

    let section = format!(
        "\n\n---\n\n## Actualización — {date_label} ({profile_name} · transcript #{transcript_id})\n\n{}\n",
        new_body.trim()
    );

    match updated_frontmatter {
        Some(fm) => format!("---\n{fm}\n---\n\n{}{section}", existing_body.trim()),
        None => format!("{}{section}", existing_content.trim_end()),
    }
}

fn split_existing_frontmatter(content: &str) -> (Option<&str>, &str) {
    let trimmed = content.trim_start();
    if !trimmed.starts_with("---\n") && !trimmed.starts_with("---\r\n") {
        return (None, content);
    }

    let first_nl = trimmed.find('\n').unwrap_or(0);
    let after_open = &trimmed[first_nl + 1..];
    let mut offset = 0;

    for line in after_open.split_inclusive('\n') {
        if line.trim() == "---" {
            let fm = &after_open[..offset];
            let body = &after_open[offset + line.len()..];
            return (Some(fm), body);
        }
        offset += line.len();
    }

    (None, content)
}

fn merge_existing_frontmatter(
    frontmatter: &str,
    new_tags: &[String],
    transcript_id: i64,
    date_label: &str,
) -> String {
    let mut kept_lines = Vec::new();
    let mut existing_tags = BTreeSet::new();
    let mut transcript_ids = BTreeSet::new();
    let mut in_tags = false;
    let mut has_updated_at = false;

    for raw_line in frontmatter.lines() {
        let trimmed = raw_line.trim();
        if in_tags {
            if let Some(item) = trimmed.strip_prefix('-') {
                let tag = item.trim().trim_matches('"').trim_matches('\'').to_lowercase();
                if !tag.is_empty() {
                    existing_tags.insert(tag);
                }
                continue;
            }
            in_tags = false;
        }

        if let Some((key, val)) = trimmed.split_once(':') {
            match key.trim() {
                "tags" => {
                    if val.trim().is_empty() {
                        in_tags = true;
                    } else {
                        for t in val
                            .trim()
                            .trim_start_matches('[')
                            .trim_end_matches(']')
                            .split(',')
                        {
                            let cleaned = t.trim().trim_matches('"').trim_matches('\'').to_lowercase();
                            if !cleaned.is_empty() {
                                existing_tags.insert(cleaned);
                            }
                        }
                    }
                    continue;
                }
                "transcript_ids" | "transcript_id" => {
                    for id_str in val
                        .trim()
                        .trim_start_matches('[')
                        .trim_end_matches(']')
                        .split(',')
                    {
                        if let Ok(parsed) = id_str.trim().parse::<i64>() {
                            transcript_ids.insert(parsed);
                        }
                    }
                    continue;
                }
                "updated_at" => {
                    has_updated_at = true;
                    kept_lines.push(format!("updated_at: {date_label}"));
                    continue;
                }
                _ => {}
            }
        }

        kept_lines.push(raw_line.to_string());
    }

    if !has_updated_at {
        kept_lines.push(format!("updated_at: {date_label}"));
    }

    transcript_ids.insert(transcript_id);
    let ids_csv = transcript_ids
        .into_iter()
        .map(|id| id.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    kept_lines.push(format!("transcript_ids: [{ids_csv}]"));

    for tag in new_tags {
        let cleaned = tag.trim().to_lowercase();
        if !cleaned.is_empty() {
            existing_tags.insert(cleaned);
        }
    }

    if !existing_tags.is_empty() {
        kept_lines.push("tags:".to_string());
        for tag in existing_tags {
            kept_lines.push(format!("  - {tag}"));
        }
    }

    kept_lines.join("\n")
}

/// Lee de forma segura el contenido de una nota Markdown dentro del Vault (bloquea path traversal).
pub fn read_vault_note_content(vault_root: &Path, note_path: &Path) -> Result<String> {
    let canonical_root = fs::canonicalize(vault_root)
        .with_context(|| format!("No se pudo acceder al Vault: {}", vault_root.display()))?;
    let canonical_note = fs::canonicalize(note_path)
        .with_context(|| format!("No se encontró la nota en disco: {}", note_path.display()))?;

    if !canonical_note.starts_with(&canonical_root) {
        return Err(anyhow::anyhow!(
            "Acceso denegado: la nota está fuera del Vault configurado"
        ));
    }

    fs::read_to_string(&canonical_note)
        .with_context(|| format!("No se pudo leer la nota: {}", canonical_note.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};
    use vox_core::profile::{AudioConfig, NotesConfig, PromptConfig};

    fn create_temp_vault(tag: &str) -> Result<PathBuf> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir = std::env::temp_dir().join(format!("vox_obsidian_{tag}_{nanos}"));
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    fn sample_profile() -> Profile {
        Profile {
            name: "clase".to_string(),
            description: "Apuntes".to_string(),
            output_subdir: "Clases".to_string(),
            default_language: "es".to_string(),
            tags: vec!["clase".to_string()],
            audio: AudioConfig::default(),
            notes: NotesConfig::default(),
            prompt: PromptConfig {
                system: "Prompt".to_string(),
                sections: vec![],
            },
        }
    }

    fn sample_transcript(id: i64, context: Option<&str>) -> Transcript {
        Transcript {
            id,
            recording_id: None,
            title: "Raft Parte 1".to_string(),
            context: context.map(str::to_string),
            source_app: "chrome".to_string(),
            profile: "clase".to_string(),
            detected_lang: "es".to_string(),
            raw_text: "[00:00:00] Raft".to_string(),
            audio_duration_s: 60,
            created_at: "2026-11-18 18:10:00".to_string(),
        }
    }

    #[test]
    fn creates_note_and_appends_safely_when_filename_already_exists() -> Result<()> {
        let vault = create_temp_vault("append")?;
        let writer = ObsidianNoteWriter::new(&vault);
        let profile = sample_profile();

        let note_part_1 = ParsedNote {
            title: Some("Consenso Raft".to_string()),
            filename: Some("consenso-raft".to_string()),
            folder: Some("Sistemas Distribuidos".to_string()),
            tags: vec!["raft".to_string()],
            body: "# Consenso Raft\nContenido de la primera clase.".to_string(),
        };

        let t1 = sample_transcript(10, Some("Sistemas Distribuidos"));
        let res1 = writer.write_notes(
            &[note_part_1],
            &WriteNoteContext {
                profile: &profile,
                transcript: &t1,
                provider: "gemini",
            },
        )?;
        assert_eq!(res1.len(), 1);
        assert_eq!(res1[0].mode, WriteMode::Created);

        let note_part_2 = ParsedNote {
            title: Some("Consenso Raft".to_string()),
            filename: Some("consenso-raft".to_string()),
            folder: Some("Sistemas Distribuidos".to_string()),
            tags: vec!["replicacion".to_string(), "raft".to_string()],
            body: "### Continuación\nDetalles de elección de líder y [[sqlite-wal]].".to_string(),
        };

        let t2 = sample_transcript(11, Some("Sistemas Distribuidos"));
        let res2 = writer.write_notes(
            &[note_part_2],
            &WriteNoteContext {
                profile: &profile,
                transcript: &t2,
                provider: "openrouter",
            },
        )?;
        assert_eq!(res2[0].mode, WriteMode::Appended);
        assert_eq!(res1[0].path, res2[0].path);

        let final_content = fs::read_to_string(&res2[0].path)?;
        fs::remove_dir_all(&vault)?;

        assert!(final_content.contains("Contenido de la primera clase."));
        assert!(final_content.contains("## Actualización — 2026-11-18 (clase · transcript #11)"));
        assert!(final_content.contains("Detalles de elección de líder"));
        assert!(final_content.contains("transcript_ids: [10, 11]"));
        assert!(final_content.contains("  - clase"));
        assert!(final_content.contains("  - raft"));
        assert!(final_content.contains("  - replicacion"));
        Ok(())
    }

    #[test]
    fn sanitizes_path_traversal_and_prioritizes_user_context_over_ai_folder() -> Result<()> {
        let vault = create_temp_vault("security")?;
        let writer = ObsidianNoteWriter::new(&vault);
        let profile = sample_profile();
        let transcript = sample_transcript(5, Some("Bases de Datos"));

        let malicious = ParsedNote {
            title: Some("SQLite".to_string()),
            filename: Some("../../etc/passwd".to_string()),
            folder: Some("../../fuera".to_string()),
            tags: vec![],
            body: "Contenido seguro".to_string(),
        };

        let written = writer.write_notes(
            &[malicious],
            &WriteNoteContext {
                profile: &profile,
                transcript: &transcript,
                provider: "gemini",
            },
        )?;

        let path = &written[0].path;
        assert!(path.starts_with(vault.join("Clases/Bases de Datos")));
        assert_eq!(path.file_name().unwrap(), "etc-passwd.md");

        fs::remove_dir_all(&vault)?;
        Ok(())
    }
}
