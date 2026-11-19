use anyhow::{anyhow, Result};

use crate::prompt::{NOTE_END_DELIMITER, NOTE_START_DELIMITER};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedNote {
    pub title: Option<String>,
    pub filename: Option<String>,
    pub folder: Option<String>,
    pub tags: Vec<String>,
    pub body: String,
}

pub fn parse_llm_notes(raw_output: &str) -> Result<Vec<ParsedNote>> {
    let cleaned = strip_outer_code_fence(raw_output.trim());
    if cleaned.is_empty() {
        return Err(anyhow!("El LLM devolvió una respuesta vacía"));
    }

    let blocks = extract_delimited_blocks(cleaned);
    let notes: Vec<ParsedNote> = if blocks.is_empty() {
        let fallback = parse_single_block(cleaned);
        if fallback.body.trim().is_empty() {
            Vec::new()
        } else {
            vec![fallback]
        }
    } else {
        blocks
            .into_iter()
            .map(parse_single_block)
            .filter(|note| !note.body.trim().is_empty())
            .collect()
    };

    if notes.is_empty() {
        return Err(anyhow!(
            "No se pudo extraer ninguna nota con contenido de la respuesta del LLM"
        ));
    }

    Ok(notes)
}

fn strip_outer_code_fence(text: &str) -> &str {
    if !text.starts_with("```") {
        return text;
    }
    let Some(first_newline) = text.find('\n') else {
        return text;
    };
    let inner = &text[first_newline + 1..];
    inner
        .trim_end()
        .strip_suffix("```")
        .map(str::trim)
        .unwrap_or(text)
}

fn extract_delimited_blocks(text: &str) -> Vec<&str> {
    let mut blocks = Vec::new();
    let mut cursor = text;

    while let Some(start_idx) = cursor.find(NOTE_START_DELIMITER) {
        let after_start = &cursor[start_idx + NOTE_START_DELIMITER.len()..];
        let end_pos = after_start
            .find(NOTE_END_DELIMITER)
            .or_else(|| after_start.find(NOTE_START_DELIMITER));

        match end_pos {
            Some(end_idx) => {
                let candidate = after_start[..end_idx].trim();
                if !candidate.is_empty() {
                    blocks.push(candidate);
                }
                if after_start[end_idx..].starts_with(NOTE_END_DELIMITER) {
                    cursor = &after_start[end_idx + NOTE_END_DELIMITER.len()..];
                } else {
                    cursor = &after_start[end_idx..];
                }
            }
            None => {
                let candidate = after_start.trim();
                if !candidate.is_empty() {
                    blocks.push(candidate);
                }
                break;
            }
        }
    }

    blocks
}

fn parse_single_block(block: &str) -> ParsedNote {
    let trimmed = block.trim();
    let (frontmatter_opt, body) = split_frontmatter(trimmed);

    let mut note = ParsedNote {
        title: None,
        filename: None,
        folder: None,
        tags: Vec::new(),
        body: body.trim().to_string(),
    };

    if let Some(frontmatter) = frontmatter_opt {
        parse_frontmatter_fields(frontmatter, &mut note);
    }

    note
}

fn split_frontmatter(text: &str) -> (Option<&str>, &str) {
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some("---") {
        return (None, text);
    }

    let after_first = &text[text.find('\n').map(|i| i + 1).unwrap_or(text.len())..];
    let mut offset = 0;

    for line in after_first.split_inclusive('\n') {
        if line.trim() == "---" {
            let frontmatter = &after_first[..offset];
            let body = &after_first[offset + line.len()..];
            return (Some(frontmatter), body);
        }
        offset += line.len();
    }

    (None, text)
}

fn parse_frontmatter_fields(frontmatter: &str, note: &mut ParsedNote) {
    let mut in_tags_list = false;

    for raw_line in frontmatter.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        if in_tags_list {
            if let Some(item) = trimmed.strip_prefix('-') {
                let cleaned = unquote(item.trim());
                if !cleaned.is_empty() {
                    note.tags.push(cleaned.to_string());
                }
                continue;
            }
            in_tags_list = false;
        }

        let Some((key, value)) = trimmed.split_once(':') else {
            continue;
        };

        let key = key.trim().to_ascii_lowercase();
        let value = value.trim();

        match key.as_str() {
            "title" => note.title = non_empty_unquoted(value),
            "filename" => note.filename = non_empty_unquoted(value),
            "folder" => note.folder = non_empty_unquoted(value),
            "tags" => {
                if value.is_empty() {
                    in_tags_list = true;
                } else {
                    note.tags.extend(parse_inline_list(value));
                }
            }
            _ => {}
        }
    }
}

fn non_empty_unquoted(raw: &str) -> Option<String> {
    let cleaned = unquote(raw);
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned.to_string())
    }
}

fn unquote(raw: &str) -> &str {
    raw.trim()
        .trim_matches('"')
        .trim_matches('\'')
        .trim()
}

fn parse_inline_list(raw: &str) -> Vec<String> {
    raw.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(unquote)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_multiple_delimited_notes_with_yaml_frontmatter() -> Result<()> {
        let raw = r#"
<<<VOX_NOTE_START>>>
---
title: "Consenso Raft"
filename: "consenso-raft"
folder: "Sistemas Distribuidos"
tags:
  - clase
  - raft
---
# Consenso Raft

Ver también [[replicacion-wal]].
<<<VOX_NOTE_END>>>

<<<VOX_NOTE_START>>>
---
title: "Replicación WAL"
filename: "replicacion-wal"
folder: "Sistemas Distribuidos"
tags: [clase, sqlite]
---
# Replicación WAL

Relacionado con [[consenso-raft]].
<<<VOX_NOTE_END>>>
"#;

        let notes = parse_llm_notes(raw)?;
        assert_eq!(notes.len(), 2);
        assert_eq!(notes[0].filename.as_deref(), Some("consenso-raft"));
        assert_eq!(notes[0].folder.as_deref(), Some("Sistemas Distribuidos"));
        assert_eq!(notes[0].tags, vec!["clase", "raft"]);
        assert!(notes[0].body.contains("[[replicacion-wal]]"));

        assert_eq!(notes[1].filename.as_deref(), Some("replicacion-wal"));
        assert_eq!(notes[1].tags, vec!["clase", "sqlite"]);
        Ok(())
    }

    #[test]
    fn handles_markdown_code_fence_and_missing_end_delimiter() -> Result<()> {
        let raw = "```markdown\n<<<VOX_NOTE_START>>>\n---\ntitle: Minuta\nfilename: minuta-hoy\n---\n# Minuta\nContenido\n```";
        let notes = parse_llm_notes(raw)?;
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].title.as_deref(), Some("Minuta"));
        assert_eq!(notes[0].filename.as_deref(), Some("minuta-hoy"));
        assert!(notes[0].body.contains("Contenido"));
        Ok(())
    }

    #[test]
    fn falls_back_to_single_note_when_llm_omits_delimiters() -> Result<()> {
        let raw = "# Resumen libre\n\nTexto generado sin delimitadores.";
        let notes = parse_llm_notes(raw)?;
        assert_eq!(notes.len(), 1);
        assert!(notes[0].filename.is_none());
        assert!(notes[0].body.contains("Resumen libre"));
        Ok(())
    }

    #[test]
    fn rejects_empty_or_bodyless_output() {
        assert!(parse_llm_notes("   \n  ").is_err());
        assert!(parse_llm_notes("<<<VOX_NOTE_START>>>\n---\ntitle: Solo meta\n---\n<<<VOX_NOTE_END>>>").is_err());
    }
}
