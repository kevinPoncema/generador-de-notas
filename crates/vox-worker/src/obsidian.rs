use anyhow::{Context, Result};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use vox_core::Profile;

/// Cliente para consultar notas previas (BM25) y escribir archivos `.md` en un Vault de Obsidian.
pub struct ObsidianVault {
    root: PathBuf,
}

#[derive(Debug, Clone)]
pub struct NoteHit {
    #[allow(dead_code)]
    pub path: PathBuf,
    pub title: String,
    pub snippet: String,
    pub score: f64,
}

impl ObsidianVault {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Busca notas `.md` previas usando una puntuación BM25 ligera en memoria.
    pub fn search_bm25(&self, query: &str, limit: usize) -> Result<Vec<NoteHit>> {
        if !self.root.exists() || limit == 0 {
            return Ok(Vec::new());
        }

        let query_terms = tokenize(query);
        if query_terms.is_empty() {
            return Ok(Vec::new());
        }

        let mut docs: Vec<(PathBuf, String, String, Vec<String>)> = Vec::new();
        collect_markdown_files(&self.root, &mut docs)?;
        if docs.is_empty() {
            return Ok(Vec::new());
        }

        let doc_count = docs.len() as f64;
        let avg_dl = docs.iter().map(|d| d.3.len() as f64).sum::<f64>() / doc_count;

        let unique_query_terms: HashSet<&str> = query_terms.iter().map(String::as_str).collect();
        let mut doc_freq: HashMap<&str, usize> = HashMap::new();
        for (_, _, _, tokens) in &docs {
            let seen: HashSet<&str> = tokens.iter().map(String::as_str).collect();
            for term in &unique_query_terms {
                if seen.contains(term) {
                    *doc_freq.entry(term).or_insert(0) += 1;
                }
            }
        }

        let k1 = 1.5_f64;
        let b = 0.75_f64;

        let mut scored: Vec<NoteHit> = docs
            .into_iter()
            .filter_map(|(path, title, content, tokens)| {
                let dl = tokens.len() as f64;
                if dl == 0.0 {
                    return None;
                }

                let mut tf_map: HashMap<&str, usize> = HashMap::new();
                for token in &tokens {
                    *tf_map.entry(token.as_str()).or_insert(0) += 1;
                }

                let mut score = 0.0_f64;
                for term in &unique_query_terms {
                    let tf = *tf_map.get(term).unwrap_or(&0) as f64;
                    if tf == 0.0 {
                        continue;
                    }
                    let df = *doc_freq.get(term).unwrap_or(&0) as f64;
                    let idf = ((doc_count - df + 0.5) / (df + 0.5) + 1.0).ln();
                    score += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avg_dl))));
                }

                if score > 0.0 {
                    let snippet = content.chars().take(320).collect();
                    Some(NoteHit {
                        path,
                        title,
                        snippet,
                        score,
                    })
                } else {
                    None
                }
            })
            .collect();

        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(limit);
        Ok(scored)
    }

    /// Escribe una nota `.md` con frontmatter YAML dentro de `<vault>/<output_subdir>/`.
    pub fn write_note(
        &self,
        profile: &Profile,
        transcript_id: i64,
        source_app: &str,
        body_markdown: &str,
    ) -> Result<PathBuf> {
        let target_dir = self.root.join(&profile.output_subdir);
        fs::create_dir_all(&target_dir).with_context(|| {
            format!(
                "No se pudo crear el subdirectorio del Vault: {}",
                target_dir.display()
            )
        })?;

        let filename = format!("{}_t{transcript_id}.md", profile.name);
        let full_path = target_dir.join(filename);

        let tags_yaml = profile
            .tags
            .iter()
            .map(|t| format!("  - {t}"))
            .collect::<Vec<_>>()
            .join("\n");

        let note = format!(
            "---\nprofile: {}\nsource_app: {}\ntranscript_id: {}\ntags:\n{}\n---\n\n{}\n",
            profile.name, source_app, transcript_id, tags_yaml, body_markdown
        );

        fs::write(&full_path, note)
            .with_context(|| format!("Error escribiendo nota Markdown en {}", full_path.display()))?;

        Ok(full_path)
    }
}

fn collect_markdown_files(
    dir: &Path,
    out: &mut Vec<(PathBuf, String, String, Vec<String>)>,
) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_markdown_files(&path, out)?;
        } else if path.extension().and_then(|e| e.to_str()) == Some("md") {
            if let Ok(content) = fs::read_to_string(&path) {
                let title = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("nota")
                    .to_string();
                let tokens = tokenize(&content);
                out.push((path, title, content, tokens));
            }
        }
    }
    Ok(())
}

fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 3)
        .map(|w| w.to_lowercase())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_bm25_ranks_relevant_note_first() -> Result<()> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)?
            .as_nanos();
        let tmp_dir = std::env::temp_dir().join(format!("vox_pipe_bm25_{nanos}"));
        fs::create_dir_all(&tmp_dir)?;

        fs::write(
            tmp_dir.join("sistemas_distribuidos.md"),
            "Consenso distribuido Raft liderazgo replicacion de logs SQLite WAL",
        )?;
        fs::write(
            tmp_dir.join("receta_pasta.md"),
            "Ingredientes salsa tomate albahaca coccion al dente",
        )?;

        let vault = ObsidianVault::new(&tmp_dir);
        let hits = vault.search_bm25("consenso Raft replicacion", 2)?;

        fs::remove_dir_all(&tmp_dir)?;

        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].title, "sistemas_distribuidos");
        Ok(())
    }
}
