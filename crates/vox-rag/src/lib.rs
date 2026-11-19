use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy)]
pub struct RagConfig {
    pub top_k: usize,
    pub max_catalog_titles: usize,
    pub max_snippet_chars: usize,
    pub bm25_k1: f64,
    pub bm25_b: f64,
}

impl Default for RagConfig {
    fn default() -> Self {
        Self {
            top_k: 3,
            max_catalog_titles: 50,
            max_snippet_chars: 350,
            bm25_k1: 1.5,
            bm25_b: 0.75,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RagQuery {
    pub base_subdir: String,
    pub context_folder: Option<String>,
    pub query_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RetrievedNote {
    pub title: String,
    pub relative_path: String,
    pub snippet: String,
    pub score: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct VaultContext {
    pub existing_folders: Vec<String>,
    pub catalog_titles: Vec<String>,
    pub related_notes: Vec<RetrievedNote>,
}

pub trait RagService: Send + Sync {
    fn retrieve(&self, query: &RagQuery) -> Result<VaultContext>;
}

pub struct LocalVaultRag {
    vault_root: PathBuf,
    config: RagConfig,
}

impl LocalVaultRag {
    pub fn new(vault_root: impl Into<PathBuf>, config: RagConfig) -> Self {
        Self {
            vault_root: vault_root.into(),
            config,
        }
    }

    fn list_existing_folders(&self, base_subdir: &str) -> Result<Vec<String>> {
        let base_dir = self.vault_root.join(base_subdir);
        if !base_dir.is_dir() {
            return Ok(Vec::new());
        }

        let mut folders = Vec::new();
        for entry in fs::read_dir(&base_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    if !name.starts_with('.') {
                        folders.push(name.to_string());
                    }
                }
            }
        }
        folders.sort();
        Ok(folders)
    }

    fn collect_catalog_titles(
        &self,
        base_subdir: &str,
        context_folder: Option<&str>,
    ) -> Result<Vec<String>> {
        if self.config.max_catalog_titles == 0 {
            return Ok(Vec::new());
        }

        let scope_dir = match context_folder.filter(|s| !s.trim().is_empty()) {
            Some(folder) => {
                let candidate = self.vault_root.join(base_subdir).join(folder);
                if candidate.is_dir() {
                    candidate
                } else {
                    self.vault_root.join(base_subdir)
                }
            }
            None => self.vault_root.join(base_subdir),
        };

        if !scope_dir.is_dir() {
            return Ok(Vec::new());
        }

        let mut titles = Vec::new();
        collect_note_stems(&scope_dir, &mut titles)?;
        titles.sort();
        titles.dedup();
        titles.truncate(self.config.max_catalog_titles);
        Ok(titles)
    }

    fn search_related_notes(&self, query_text: &str) -> Result<Vec<RetrievedNote>> {
        if !self.vault_root.is_dir() || self.config.top_k == 0 {
            return Ok(Vec::new());
        }

        let query_terms = tokenize(query_text);
        if query_terms.is_empty() {
            return Ok(Vec::new());
        }

        let mut documents = Vec::new();
        collect_markdown_documents(&self.vault_root, &self.vault_root, &mut documents)?;
        if documents.is_empty() {
            return Ok(Vec::new());
        }

        let total_docs = documents.len() as f64;
        let avg_doc_len = documents
            .iter()
            .map(|doc| doc.tokens.len() as f64)
            .sum::<f64>()
            / total_docs;

        let unique_terms: HashSet<&str> = query_terms.iter().map(String::as_str).collect();
        let doc_freq = compute_document_frequencies(&documents, &unique_terms);

        let mut scored: Vec<RetrievedNote> = documents
            .into_iter()
            .filter_map(|doc| {
                let score = compute_bm25_score(
                    &doc.tokens,
                    &unique_terms,
                    &doc_freq,
                    total_docs,
                    avg_doc_len,
                    self.config.bm25_k1,
                    self.config.bm25_b,
                );
                if score > 0.0 {
                    let body = strip_yaml_frontmatter(&doc.raw_content);
                    let snippet = build_snippet(body, self.config.max_snippet_chars);
                    Some(RetrievedNote {
                        title: doc.title,
                        relative_path: doc.relative_path,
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
                .then_with(|| a.title.cmp(&b.title))
        });
        scored.truncate(self.config.top_k);
        Ok(scored)
    }
}

impl RagService for LocalVaultRag {
    fn retrieve(&self, query: &RagQuery) -> Result<VaultContext> {
        if !self.vault_root.is_dir() {
            return Ok(VaultContext::default());
        }

        let existing_folders = self.list_existing_folders(&query.base_subdir)?;
        let catalog_titles =
            self.collect_catalog_titles(&query.base_subdir, query.context_folder.as_deref())?;
        let related_notes = self.search_related_notes(&query.query_text)?;

        Ok(VaultContext {
            existing_folders,
            catalog_titles,
            related_notes,
        })
    }
}

struct IndexedDocument {
    title: String,
    relative_path: String,
    raw_content: String,
    tokens: Vec<String>,
}

fn collect_note_stems(dir: &Path, out: &mut Vec<String>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if is_hidden(&path) {
            continue;
        }
        if path.is_dir() {
            collect_note_stems(&path, out)?;
        } else if path.extension().and_then(|e| e.to_str()) == Some("md") {
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                out.push(stem.to_string());
            }
        }
    }
    Ok(())
}

fn collect_markdown_documents(
    root: &Path,
    dir: &Path,
    out: &mut Vec<IndexedDocument>,
) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if is_hidden(&path) {
            continue;
        }
        if path.is_dir() {
            collect_markdown_documents(root, &path, out)?;
        } else if path.extension().and_then(|e| e.to_str()) == Some("md") {
            if let Ok(raw_content) = fs::read_to_string(&path) {
                let title = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("nota")
                    .to_string();
                let relative_path = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .replace('\\', "/");
                let tokens = tokenize(&format!("{title} {raw_content}"));
                out.push(IndexedDocument {
                    title,
                    relative_path,
                    raw_content,
                    tokens,
                });
            }
        }
    }
    Ok(())
}

fn compute_document_frequencies<'a>(
    documents: &[IndexedDocument],
    query_terms: &HashSet<&'a str>,
) -> HashMap<&'a str, usize> {
    let mut doc_freq = HashMap::new();
    for doc in documents {
        let seen: HashSet<&str> = doc.tokens.iter().map(String::as_str).collect();
        for &term in query_terms {
            if seen.contains(term) {
                *doc_freq.entry(term).or_insert(0) += 1;
            }
        }
    }
    doc_freq
}

fn compute_bm25_score(
    tokens: &[String],
    query_terms: &HashSet<&str>,
    doc_freq: &HashMap<&str, usize>,
    total_docs: f64,
    avg_doc_len: f64,
    k1: f64,
    b: f64,
) -> f64 {
    let dl = tokens.len() as f64;
    if dl == 0.0 || avg_doc_len == 0.0 {
        return 0.0;
    }

    let mut term_freq: HashMap<&str, usize> = HashMap::new();
    for token in tokens {
        *term_freq.entry(token.as_str()).or_insert(0) += 1;
    }

    let mut score = 0.0;
    for &term in query_terms {
        let tf = *term_freq.get(term).unwrap_or(&0) as f64;
        if tf == 0.0 {
            continue;
        }
        let df = *doc_freq.get(term).unwrap_or(&0) as f64;
        let idf = ((total_docs - df + 0.5) / (df + 0.5) + 1.0).ln();
        score += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avg_doc_len))));
    }
    score
}

fn is_hidden(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .map(|n| n.starts_with('.'))
        .unwrap_or(false)
}

fn strip_yaml_frontmatter(content: &str) -> &str {
    let trimmed = content.trim_start();
    if let Some(rest) = trimmed.strip_prefix("---") {
        if let Some(end_idx) = rest.find("\n---") {
            let after_closing = &rest[end_idx + 4..];
            return after_closing.trim_start();
        }
    }
    trimmed
}

fn build_snippet(text: &str, max_chars: usize) -> String {
    let normalized = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ");

    let mut chars = normalized.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}...")
    } else {
        collected
    }
}

fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() >= 3)
        .map(|w| w.to_lowercase())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn create_temp_vault(tag: &str) -> Result<PathBuf> {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir = std::env::temp_dir().join(format!("vox_rag_{tag}_{nanos}"));
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    #[test]
    fn retrieves_folders_catalog_and_ranked_bm25_notes() -> Result<()> {
        let vault = create_temp_vault("happy")?;
        let sd_dir = vault.join("Clases/Sistemas Distribuidos");
        let bd_dir = vault.join("Clases/Bases de Datos");
        let hidden_dir = vault.join(".obsidian");
        fs::create_dir_all(&sd_dir)?;
        fs::create_dir_all(&bd_dir)?;
        fs::create_dir_all(&hidden_dir)?;

        fs::write(
            sd_dir.join("consenso-raft.md"),
            "---\ntags:\n  - raft\n---\n# Consenso Raft\nElección de líder y replicación de logs en sistemas distribuidos.",
        )?;
        fs::write(
            sd_dir.join("relojes-lamport.md"),
            "# Relojes de Lamport\nOrdenamiento causal de eventos concurrentes.",
        )?;
        fs::write(
            bd_dir.join("sqlite-wal.md"),
            "# SQLite WAL\nWrite-Ahead Logging para lecturas concurrentes.",
        )?;
        fs::write(hidden_dir.join("workspace.md"), "raft liderazgo oculto")?;

        let rag = LocalVaultRag::new(&vault, RagConfig::default());
        let ctx = rag.retrieve(&RagQuery {
            base_subdir: "Clases".to_string(),
            context_folder: Some("Sistemas Distribuidos".to_string()),
            query_text: "Hoy continuamos con consenso Raft y replicación de logs".to_string(),
        })?;

        fs::remove_dir_all(&vault)?;

        assert_eq!(
            ctx.existing_folders,
            vec!["Bases de Datos".to_string(), "Sistemas Distribuidos".to_string()]
        );
        assert_eq!(
            ctx.catalog_titles,
            vec!["consenso-raft".to_string(), "relojes-lamport".to_string()]
        );
        assert_eq!(ctx.related_notes.len(), 1);
        assert_eq!(ctx.related_notes[0].title, "consenso-raft");
        assert!(!ctx.related_notes[0].snippet.contains("tags:"));
        assert!(ctx.related_notes[0].snippet.contains("Elección de líder"));
        Ok(())
    }

    #[test]
    fn returns_empty_context_for_missing_vault_or_empty_query() -> Result<()> {
        let missing = PathBuf::from("/tmp/vox_rag_nonexistent_vault_123456");
        let rag = LocalVaultRag::new(&missing, RagConfig::default());

        let ctx = rag.retrieve(&RagQuery {
            base_subdir: "Clases".to_string(),
            context_folder: None,
            query_text: "consenso".to_string(),
        })?;
        assert_eq!(ctx, VaultContext::default());

        let vault = create_temp_vault("empty_query")?;
        fs::create_dir_all(vault.join("Clases/Redes"))?;
        fs::write(vault.join("Clases/Redes/tcp.md"), "Protocolo TCP")?;

        let rag_existing = LocalVaultRag::new(&vault, RagConfig::default());
        let ctx_empty_query = rag_existing.retrieve(&RagQuery {
            base_subdir: "Clases".to_string(),
            context_folder: None,
            query_text: "a b".to_string(),
        })?;
        fs::remove_dir_all(&vault)?;

        assert_eq!(ctx_empty_query.existing_folders, vec!["Redes".to_string()]);
        assert_eq!(ctx_empty_query.catalog_titles, vec!["tcp".to_string()]);
        assert!(ctx_empty_query.related_notes.is_empty());
        Ok(())
    }

    #[test]
    fn respects_catalog_top_k_and_snippet_limits() -> Result<()> {
        let vault = create_temp_vault("limits")?;
        let dir = vault.join("Clases/Rust");
        fs::create_dir_all(&dir)?;

        for i in 1..=5 {
            fs::write(
                dir.join(format!("tema-{i}.md")),
                format!("Rust ownership borrowing lifetimes {}", "detalle ".repeat(40)),
            )?;
        }

        let rag = LocalVaultRag::new(
            &vault,
            RagConfig {
                top_k: 2,
                max_catalog_titles: 3,
                max_snippet_chars: 40,
                ..RagConfig::default()
            },
        );
        let ctx = rag.retrieve(&RagQuery {
            base_subdir: "Clases".to_string(),
            context_folder: Some("Rust".to_string()),
            query_text: "ownership borrowing lifetimes".to_string(),
        })?;

        fs::remove_dir_all(&vault)?;

        assert_eq!(ctx.catalog_titles.len(), 3);
        assert_eq!(ctx.related_notes.len(), 2);
        assert!(ctx.related_notes[0].snippet.ends_with("..."));
        assert!(ctx.related_notes[0].snippet.chars().count() <= 43);
        Ok(())
    }
}
