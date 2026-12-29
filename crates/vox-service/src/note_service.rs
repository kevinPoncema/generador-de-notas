use std::path::PathBuf;
use tracing::{info, warn};
use vox_core::{Profile, SynthesisResult, Transcript, Translator};
use vox_rag::{RagQuery, RagService, VaultContext};

use crate::chunking::{split_transcript_for_map_reduce, ChunkingConfig};
use crate::error::ServiceError;
use crate::llm_chain::{LlmError, LlmSynthesizer};
use crate::obsidian::{NoteWriter, WriteNoteContext, WrittenNote};
use crate::parser::parse_llm_notes;
use crate::prompt::{
    build_chunk_extraction_prompt, build_reduce_synthesis_prompt, build_synthesis_prompt,
};

/// Entrada de negocio para sintetizar notas Markdown a partir de una transcripción.
#[derive(Debug, Clone)]
pub struct SynthesizeNoteInput<'a> {
    pub transcript: &'a Transcript,
    pub input_text: &'a str,
    pub profile_override: Option<&'a str>,
    pub context_override: Option<&'a str>,
}

/// Resultado de negocio de la síntesis y escritura de notas en el Vault.
#[derive(Debug, Clone)]
pub struct SynthesizedNoteOutput {
    pub provider: String,
    pub tokens_in: i64,
    pub tokens_out: i64,
    pub cost_usd: f64,
    pub written_notes: Vec<WrittenNote>,
}

/// Servicio puro de lógica de negocio para traducción y síntesis de notas.
///
/// No conoce SQLite, colas, reintentos ni estados de jobs.
pub struct NoteSynthesisService<G, Tr, L, W> {
    rag: G,
    translator: Tr,
    synthesizer: L,
    writer: W,
    profiles_dir: PathBuf,
    chunking: ChunkingConfig,
}

impl<G, Tr, L, W> NoteSynthesisService<G, Tr, L, W>
where
    G: RagService,
    Tr: Translator,
    L: LlmSynthesizer,
    W: NoteWriter,
{
    pub fn new(
        rag: G,
        translator: Tr,
        synthesizer: L,
        writer: W,
        profiles_dir: impl Into<PathBuf>,
    ) -> Self {
        Self {
            rag,
            translator,
            synthesizer,
            writer,
            profiles_dir: profiles_dir.into(),
            chunking: ChunkingConfig::from_env(),
        }
    }

    pub fn with_chunking(mut self, chunking: ChunkingConfig) -> Self {
        self.chunking = chunking;
        self
    }

    pub async fn translate(
        &self,
        text: &str,
        source_lang: &str,
        target_lang: &str,
    ) -> Result<String, ServiceError> {
        self.translator
            .translate(text, source_lang, target_lang)
            .await
            .map_err(|e| ServiceError::retryable(e.to_string()))
    }

    pub async fn synthesize_notes(
        &self,
        input: SynthesizeNoteInput<'_>,
    ) -> Result<SynthesizedNoteOutput, ServiceError> {
        let profile_name = input
            .profile_override
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&input.transcript.profile);

        let profile = Profile::load_by_name(&self.profiles_dir, profile_name)
            .map_err(|e| ServiceError::fatal(e.to_string()))?;

        let effective_transcript =
            match input.context_override.map(str::trim).filter(|c| !c.is_empty()) {
                Some(ctx) => {
                    let mut cloned = input.transcript.clone();
                    cloned.context = Some(ctx.to_string());
                    cloned.profile = profile.name.clone();
                    cloned
                }
                None => {
                    let mut cloned = input.transcript.clone();
                    cloned.profile = profile.name.clone();
                    cloned
                }
            };

        let vault_context =
            self.retrieve_rag_context(&profile, &effective_transcript, input.input_text);

        let synthesis = self
            .run_synthesis_pipeline(&profile, &effective_transcript, input.input_text, &vault_context)
            .await?;

        let parsed_notes = parse_llm_notes(&synthesis.markdown)
            .map_err(|e| ServiceError::fatal(e.to_string()))?;

        let written_notes = self
            .writer
            .write_notes(
                &parsed_notes,
                &WriteNoteContext {
                    profile: &profile,
                    transcript: &effective_transcript,
                    provider: &synthesis.provider,
                },
            )
            .map_err(|e| ServiceError::fatal(e.to_string()))?;

        info!(
            provider = %synthesis.provider,
            notes_written = written_notes.len(),
            tokens_in = synthesis.tokens_in,
            tokens_out = synthesis.tokens_out,
            "Servicio de notas completó síntesis y escritura en Obsidian"
        );

        Ok(SynthesizedNoteOutput {
            provider: synthesis.provider,
            tokens_in: synthesis.tokens_in,
            tokens_out: synthesis.tokens_out,
            cost_usd: synthesis.cost_usd,
            written_notes,
        })
    }

    async fn run_synthesis_pipeline(
        &self,
        profile: &Profile,
        transcript: &Transcript,
        input_text: &str,
        vault_context: &VaultContext,
    ) -> Result<SynthesisResult, ServiceError> {
        let chunks = split_transcript_for_map_reduce(input_text, self.chunking);
        if chunks.len() <= 1 {
            let prompt = build_synthesis_prompt(profile, transcript, input_text, vault_context);
            return self
                .synthesizer
                .synthesize(&prompt)
                .await
                .map_err(map_llm_error);
        }

        let total_chunks = chunks.len();
        info!(
            total_chunks,
            profile = %profile.name,
            "Transcripción larga detectada; ejecutando síntesis Map-Reduce para preservar todo el contenido"
        );

        let mut total_tokens_in = 0_i64;
        let mut total_tokens_out = 0_i64;
        let mut total_cost_usd = 0.0_f64;
        let mut extracted_blocks = Vec::with_capacity(total_chunks);

        for (idx, chunk) in chunks.iter().enumerate() {
            let chunk_num = idx + 1;
            let map_prompt =
                build_chunk_extraction_prompt(profile, transcript, chunk, chunk_num, total_chunks);
            let res = self
                .synthesizer
                .synthesize(&map_prompt)
                .await
                .map_err(map_llm_error)?;

            total_tokens_in += res.tokens_in;
            total_tokens_out += res.tokens_out;
            total_cost_usd += res.cost_usd;

            info!(
                chunk = chunk_num,
                total_chunks,
                provider = %res.provider,
                "Bloque MAP extraído"
            );

            extracted_blocks.push(format!(
                "### Bloque {chunk_num}/{total_chunks}\n{}",
                res.markdown.trim()
            ));
        }

        let merged_extracts = extracted_blocks.join("\n\n---\n\n");
        let reduce_prompt =
            build_reduce_synthesis_prompt(profile, transcript, &merged_extracts, vault_context);
        let final_res = self
            .synthesizer
            .synthesize(&reduce_prompt)
            .await
            .map_err(map_llm_error)?;

        Ok(SynthesisResult {
            provider: final_res.provider,
            markdown: final_res.markdown,
            tokens_in: total_tokens_in + final_res.tokens_in,
            tokens_out: total_tokens_out + final_res.tokens_out,
            cost_usd: total_cost_usd + final_res.cost_usd,
        })
    }

    fn retrieve_rag_context(
        &self,
        profile: &Profile,
        transcript: &Transcript,
        query_text: &str,
    ) -> VaultContext {
        let query = RagQuery {
            base_subdir: profile.output_subdir.clone(),
            context_folder: transcript.context.clone(),
            query_text: query_text.to_string(),
        };

        match self.rag.retrieve(&query) {
            Ok(ctx) => ctx,
            Err(err) => {
                warn!(
                    error = %err,
                    "Servicio RAG falló; continuando síntesis sin contexto previo del Vault"
                );
                VaultContext::default()
            }
        }
    }
}

fn map_llm_error(err: LlmError) -> ServiceError {
    match err {
        LlmError::Retryable(msg) => ServiceError::retryable(msg),
        LlmError::Fatal(msg) => ServiceError::fatal(msg),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use std::sync::{Arc, Mutex};
    use std::time::{SystemTime, UNIX_EPOCH};
    use vox_rag::{LocalVaultRag, RagConfig};

    use crate::obsidian::ObsidianNoteWriter;
    use crate::prompt::SynthesisPrompt;
    use crate::translator::LocalTranslator;

    struct RecordingSynthesizer {
        prompts: Arc<Mutex<Vec<SynthesisPrompt>>>,
    }

    #[async_trait]
    impl LlmSynthesizer for RecordingSynthesizer {
        async fn synthesize(&self, prompt: &SynthesisPrompt) -> Result<SynthesisResult, LlmError> {
            let mut guard = self.prompts.lock().unwrap();
            let call_idx = guard.len() + 1;
            guard.push(prompt.clone());

            let markdown = if prompt.system.contains("FASE DE EXTRACCIÓN") {
                format!("- [00:{call_idx:02}:00] Concepto clave extraído del bloque {call_idx}")
            } else {
                "<<<VOX_NOTE_START>>>\n---\ntitle: \"Clase Completa\"\nfilename: \"clase-completa\"\nfolder: \"Algebra\"\ntags:\n  - clase\n---\n# Clase Completa\nConsolidación final con [00:01:00].\n<<<VOX_NOTE_END>>>".to_string()
            };

            Ok(SynthesisResult {
                provider: "openrouter:deepseek/deepseek-v3.2".to_string(),
                markdown,
                tokens_in: 100,
                tokens_out: 50,
                cost_usd: 0.001,
            })
        }
    }

    fn profiles_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../profiles")
    }

    #[tokio::test]
    async fn uses_map_reduce_for_long_transcript_and_accumulates_metrics() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let vault = std::env::temp_dir().join(format!("vox_mr_test_{nanos}"));
        std::fs::create_dir_all(&vault).unwrap();

        let prompts = Arc::new(Mutex::new(Vec::new()));
        let service = NoteSynthesisService::new(
            LocalVaultRag::new(&vault, RagConfig::default()),
            LocalTranslator::new("local-nllb"),
            RecordingSynthesizer {
                prompts: Arc::clone(&prompts),
            },
            ObsidianNoteWriter::new(&vault),
            profiles_dir(),
        )
        .with_chunking(ChunkingConfig {
            word_threshold: 40,
            target_chunk_words: 35,
            overlap_words: 10,
        });

        let long_text = (0..15)
            .map(|i| format!("[00:{i:02}:00] Explicación detallada del teorema número {i} de álgebra lineal."))
            .collect::<Vec<_>>()
            .join("\n");

        let transcript = Transcript {
            id: 10,
            recording_id: Some(1),
            title: "Álgebra 2h".to_string(),
            context: Some("Algebra".to_string()),
            source_app: "zoom".to_string(),
            profile: "clase".to_string(),
            detected_lang: "es".to_string(),
            raw_text: long_text.clone(),
            audio_duration_s: 7200,
            created_at: "2026-12-29 10:00:00".to_string(),
        };

        let out = service
            .synthesize_notes(SynthesizeNoteInput {
                transcript: &transcript,
                input_text: &long_text,
                profile_override: None,
                context_override: None,
            })
            .await
            .unwrap();

        let calls = prompts.lock().unwrap();
        // Debe haber múltiples llamadas MAP + 1 llamada REDUCE final
        assert!(calls.len() >= 3);
        assert!(calls[0].system.contains("FASE DE EXTRACCIÓN"));
        assert!(calls.last().unwrap().user.contains("Extractos estructurados"));
        assert_eq!(out.tokens_in, (calls.len() as i64) * 100);
        assert_eq!(out.tokens_out, (calls.len() as i64) * 50);
        assert_eq!(out.written_notes.len(), 1);

        let _ = std::fs::remove_dir_all(&vault);
    }
}
