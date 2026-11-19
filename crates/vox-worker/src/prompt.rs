use vox_core::{Profile, Transcript};
use vox_rag::VaultContext;

pub const NOTE_START_DELIMITER: &str = "<<<VOX_NOTE_START>>>";
pub const NOTE_END_DELIMITER: &str = "<<<VOX_NOTE_END>>>";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SynthesisPrompt {
    pub system: String,
    pub user: String,
}

pub fn build_synthesis_prompt(
    profile: &Profile,
    transcript: &Transcript,
    input_text: &str,
    vault_context: &VaultContext,
) -> SynthesisPrompt {
    let system = build_system_instructions(profile);
    let user = build_user_payload(profile, transcript, input_text, vault_context);
    SynthesisPrompt { system, user }
}

fn build_system_instructions(profile: &Profile) -> String {
    let note_limit = if profile.notes.allow_multiple {
        profile.notes.max_notes.max(1)
    } else {
        1
    };

    let granularity_rule = if note_limit > 1 {
        format!(
            "Puedes generar entre 1 y {note_limit} notas en Markdown puro si el contenido cubre temas claramente diferenciados. Si generas 2 o más notas, enlázalas entre sí usando [[filename]] tanto en el texto como en una sección '## Notas relacionadas'."
        )
    } else {
        "Genera exactamente 1 sola nota consolidada en Markdown puro.".to_string()
    };

    format!(
        "{base}\n\n\
Reglas de formato de salida (OBLIGATORIAS):\n\
- Responde ÚNICAMENTE con bloques de notas delimitados por {NOTE_START_DELIMITER} y {NOTE_END_DELIMITER}.\n\
- No agregues texto explicativo fuera de los delimitadores ni envuelvas la respuesta en bloques de código.\n\
- {granularity_rule}\n\
- Cada bloque debe iniciar con frontmatter YAML válido entre líneas '---' con estas claves:\n\
  title: Título legible de la nota\n\
  filename: nombre-en-kebab-case-sin-extension\n\
  folder: subcarpeta-destino (asignatura, cliente, proyecto o tema)\n\
  tags:\n\
    - etiqueta1\n\
- Si el contenido amplía una nota ya existente listada en el catálogo del Vault, reutiliza EXACTAMENTE ese mismo 'filename' para que el sistema anexe el contenido nuevo a la nota existente.\n\
- Enlaza notas previas relevantes usando wikilinks [[nombre-de-nota]] cuando exista relación real.",
        base = profile.prompt.system.trim()
    )
}

fn build_user_payload(
    profile: &Profile,
    transcript: &Transcript,
    input_text: &str,
    vault_context: &VaultContext,
) -> String {
    let mut parts = Vec::new();

    parts.push(format!(
        "Metadatos de la sesión:\n- Perfil: {}\n- Título base: {}\n- Fuente: {}\n- Idioma: {}\n- Carpeta raíz del perfil: {}",
        profile.name,
        if transcript.title.trim().is_empty() {
            "Sin título"
        } else {
            transcript.title.as_str()
        },
        transcript.source_app,
        transcript.detected_lang,
        profile.output_subdir
    ));

    if let Some(ctx) = transcript.context.as_deref().filter(|c| !c.trim().is_empty()) {
        parts.push(format!(
            "Contexto / Carpeta asignada por el usuario (USA EXACTAMENTE este valor en 'folder'): {ctx}"
        ));
    } else if !vault_context.existing_folders.is_empty() {
        parts.push(format!(
            "Carpetas existentes en '{}' (si corresponde a una, usa EXACTAMENTE ese nombre en 'folder'; solo propone una nueva si ninguna encaja):\n- {}",
            profile.output_subdir,
            vault_context.existing_folders.join("\n- ")
        ));
    } else {
        parts.push(
            "No se indicó contexto explícito ni hay carpetas previas; infiere un nombre limpio y conciso para 'folder'."
                .to_string(),
        );
    }

    if !profile.prompt.sections.is_empty() {
        parts.push(format!(
            "Secciones sugeridas:\n- {}",
            profile.prompt.sections.join("\n- ")
        ));
    }

    if !vault_context.catalog_titles.is_empty() {
        parts.push(format!(
            "Catálogo de notas existentes en el Vault (reutiliza el mismo filename si corresponde anexar, o enlaza con [[filename]]):\n- {}",
            vault_context.catalog_titles.join("\n- ")
        ));
    }

    if !vault_context.related_notes.is_empty() {
        let excerpts = vault_context
            .related_notes
            .iter()
            .map(|n| format!("- [[{}]] ({}): {}", n.title, n.relative_path, n.snippet))
            .collect::<Vec<_>>()
            .join("\n");
        parts.push(format!(
            "Extractos de notas previas más relacionadas (RAG BM25):\n{excerpts}"
        ));
    }

    parts.push(format!("Transcripción:\n{input_text}"));

    parts.join("\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use vox_core::profile::{AudioConfig, NotesConfig, PromptConfig};
    use vox_rag::RetrievedNote;

    fn sample_profile(allow_multiple: bool, max_notes: usize) -> Profile {
        Profile {
            name: "clase".to_string(),
            description: "Apuntes".to_string(),
            output_subdir: "Clases".to_string(),
            default_language: "es".to_string(),
            tags: vec!["clase".to_string()],
            audio: AudioConfig::default(),
            notes: NotesConfig {
                allow_multiple,
                max_notes,
            },
            prompt: PromptConfig {
                system: "Eres un asistente académico.".to_string(),
                sections: vec!["Resumen".to_string(), "Conceptos".to_string()],
            },
        }
    }

    fn sample_transcript(context: Option<&str>) -> Transcript {
        Transcript {
            id: 1,
            title: "Raft y WAL".to_string(),
            context: context.map(str::to_string),
            source_app: "chrome".to_string(),
            profile: "clase".to_string(),
            detected_lang: "es".to_string(),
            raw_text: "[00:00:00] Consenso Raft".to_string(),
            audio_duration_s: 120,
            created_at: "2026-11-18 18:00:00".to_string(),
        }
    }

    #[test]
    fn builds_unified_prompt_with_delimiters_folders_catalog_and_rag_excerpts() {
        let profile = sample_profile(true, 4);
        let transcript = sample_transcript(None);
        let vault_ctx = VaultContext {
            existing_folders: vec!["Sistemas Distribuidos".to_string()],
            catalog_titles: vec!["consenso-raft".to_string()],
            related_notes: vec![RetrievedNote {
                title: "consenso-raft".to_string(),
                relative_path: "Clases/Sistemas Distribuidos/consenso-raft.md".to_string(),
                snippet: "Elección de líder".to_string(),
                score: 2.4,
            }],
        };

        let prompt = build_synthesis_prompt(&profile, &transcript, &transcript.raw_text, &vault_ctx);

        assert!(prompt.system.contains(NOTE_START_DELIMITER));
        assert!(prompt.system.contains(NOTE_END_DELIMITER));
        assert!(prompt.system.contains("entre 1 y 4 notas"));
        assert!(prompt.user.contains("Sistemas Distribuidos"));
        assert!(prompt.user.contains("consenso-raft"));
        assert!(prompt.user.contains("Elección de líder"));
    }

    #[test]
    fn enforces_explicit_user_context_and_single_note_mode() {
        let profile = sample_profile(false, 1);
        let transcript = sample_transcript(Some("Cliente Acme"));

        let prompt = build_synthesis_prompt(
            &profile,
            &transcript,
            &transcript.raw_text,
            &VaultContext::default(),
        );

        assert!(prompt.system.contains("exactamente 1 sola nota"));
        assert!(prompt.user.contains("Cliente Acme"));
    }
}
