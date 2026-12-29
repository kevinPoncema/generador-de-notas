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
    let system = build_system_instructions(profile, false);
    let user = build_user_payload(profile, transcript, input_text, vault_context, false);
    SynthesisPrompt { system, user }
}

/// Prompt de fase MAP: extrae hechos estructurados, fórmulas, tareas y timestamps de un bloque
/// de una transcripción larga para evitar pérdida de detalle en la parte intermedia.
pub fn build_chunk_extraction_prompt(
    profile: &Profile,
    transcript: &Transcript,
    chunk_text: &str,
    chunk_index: usize,
    total_chunks: usize,
) -> SynthesisPrompt {
    let sections_hint = if profile.prompt.sections.is_empty() {
        String::new()
    } else {
        format!(
            "\nSecciones objetivo del perfil '{}': {}",
            profile.name,
            profile.prompt.sections.join(", ")
        )
    };

    let system = format!(
        "{base}\n\n\
Estás en la FASE DE EXTRACCIÓN (bloque {chunk_index} de {total_chunks} de una sesión larga).\n\
Reglas estrictas para este bloque:\n\
- NO generes frontmatter YAML ni delimitadores {NOTE_START_DELIMITER}; responde en Markdown estructurado limpio.\n\
- Ignora charla irrelevante (pase de lista, chistes, problemas de audio/conexión, muletillas).\n\
- Conserva TODOS los conceptos clave, definiciones, demostraciones, ejemplos prácticos, decisiones, tareas, entregas y fechas importantes que aparezcan en este bloque.\n\
- Escribe cualquier fórmula o expresión matemática en LaTeX válido (`$...$` o `$$...$$`).\n\
- Preserva los timestamps `[HH:MM:SS]` junto a cada tema, definición, ejercicio o anuncio relevante.\n\
- No inventes nada que no esté en el fragmento ni resumas en exceso: prioriza fidelidad técnica.{sections_hint}",
        base = profile.prompt.system.trim()
    );

    let title = if transcript.title.trim().is_empty() {
        "Sin título"
    } else {
        transcript.title.as_str()
    };

    let user = format!(
        "Sesión: {title} | Perfil: {} | Contexto: {}\n\
Bloque {chunk_index} de {total_chunks} de la transcripción:\n\n{chunk_text}",
        profile.name,
        transcript.context.as_deref().unwrap_or("Sin especificar")
    );

    SynthesisPrompt { system, user }
}

/// Prompt de fase REDUCE: consolida los extractos estructurados de todos los bloques
/// en 1..N notas finales de Obsidian con frontmatter, wikilinks y timestamps preservados.
pub fn build_reduce_synthesis_prompt(
    profile: &Profile,
    transcript: &Transcript,
    merged_extracts: &str,
    vault_context: &VaultContext,
) -> SynthesisPrompt {
    let system = build_system_instructions(profile, true);
    let user = build_user_payload(profile, transcript, merged_extracts, vault_context, true);
    SynthesisPrompt { system, user }
}

fn build_system_instructions(profile: &Profile, is_reduce_phase: bool) -> String {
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

    let reduce_rule = if is_reduce_phase {
        "\n- El material de entrada proviene de extractos secuenciales de una sesión larga: integra TODOS los bloques sin descartar el contenido intermedio, elimina duplicados producidos por el solapamiento entre bloques y mantén el orden lógico y los timestamps `[HH:MM:SS]`."
    } else {
        ""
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
- Conserva timestamps `[HH:MM:SS]` junto a cada subtema, definición importante, ejercicio o tarea para poder saltar al momento exacto en el audio original.\n\
- Cuando haya fórmulas o expresiones matemáticas, escríbelas en LaTeX válido (`$...$` o `$$...$$`).\n\
- Si el contenido amplía una nota ya existente listada en el catálogo del Vault, reutiliza EXACTAMENTE ese mismo 'filename' para que el sistema anexe el contenido nuevo a la nota existente.\n\
- Enlaza notas previas relevantes usando wikilinks [[nombre-de-nota]] cuando exista relación real.{reduce_rule}",
        base = profile.prompt.system.trim()
    )
}

fn build_user_payload(
    profile: &Profile,
    transcript: &Transcript,
    input_text: &str,
    vault_context: &VaultContext,
    is_reduce_phase: bool,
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

    let content_header = if is_reduce_phase {
        "Extractos estructurados por bloque de la sesión completa (consolídalos sin perder el contenido intermedio):"
    } else {
        "Transcripción:"
    };
    parts.push(format!("{content_header}\n{input_text}"));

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
            recording_id: None,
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
        assert!(prompt.system.contains("[HH:MM:SS]"));
        assert!(prompt.user.contains("Sistemas Distribuidos"));
        assert!(prompt.user.contains("consenso-raft"));
        assert!(prompt.user.contains("Elección de líder"));
    }

    #[test]
    fn builds_chunk_map_and_reduce_prompts_for_long_sessions() {
        let profile = sample_profile(true, 3);
        let transcript = sample_transcript(Some("Algebra Lineal"));

        let map_p = build_chunk_extraction_prompt(&profile, &transcript, "[00:25:00] Autovalores", 2, 4);
        assert!(map_p.system.contains("bloque 2 de 4"));
        assert!(map_p.system.contains("LaTeX"));
        assert!(map_p.user.contains("Algebra Lineal"));

        let red_p = build_reduce_synthesis_prompt(
            &profile,
            &transcript,
            "## Bloque 1\n...\n## Bloque 2\n...",
            &VaultContext::default(),
        );
        assert!(red_p.system.contains(NOTE_START_DELIMITER));
        assert!(red_p.system.contains("contenido intermedio"));
        assert!(red_p.user.contains("Extractos estructurados"));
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
