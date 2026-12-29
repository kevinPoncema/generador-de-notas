/// Configuración para dividir transcripciones largas (ej. clases de 2 horas)
/// antes de enviarlas al LLM y evitar pérdida de detalle en la parte intermedia.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkingConfig {
    /// Umbral mínimo de palabras para activar el flujo Map-Reduce (por debajo se envía en 1 llamada).
    pub word_threshold: usize,
    /// Tamaño objetivo de cada bloque en palabras (~2,500–3,000 palabras ≈ 20–25 min de clase).
    pub target_chunk_words: usize,
    /// Solapamiento entre bloques consecutivos en palabras para no cortar explicaciones a la mitad.
    pub overlap_words: usize,
}

impl Default for ChunkingConfig {
    fn default() -> Self {
        Self {
            word_threshold: 4_500,
            target_chunk_words: 2_800,
            overlap_words: 150,
        }
    }
}

impl ChunkingConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(raw) = std::env::var("VOX_CHUNK_WORD_THRESHOLD") {
            if let Ok(v) = raw.trim().parse::<usize>() {
                if v >= 500 {
                    cfg.word_threshold = v;
                }
            }
        }
        if let Ok(raw) = std::env::var("VOX_CHUNK_TARGET_WORDS") {
            if let Ok(v) = raw.trim().parse::<usize>() {
                if v >= 300 {
                    cfg.target_chunk_words = v;
                }
            }
        }
        cfg
    }
}

/// Divide una transcripción larga en bloques respetando límites de línea (sin cortar timestamps)
/// con un pequeño solapamiento al final de cada bloque.
///
/// Si el texto está por debajo de `word_threshold`, devuelve un único bloque sin modificar.
pub fn split_transcript_for_map_reduce(text: &str, config: ChunkingConfig) -> Vec<String> {
    let total_words = count_words(text);
    if total_words <= config.word_threshold || config.target_chunk_words == 0 {
        return vec![text.to_string()];
    }

    let lines: Vec<&str> = text.lines().collect();
    if lines.len() <= 1 {
        return split_by_words(text, config.target_chunk_words, config.overlap_words);
    }

    let target = config.target_chunk_words.max(1);
    let overlap = config.overlap_words.min(target / 2);

    let mut chunks = Vec::new();
    let mut start = 0usize;

    while start < lines.len() {
        let mut end = start;
        let mut words = 0usize;

        while end < lines.len() {
            let line_words = count_words(lines[end]);
            if end > start && words + line_words > target {
                break;
            }
            words += line_words;
            end += 1;
        }

        let chunk = lines[start..end].join("\n");
        if !chunk.trim().is_empty() {
            chunks.push(chunk);
        }

        if end >= lines.len() {
            break;
        }

        // Retroceder unas pocas líneas para generar solapamiento sin caer en bucle infinito.
        let mut next_start = end;
        let mut overlap_acc = 0usize;
        while next_start > start + 1 && overlap_acc < overlap {
            next_start -= 1;
            overlap_acc += count_words(lines[next_start]);
        }
        start = next_start;
    }

    if chunks.is_empty() {
        vec![text.to_string()]
    } else {
        chunks
    }
}

fn split_by_words(text: &str, target: usize, overlap: usize) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return vec![text.to_string()];
    }
    let step = target.saturating_sub(overlap.min(target / 2)).max(1);
    let mut chunks = Vec::new();
    let mut idx = 0usize;
    while idx < words.len() {
        let end = (idx + target).min(words.len());
        chunks.push(words[idx..end].join(" "));
        if end >= words.len() {
            break;
        }
        idx += step;
    }
    chunks
}

pub fn count_words(text: &str) -> usize {
    text.split_whitespace().count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_short_transcript_as_single_chunk() {
        let text = "[00:00:00] Hola clase\n[00:00:10] Tema corto";
        let chunks = split_transcript_for_map_reduce(text, ChunkingConfig::default());
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0], text);
    }

    #[test]
    fn splits_long_transcript_on_line_boundaries_with_overlap() {
        let mut lines = Vec::new();
        for i in 0..60 {
            lines.push(format!(
                "[00:{:02}:00] Explicación detallada del tema número {i} con diez palabras aquí.",
                i % 60
            ));
        }
        let text = lines.join("\n");
        let cfg = ChunkingConfig {
            word_threshold: 100,
            target_chunk_words: 150,
            overlap_words: 25,
        };

        let chunks = split_transcript_for_map_reduce(&text, cfg);
        assert!(chunks.len() >= 3);
        // Cada línea debe empezar intacta con su timestamp '['
        for chunk in &chunks {
            for line in chunk.lines() {
                assert!(line.starts_with('['));
            }
        }
        // Verificar que existe solapamiento entre el bloque 0 y el bloque 1
        let last_line_c0 = chunks[0].lines().last().unwrap();
        assert!(chunks[1].contains(last_line_c0));
    }
}
