use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Parámetros de captura y segmentación de audio asociados a un perfil.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioConfig {
    #[serde(default = "default_silence_threshold")]
    pub silence_threshold_rms: f32,
    #[serde(default = "default_chunk_duration_secs")]
    pub chunk_duration_secs: u64,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            silence_threshold_rms: default_silence_threshold(),
            chunk_duration_secs: default_chunk_duration_secs(),
        }
    }
}

fn default_silence_threshold() -> f32 {
    0.01
}

fn default_chunk_duration_secs() -> u64 {
    30
}

/// Reglas y prompt de síntesis definidos por contexto.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptConfig {
    pub system: String,
    #[serde(default)]
    pub sections: Vec<String>,
}

/// Perfil de contexto cargado desde `profiles/<nombre>.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Profile {
    pub name: String,
    pub description: String,
    pub output_subdir: String,
    #[serde(default = "default_language")]
    pub default_language: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub audio: AudioConfig,
    pub prompt: PromptConfig,
}

fn default_language() -> String {
    "es".to_string()
}

impl Profile {
    /// Carga y parsea un archivo TOML de perfil desde disco.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let content = fs::read_to_string(path)
            .with_context(|| format!("No se pudo leer el archivo de perfil: {}", path.display()))?;
        toml::from_str(&content)
            .with_context(|| format!("Error parseando TOML del perfil: {}", path.display()))
    }

    /// Resuelve y carga `profiles/<profile_name>.toml`.
    pub fn load_by_name(profiles_dir: impl AsRef<Path>, profile_name: &str) -> Result<Self> {
        let mut path = PathBuf::from(profiles_dir.as_ref());
        path.push(format!("{profile_name}.toml"));
        Self::from_file(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn test_load_workspace_profiles() -> Result<()> {
        let profiles_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../profiles");

        for name in ["clase", "reunion", "charla"] {
            let profile = Profile::load_by_name(&profiles_dir, name)?;
            assert_eq!(profile.name, name);
            assert!(!profile.prompt.system.trim().is_empty());
        }
        Ok(())
    }
}
