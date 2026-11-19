use std::fs;
use std::path::{Path, PathBuf};

pub fn list_available_profiles(profiles_dir: &Path) -> Vec<String> {
    let Ok(entries) = fs::read_dir(profiles_dir) else {
        return Vec::new();
    };

    let mut profiles: Vec<String> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("toml"))
        .filter_map(|p| p.file_stem().and_then(|s| s.to_str()).map(str::to_string))
        .collect();

    profiles.sort();
    profiles
}

pub fn list_available_models(models_dir: &Path) -> Vec<String> {
    let Ok(entries) = fs::read_dir(models_dir) else {
        return Vec::new();
    };

    let mut models: Vec<String> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("bin"))
        .map(|p| p.to_string_lossy().to_string())
        .collect();

    models.sort();
    models
}

pub fn resolve_sibling_binary(binary_name: &str) -> PathBuf {
    if let Ok(current) = std::env::current_exe() {
        if let Some(dir) = current.parent() {
            let candidate = dir.join(binary_name);
            if candidate.exists() {
                return candidate;
            }
        }
    }
    PathBuf::from(binary_name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn discovers_sorted_profiles_and_models_and_handles_missing_dirs() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("vox_ui_catalog_{nanos}"));
        let profiles = root.join("profiles");
        let models = root.join("models");
        fs::create_dir_all(&profiles).unwrap();
        fs::create_dir_all(&models).unwrap();

        fs::write(profiles.join("reunion.toml"), "").unwrap();
        fs::write(profiles.join("clase.toml"), "").unwrap();
        fs::write(profiles.join("notas.txt"), "").unwrap();
        fs::write(models.join("ggml-tiny.bin"), "").unwrap();
        fs::write(models.join("readme.md"), "").unwrap();

        assert_eq!(list_available_profiles(&profiles), vec!["clase", "reunion"]);
        assert_eq!(list_available_models(&models).len(), 1);
        assert!(list_available_profiles(&root.join("missing")).is_empty());

        fs::remove_dir_all(&root).unwrap();
    }
}
