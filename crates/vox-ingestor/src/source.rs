use anyhow::{bail, Result};
use std::fmt;
use std::str::FromStr;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureSource {
    System,
    App(String),
}

impl CaptureSource {
    pub fn label(&self) -> String {
        match self {
            CaptureSource::System => "system".to_string(),
            CaptureSource::App(name) => name.clone(),
        }
    }
}

impl fmt::Display for CaptureSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CaptureSource::System => f.write_str("system"),
            CaptureSource::App(name) => write!(f, "app:{name}"),
        }
    }
}

impl FromStr for CaptureSource {
    type Err = anyhow::Error;

    fn from_str(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            bail!("La fuente de audio no puede estar vacía");
        }

        if trimmed.eq_ignore_ascii_case("system") || trimmed.eq_ignore_ascii_case("all") {
            return Ok(CaptureSource::System);
        }

        let app_name = trimmed
            .strip_prefix("app:")
            .or_else(|| trimmed.strip_prefix("APP:"))
            .unwrap_or(trimmed)
            .trim();

        if app_name.is_empty() {
            bail!("Debes indicar el nombre de la aplicación después de 'app:'");
        }

        Ok(CaptureSource::App(app_name.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_system_and_all_variants() {
        assert_eq!(CaptureSource::from_str("system").unwrap(), CaptureSource::System);
        assert_eq!(CaptureSource::from_str("SYSTEM").unwrap(), CaptureSource::System);
        assert_eq!(CaptureSource::from_str("all").unwrap(), CaptureSource::System);
    }

    #[test]
    fn parses_app_variants_with_or_without_prefix() {
        assert_eq!(
            CaptureSource::from_str("app:chrome").unwrap(),
            CaptureSource::App("chrome".to_string())
        );
        assert_eq!(
            CaptureSource::from_str("zoom").unwrap(),
            CaptureSource::App("zoom".to_string())
        );
    }

    #[test]
    fn rejects_empty_or_malformed_sources() {
        assert!(CaptureSource::from_str("").is_err());
        assert!(CaptureSource::from_str("   ").is_err());
        assert!(CaptureSource::from_str("app:").is_err());
        assert!(CaptureSource::from_str("app:   ").is_err());
    }
}
