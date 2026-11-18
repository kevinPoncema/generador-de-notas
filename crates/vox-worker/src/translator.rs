use anyhow::Result;
use async_trait::async_trait;
use tracing::info;
use vox_core::domain::Translator;

/// Adaptador para traducción local (ej. NLLB-200 / MarianMT / servicio local).
pub struct LocalTranslator {
    model_name: String,
}

impl LocalTranslator {
    pub fn new(model_name: impl Into<String>) -> Self {
        Self {
            model_name: model_name.into(),
        }
    }

    pub fn provider_name(&self) -> &str {
        &self.model_name
    }
}

#[async_trait]
impl Translator for LocalTranslator {
    async fn translate(
        &self,
        text: &str,
        source_lang: &str,
        target_lang: &str,
    ) -> Result<String> {
        info!(
            provider = %self.model_name,
            source_lang,
            target_lang,
            chars = text.len(),
            "Ejecutando traducción local"
        );

        // TODO: Conectar backend local de traducción (ONNX Runtime / CTranslate2 / NLLB).
        Ok(format!(
            "[Traducido {source_lang}->{target_lang} por {}]\n{text}",
            self.model_name
        ))
    }
}
