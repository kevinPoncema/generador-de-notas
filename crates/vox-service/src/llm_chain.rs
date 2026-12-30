use async_trait::async_trait;
use reqwest::{Client, StatusCode};
use serde_json::json;
use std::fmt;
use tracing::{info, warn};
use vox_core::domain::SynthesisResult;

use crate::prompt::SynthesisPrompt;

const DEFAULT_GEMINI_MODELS: &[&str] = &[
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
];
const DEFAULT_OPENROUTER_MODELS: &[&str] = &["deepseek/deepseek-v3.2"];
const DEFAULT_PROVIDER_ORDER: &[&str] = &["gemini", "openrouter"];

#[derive(Debug, Clone)]
pub enum LlmError {
    Retryable(String),
    Fatal(String),
}

impl LlmError {
    pub fn is_retryable(&self) -> bool {
        matches!(self, LlmError::Retryable(_))
    }
}

impl fmt::Display for LlmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LlmError::Retryable(msg) | LlmError::Fatal(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for LlmError {}

#[async_trait]
pub trait LlmProvider: Send + Sync {
    fn name(&self) -> &str;
    async fn generate(&self, prompt: &SynthesisPrompt) -> Result<SynthesisResult, LlmError>;
}

pub struct GeminiProvider {
    client: Client,
    api_key: String,
    model: String,
    label: String,
}

impl GeminiProvider {
    pub fn new(client: Client, api_key: String, model: String) -> Self {
        let label = format!("gemini:{model}");
        Self {
            client,
            api_key,
            model,
            label,
        }
    }
}

#[async_trait]
impl LlmProvider for GeminiProvider {
    fn name(&self) -> &str {
        &self.label
    }

    async fn generate(&self, prompt: &SynthesisPrompt) -> Result<SynthesisResult, LlmError> {
        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent?key={}",
            self.model, self.api_key
        );

        let payload = json!({
            "system_instruction": {
                "parts": [{ "text": prompt.system }]
            },
            "contents": [{
                "role": "user",
                "parts": [{ "text": prompt.user }]
            }]
        });

        let response = self
            .client
            .post(url)
            .json(&payload)
            .send()
            .await
            .map_err(|err| LlmError::Retryable(format!("Error de red llamando a Gemini: {err}")))?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(classify_http_error(&self.label, status, &body));
        }

        let json_body: serde_json::Value = response
            .json()
            .await
            .map_err(|err| LlmError::Retryable(format!("JSON inválido desde Gemini: {err}")))?;

        let markdown = json_body["candidates"][0]["content"]["parts"][0]["text"]
            .as_str()
            .ok_or_else(|| {
                LlmError::Fatal(format!("Respuesta de {} sin contenido de texto", self.label))
            })?
            .to_string();

        let tokens_in = json_body["usageMetadata"]["promptTokenCount"]
            .as_i64()
            .unwrap_or(0);
        let tokens_out = json_body["usageMetadata"]["candidatesTokenCount"]
            .as_i64()
            .unwrap_or(0);

        Ok(SynthesisResult {
            provider: self.label.clone(),
            markdown,
            tokens_in,
            tokens_out,
            cost_usd: 0.0,
        })
    }
}

pub struct OpenRouterProvider {
    client: Client,
    api_key: String,
    model: String,
    label: String,
}

impl OpenRouterProvider {
    pub fn new(client: Client, api_key: String, model: String) -> Self {
        let label = format!("openrouter:{model}");
        Self {
            client,
            api_key,
            model,
            label,
        }
    }
}

#[async_trait]
impl LlmProvider for OpenRouterProvider {
    fn name(&self) -> &str {
        &self.label
    }

    async fn generate(&self, prompt: &SynthesisPrompt) -> Result<SynthesisResult, LlmError> {
        let payload = json!({
            "model": self.model,
            "messages": [
                { "role": "system", "content": prompt.system },
                { "role": "user", "content": prompt.user }
            ]
        });

        let response = self
            .client
            .post("https://openrouter.ai/api/v1/chat/completions")
            .bearer_auth(&self.api_key)
            .header("HTTP-Referer", "https://github.com/vox-pipe")
            .header("X-Title", "vox-pipe")
            .json(&payload)
            .send()
            .await
            .map_err(|err| {
                LlmError::Retryable(format!("Error de red llamando a OpenRouter: {err}"))
            })?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(classify_http_error(&self.label, status, &body));
        }

        let json_body: serde_json::Value = response
            .json()
            .await
            .map_err(|err| LlmError::Retryable(format!("JSON inválido desde OpenRouter: {err}")))?;

        let markdown = json_body["choices"][0]["message"]["content"]
            .as_str()
            .ok_or_else(|| {
                LlmError::Fatal(format!("Respuesta de {} sin contenido de texto", self.label))
            })?
            .to_string();

        let tokens_in = json_body["usage"]["prompt_tokens"].as_i64().unwrap_or(0);
        let tokens_out = json_body["usage"]["completion_tokens"].as_i64().unwrap_or(0);
        let cost_usd = json_body["usage"]["cost"].as_f64().unwrap_or(0.0);

        Ok(SynthesisResult {
            provider: self.label.clone(),
            markdown,
            tokens_in,
            tokens_out,
            cost_usd,
        })
    }
}

#[async_trait]
pub trait LlmSynthesizer: Send + Sync {
    async fn synthesize(&self, prompt: &SynthesisPrompt) -> Result<SynthesisResult, LlmError>;
}

pub struct LlmChain {
    providers: Vec<Box<dyn LlmProvider>>,
}

impl LlmChain {
    #[cfg(test)]
    pub fn new(providers: Vec<Box<dyn LlmProvider>>) -> Self {
        Self { providers }
    }

    pub fn from_env() -> Self {
        let client = Client::new();
        let mut providers: Vec<Box<dyn LlmProvider>> = Vec::new();
        let order = parse_provider_order(std::env::var("LLM_PROVIDER_ORDER").ok().as_deref());

        for kind in order {
            match kind.as_str() {
                "gemini" => {
                    if let Some(key) = read_valid_env_key("GEMINI_API_KEY", "your_gemini_api_key") {
                        let raw_models = read_first_env(&["GEMINI_MODELS", "GEMINI_MODEL"]);
                        for model in parse_model_list(raw_models.as_deref(), DEFAULT_GEMINI_MODELS) {
                            providers.push(Box::new(GeminiProvider::new(
                                client.clone(),
                                key.clone(),
                                model,
                            )));
                        }
                    }
                }
                "openrouter" => {
                    if let Some(key) =
                        read_valid_env_key("OPENROUTER_API_KEY", "your_openrouter_api_key")
                    {
                        let raw_models = read_first_env(&["OPENROUTER_MODELS", "OPENROUTER_MODEL"]);
                        for model in
                            parse_model_list(raw_models.as_deref(), DEFAULT_OPENROUTER_MODELS)
                        {
                            providers.push(Box::new(OpenRouterProvider::new(
                                client.clone(),
                                key.clone(),
                                model,
                            )));
                        }
                    }
                }
                other => {
                    warn!(
                        provider = other,
                        "Proveedor desconocido en LLM_PROVIDER_ORDER (usa 'gemini' y/o 'openrouter')"
                    );
                }
            }
        }

        Self { providers }
    }
}

#[async_trait]
impl LlmSynthesizer for LlmChain {
    async fn synthesize(&self, prompt: &SynthesisPrompt) -> Result<SynthesisResult, LlmError> {
        if self.providers.is_empty() {
            return Err(LlmError::Fatal(
                "No hay API keys válidas configuradas (GEMINI_API_KEY ni OPENROUTER_API_KEY)"
                    .to_string(),
            ));
        }

        let mut errors = Vec::new();
        let mut any_retryable = false;

        for provider in &self.providers {
            match provider.generate(prompt).await {
                Ok(result) => {
                    info!(provider = %result.provider, "Síntesis completada");
                    return Ok(result);
                }
                Err(err) => {
                    any_retryable |= err.is_retryable();
                    warn!(
                        provider = provider.name(),
                        error = %err,
                        "Fallo en proveedor LLM; degradando al siguiente modelo en cadena"
                    );
                    errors.push(format!("{}: {}", provider.name(), err));
                }
            }
        }

        let summary = errors.join(" | ");
        if any_retryable {
            Err(LlmError::Retryable(summary))
        } else {
            Err(LlmError::Fatal(summary))
        }
    }
}

pub fn parse_provider_order(raw: Option<&str>) -> Vec<String> {
    let mut order = Vec::new();
    if let Some(text) = raw {
        for item in text.split(',') {
            let normalized = item.trim().to_ascii_lowercase();
            if (normalized == "gemini" || normalized == "openrouter")
                && !order.iter().any(|existing| existing == &normalized)
            {
                order.push(normalized);
            }
        }
    }
    if order.is_empty() {
        DEFAULT_PROVIDER_ORDER
            .iter()
            .map(|s| (*s).to_string())
            .collect()
    } else {
        order
    }
}

pub fn parse_model_list(raw: Option<&str>, defaults: &[&str]) -> Vec<String> {
    let mut parsed = Vec::new();
    if let Some(text) = raw {
        for item in text.split(',') {
            let model = item.trim();
            if !model.is_empty() && !parsed.iter().any(|existing| existing == model) {
                parsed.push(model.to_string());
            }
        }
    }

    if parsed.is_empty() {
        defaults.iter().map(|s| (*s).to_string()).collect()
    } else {
        parsed
    }
}

fn read_first_env(names: &[&str]) -> Option<String> {
    names
        .iter()
        .find_map(|name| std::env::var(name).ok().filter(|v| !v.trim().is_empty()))
}

fn read_valid_env_key(var_name: &str, placeholder: &str) -> Option<String> {
    std::env::var(var_name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty() && !v.contains(placeholder))
}

fn classify_http_error(provider: &str, status: StatusCode, body: &str) -> LlmError {
    let message = format!("{provider} respondió HTTP {status}: {body}");
    if status == StatusCode::TOO_MANY_REQUESTS
        || status == StatusCode::REQUEST_TIMEOUT
        || status.is_server_error()
    {
        LlmError::Retryable(message)
    } else {
        LlmError::Fatal(message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    struct StubProvider {
        name: &'static str,
        outcome: Result<SynthesisResult, LlmError>,
        captured_prompts: Arc<Mutex<Vec<SynthesisPrompt>>>,
    }

    impl StubProvider {
        fn ok(
            name: &'static str,
            markdown: &str,
        ) -> (Box<dyn LlmProvider>, Arc<Mutex<Vec<SynthesisPrompt>>>) {
            let captured = Arc::new(Mutex::new(Vec::new()));
            let provider = Self {
                name,
                outcome: Ok(SynthesisResult {
                    provider: name.to_string(),
                    markdown: markdown.to_string(),
                    tokens_in: 100,
                    tokens_out: 50,
                    cost_usd: 0.0,
                }),
                captured_prompts: Arc::clone(&captured),
            };
            (Box::new(provider), captured)
        }

        fn err(
            name: &'static str,
            err: LlmError,
        ) -> (Box<dyn LlmProvider>, Arc<Mutex<Vec<SynthesisPrompt>>>) {
            let captured = Arc::new(Mutex::new(Vec::new()));
            let provider = Self {
                name,
                outcome: Err(err),
                captured_prompts: Arc::clone(&captured),
            };
            (Box::new(provider), captured)
        }
    }

    #[async_trait]
    impl LlmProvider for StubProvider {
        fn name(&self) -> &str {
            self.name
        }

        async fn generate(&self, prompt: &SynthesisPrompt) -> Result<SynthesisResult, LlmError> {
            self.captured_prompts.lock().unwrap().push(prompt.clone());
            self.outcome.clone()
        }
    }

    fn sample_prompt() -> SynthesisPrompt {
        SynthesisPrompt {
            system: "Sistema compartido".to_string(),
            user: "Usuario compartido".to_string(),
        }
    }

    #[test]
    fn parses_comma_separated_model_lists_trimming_spaces_and_deduplicating() {
        let models = parse_model_list(
            Some(" gemini-3.8-flash , gemini-3.6-flash, gemini-3.5-flash-lite , gemini-3.6-flash "),
            DEFAULT_GEMINI_MODELS,
        );
        assert_eq!(
            models,
            vec![
                "gemini-3.8-flash",
                "gemini-3.6-flash",
                "gemini-3.5-flash-lite"
            ]
        );
    }

    #[test]
    fn falls_back_to_default_model_list_when_env_is_missing_or_empty() {
        assert_eq!(
            parse_model_list(None, DEFAULT_GEMINI_MODELS),
            vec![
                "gemini-3.8-flash",
                "gemini-3.6-flash",
                "gemini-3.5-flash-lite"
            ]
        );
        assert_eq!(
            parse_model_list(Some(" ,  , "), DEFAULT_GEMINI_MODELS),
            vec![
                "gemini-3.8-flash",
                "gemini-3.6-flash",
                "gemini-3.5-flash-lite"
            ]
        );
    }

    #[tokio::test]
    async fn degrades_progressively_across_gemini_models_without_calling_openrouter() {
        let (g1, g1_prompts) =
            StubProvider::err("gemini:gemini-3.8-flash", LlmError::Retryable("503".to_string()));
        let (g2, g2_prompts) =
            StubProvider::err("gemini:gemini-3.6-flash", LlmError::Retryable("429".to_string()));
        let (g3, g3_prompts) = StubProvider::ok("gemini:gemini-3.5-flash-lite", "# Nota Gemini");
        let (or, or_prompts) = StubProvider::ok("openrouter:deepseek/deepseek-v3.2", "# Nota OR");

        let chain = LlmChain::new(vec![g1, g2, g3, or]);
        let prompt = sample_prompt();
        let result = chain.synthesize(&prompt).await.unwrap();

        assert_eq!(result.provider, "gemini:gemini-3.5-flash-lite");
        assert_eq!(g1_prompts.lock().unwrap().len(), 1);
        assert_eq!(g2_prompts.lock().unwrap().len(), 1);
        assert_eq!(g3_prompts.lock().unwrap()[0], prompt);
        assert!(or_prompts.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn falls_back_to_openrouter_after_all_gemini_models_fail_with_identical_prompt() {
        let (g1, g1_prompts) =
            StubProvider::err("gemini:gemini-3.8-flash", LlmError::Retryable("503".to_string()));
        let (g2, g2_prompts) =
            StubProvider::err("gemini:gemini-3.6-flash", LlmError::Retryable("503".to_string()));
        let (g3, g3_prompts) = StubProvider::err(
            "gemini:gemini-3.5-flash-lite",
            LlmError::Retryable("429".to_string()),
        );
        let (openrouter, or_prompts) =
            StubProvider::ok("openrouter:deepseek/deepseek-v3.2", "# Nota generada");

        let chain = LlmChain::new(vec![g1, g2, g3, openrouter]);
        let prompt = sample_prompt();
        let result = chain.synthesize(&prompt).await.unwrap();

        assert_eq!(result.provider, "openrouter:deepseek/deepseek-v3.2");
        assert_eq!(g1_prompts.lock().unwrap()[0], prompt);
        assert_eq!(g2_prompts.lock().unwrap()[0], prompt);
        assert_eq!(g3_prompts.lock().unwrap()[0], prompt);
        assert_eq!(or_prompts.lock().unwrap()[0], prompt);
    }

    #[tokio::test]
    async fn returns_fatal_when_no_providers_configured() {
        let chain = LlmChain::new(vec![]);
        let err = chain.synthesize(&sample_prompt()).await.unwrap_err();
        assert!(!err.is_retryable());
        assert!(err.to_string().contains("OPENROUTER_API_KEY"));
    }

    #[tokio::test]
    async fn preserves_retryable_classification_when_all_providers_fail() {
        let (gemini, _) = StubProvider::err("gemini", LlmError::Retryable("429".to_string()));
        let (openrouter, _) = StubProvider::err("openrouter", LlmError::Fatal("401".to_string()));

        let chain = LlmChain::new(vec![gemini, openrouter]);
        let err = chain.synthesize(&sample_prompt()).await.unwrap_err();
        assert!(err.is_retryable());
    }

    #[test]
    fn parses_provider_order_allowing_openrouter_first() {
        assert_eq!(
            parse_provider_order(None),
            vec!["gemini".to_string(), "openrouter".to_string()]
        );
        assert_eq!(
            parse_provider_order(Some("openrouter, gemini")),
            vec!["openrouter".to_string(), "gemini".to_string()]
        );
        assert_eq!(
            parse_provider_order(Some("openrouter")),
            vec!["openrouter".to_string()]
        );
        assert_eq!(
            parse_provider_order(Some("unknown")),
            vec!["gemini".to_string(), "openrouter".to_string()]
        );
    }
}
