use async_trait::async_trait;
use reqwest::{Client, StatusCode};
use serde_json::json;
use std::fmt;
use tracing::{info, warn};
use vox_core::domain::SynthesisResult;

use crate::prompt::SynthesisPrompt;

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
}

impl GeminiProvider {
    pub fn new(client: Client, api_key: String, model: String) -> Self {
        Self {
            client,
            api_key,
            model,
        }
    }
}

#[async_trait]
impl LlmProvider for GeminiProvider {
    fn name(&self) -> &str {
        "gemini"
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
            return Err(classify_http_error("Gemini", status, &body));
        }

        let json_body: serde_json::Value = response
            .json()
            .await
            .map_err(|err| LlmError::Retryable(format!("JSON inválido desde Gemini: {err}")))?;

        let markdown = json_body["candidates"][0]["content"]["parts"][0]["text"]
            .as_str()
            .ok_or_else(|| {
                LlmError::Fatal("Respuesta de Gemini sin contenido de texto".to_string())
            })?
            .to_string();

        let tokens_in = json_body["usageMetadata"]["promptTokenCount"]
            .as_i64()
            .unwrap_or(0);
        let tokens_out = json_body["usageMetadata"]["candidatesTokenCount"]
            .as_i64()
            .unwrap_or(0);

        Ok(SynthesisResult {
            provider: format!("gemini:{}", self.model),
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
}

impl OpenRouterProvider {
    pub fn new(client: Client, api_key: String, model: String) -> Self {
        Self {
            client,
            api_key,
            model,
        }
    }
}

#[async_trait]
impl LlmProvider for OpenRouterProvider {
    fn name(&self) -> &str {
        "openrouter"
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
            return Err(classify_http_error("OpenRouter", status, &body));
        }

        let json_body: serde_json::Value = response
            .json()
            .await
            .map_err(|err| LlmError::Retryable(format!("JSON inválido desde OpenRouter: {err}")))?;

        let markdown = json_body["choices"][0]["message"]["content"]
            .as_str()
            .ok_or_else(|| {
                LlmError::Fatal("Respuesta de OpenRouter sin contenido de texto".to_string())
            })?
            .to_string();

        let tokens_in = json_body["usage"]["prompt_tokens"].as_i64().unwrap_or(0);
        let tokens_out = json_body["usage"]["completion_tokens"].as_i64().unwrap_or(0);
        let cost_usd = json_body["usage"]["cost"].as_f64().unwrap_or(0.0);

        Ok(SynthesisResult {
            provider: format!("openrouter:{}", self.model),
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

        if let Some(key) = read_valid_env_key("GEMINI_API_KEY", "your_gemini_api_key") {
            let model = std::env::var("GEMINI_MODEL")
                .ok()
                .filter(|v| !v.trim().is_empty())
                .unwrap_or_else(|| "gemini-2.5-flash".to_string());
            providers.push(Box::new(GeminiProvider::new(client.clone(), key, model)));
        }

        if let Some(key) = read_valid_env_key("OPENROUTER_API_KEY", "your_openrouter_api_key") {
            let model = std::env::var("OPENROUTER_MODEL")
                .ok()
                .filter(|v| !v.trim().is_empty())
                .unwrap_or_else(|| "deepseek/deepseek-chat-v3-0324:free".to_string());
            providers.push(Box::new(OpenRouterProvider::new(client, key, model)));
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
                        "Fallo en proveedor LLM; intentando siguiente en cadena"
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
        fn ok(name: &'static str, markdown: &str) -> (Box<dyn LlmProvider>, Arc<Mutex<Vec<SynthesisPrompt>>>) {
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

        fn err(name: &'static str, err: LlmError) -> (Box<dyn LlmProvider>, Arc<Mutex<Vec<SynthesisPrompt>>>) {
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

    #[tokio::test]
    async fn falls_back_from_gemini_to_openrouter_with_identical_prompt() {
        let (gemini, gemini_prompts) =
            StubProvider::err("gemini", LlmError::Retryable("429 quota".to_string()));
        let (openrouter, or_prompts) = StubProvider::ok("openrouter", "# Nota generada");

        let chain = LlmChain::new(vec![gemini, openrouter]);
        let prompt = sample_prompt();
        let result = chain.synthesize(&prompt).await.unwrap();

        assert_eq!(result.provider, "openrouter");
        assert_eq!(gemini_prompts.lock().unwrap()[0], prompt);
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
}
