use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde_json::json;
use tracing::{info, warn};
use vox_core::domain::{SynthesisRequest, SynthesisResult, Synthesizer};

/// Cadena de proveedores LLM: intenta primero Gemini (tier gratis) y cae a DeepSeek (fallback).
pub struct LlmChain {
    client: Client,
    gemini_api_key: Option<String>,
    deepseek_api_key: Option<String>,
    gemini_model: String,
    deepseek_model: String,
}

impl LlmChain {
    pub fn from_env() -> Self {
        let gemini_api_key = std::env::var("GEMINI_API_KEY")
            .ok()
            .filter(|v| !v.trim().is_empty() && !v.contains("your_gemini_api_key"));
        let deepseek_api_key = std::env::var("DEEPSEEK_API_KEY")
            .ok()
            .filter(|v| !v.trim().is_empty() && !v.contains("your_deepseek_api_key"));

        Self {
            client: Client::new(),
            gemini_api_key,
            deepseek_api_key,
            gemini_model: "gemini-2.5-flash".to_string(),
            deepseek_model: "deepseek-chat".to_string(),
        }
    }

    fn build_user_prompt(request: &SynthesisRequest) -> String {
        let sections = if request.profile.prompt.sections.is_empty() {
            String::new()
        } else {
            format!(
                "\nSecciones sugeridas:\n- {}\n",
                request.profile.prompt.sections.join("\n- ")
            )
        };

        let context = if request.related_notes.is_empty() {
            String::new()
        } else {
            format!(
                "\nNotas previas relevantes del Vault (para enlazar con [[Nombre]]):\n{}\n",
                request.related_notes.join("\n---\n")
            )
        };

        format!(
            "{sections}{context}\nTranscripción:\n{}",
            request.transcript
        )
    }

    async fn call_gemini(&self, api_key: &str, request: &SynthesisRequest) -> Result<SynthesisResult> {
        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent?key={}",
            self.gemini_model, api_key
        );

        let payload = json!({
            "system_instruction": {
                "parts": [{ "text": request.profile.prompt.system }]
            },
            "contents": [{
                "role": "user",
                "parts": [{ "text": Self::build_user_prompt(request) }]
            }]
        });

        let response = self
            .client
            .post(url)
            .json(&payload)
            .send()
            .await
            .context("Error de red llamando a Gemini")?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(anyhow!("Gemini respondió con HTTP {status}: {body}"));
        }

        let json_body: serde_json::Value = response.json().await?;
        let markdown = json_body["candidates"][0]["content"]["parts"][0]["text"]
            .as_str()
            .ok_or_else(|| anyhow!("Respuesta de Gemini sin contenido de texto"))?
            .to_string();

        let tokens_in = json_body["usageMetadata"]["promptTokenCount"]
            .as_i64()
            .unwrap_or(0);
        let tokens_out = json_body["usageMetadata"]["candidatesTokenCount"]
            .as_i64()
            .unwrap_or(0);

        Ok(SynthesisResult {
            provider: "gemini".to_string(),
            markdown,
            tokens_in,
            tokens_out,
            cost_usd: 0.0,
        })
    }

    async fn call_deepseek(
        &self,
        api_key: &str,
        request: &SynthesisRequest,
    ) -> Result<SynthesisResult> {
        let payload = json!({
            "model": self.deepseek_model,
            "messages": [
                { "role": "system", "content": request.profile.prompt.system },
                { "role": "user", "content": Self::build_user_prompt(request) }
            ]
        });

        let response = self
            .client
            .post("https://api.deepseek.com/chat/completions")
            .bearer_auth(api_key)
            .json(&payload)
            .send()
            .await
            .context("Error de red llamando a DeepSeek")?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(anyhow!("DeepSeek respondió con HTTP {status}: {body}"));
        }

        let json_body: serde_json::Value = response.json().await?;
        let markdown = json_body["choices"][0]["message"]["content"]
            .as_str()
            .ok_or_else(|| anyhow!("Respuesta de DeepSeek sin contenido de texto"))?
            .to_string();

        let tokens_in = json_body["usage"]["prompt_tokens"].as_i64().unwrap_or(0);
        let tokens_out = json_body["usage"]["completion_tokens"]
            .as_i64()
            .unwrap_or(0);

        Ok(SynthesisResult {
            provider: "deepseek".to_string(),
            markdown,
            tokens_in,
            tokens_out,
            cost_usd: 0.0,
        })
    }
}

#[async_trait]
impl Synthesizer for LlmChain {
    async fn synthesize(&self, request: &SynthesisRequest) -> Result<SynthesisResult> {
        if let Some(ref key) = self.gemini_api_key {
            match self.call_gemini(key, request).await {
                Ok(res) => {
                    info!(provider = "gemini", "Síntesis completada");
                    return Ok(res);
                }
                Err(err) => {
                    warn!(error = %err, "Fallo en Gemini; intentando fallback a DeepSeek");
                }
            }
        }

        if let Some(ref key) = self.deepseek_api_key {
            let res = self.call_deepseek(key, request).await?;
            info!(provider = "deepseek", "Síntesis completada vía fallback");
            return Ok(res);
        }

        Err(anyhow!(
            "No hay API keys válidas configuradas (GEMINI_API_KEY ni DEEPSEEK_API_KEY)"
        ))
    }
}
