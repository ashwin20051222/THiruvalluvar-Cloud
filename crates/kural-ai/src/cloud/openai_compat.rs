use super::wav_encode::encode_pcm16k_f32_to_wav;
use super::{ProviderCallError, STT_STRICT_PROMPT, classify_http_error, clean_transcript_text};
use base64::Engine as _;
use kural_core::Language;
use reqwest::StatusCode;
use serde_json::{Value, json};

/// Strip all `<think>...</think>` reasoning blocks (case-insensitive, multiline, including unclosed
/// trailing `<think>`) and trim surrounding whitespace.
#[must_use]
pub fn strip_think_tags(raw: &str) -> String {
    const OPEN_TAG: &str = "<think>";
    const CLOSE_TAG: &str = "</think>";

    let lower = raw.to_ascii_lowercase();
    let mut out = String::with_capacity(raw.len());
    let mut pos = 0usize;

    while let Some(rel_start) = lower[pos..].find(OPEN_TAG) {
        let start = pos + rel_start;
        out.push_str(&raw[pos..start]);

        let after_open = start + OPEN_TAG.len();
        if let Some(rel_end) = lower[after_open..].find(CLOSE_TAG) {
            pos = after_open + rel_end + CLOSE_TAG.len();
        } else {
            // Unclosed trailing <think> block: discard to end of string.
            return out.trim().to_string();
        }
    }

    out.push_str(&raw[pos..]);
    out.trim().to_string()
}

/// Parameters for a single OpenAI-compatible chat completions request.
pub(crate) struct ChatCompletionParams<'a> {
    pub provider_name: &'a str,
    pub api_base: &'a str,
    pub key: &'a str,
    pub model: &'a str,
    pub fallback_model: Option<&'a str>,
    pub system_prompt: &'a str,
    pub user_prompt: &'a str,
    pub add_openrouter_headers: bool,
}

/// Shared client for OpenAI-compatible chat/audio endpoints (NVIDIA NIM, OpenCode Zen, OpenRouter).
#[derive(Debug, Clone)]
pub(crate) struct OpenAiCompatClient {
    http: reqwest::Client,
}

impl OpenAiCompatClient {
    #[must_use]
    pub(crate) fn new(http: reqwest::Client) -> Self {
        Self { http }
    }

    pub(crate) async fn chat_completion(
        &self,
        params: ChatCompletionParams<'_>,
    ) -> Result<String, ProviderCallError> {
        let first_res = self.send_chat_once(&params, params.model).await;
        match first_res {
            Ok(text) => Ok(text),
            Err(err)
                if should_retry_fallback_model(&err)
                    && let Some(fb) = params.fallback_model
                    && !fb.trim().is_empty()
                    && fb.trim() != params.model.trim() =>
            {
                tracing::info!(
                    provider = params.provider_name,
                    primary_model = params.model,
                    fallback_model = fb,
                    "primary model unavailable; retrying with fallback model on same key"
                );
                self.send_chat_once(&params, fb.trim()).await
            }
            Err(err) => Err(err),
        }
    }

    async fn send_chat_once(
        &self,
        params: &ChatCompletionParams<'_>,
        model: &str,
    ) -> Result<String, ProviderCallError> {
        let url = format!("{}/chat/completions", params.api_base.trim_end_matches('/'));
        let payload = json!({
            "model": model,
            "messages": [
                { "role": "system", "content": params.system_prompt },
                { "role": "user", "content": params.user_prompt }
            ],
            "temperature": 0.2
        });

        let mut req = self
            .http
            .post(&url)
            .bearer_auth(params.key)
            .header(reqwest::header::CONTENT_TYPE, "application/json");
        if params.add_openrouter_headers {
            req = req
                .header("HTTP-Referer", "https://thiruvalluvar.ai")
                .header("X-Title", "Thiruvalluvar AI");
        }

        let resp = req
            .json(&payload)
            .send()
            .await
            .map_err(|err| ProviderCallError::Transient {
                status: err.status().map(|s| s.as_u16()),
                detail: format!("{} request failed: {err}", params.provider_name),
            })?;

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(classify_http_error(status, &body));
        }

        let parsed: Value =
            serde_json::from_str(&body).map_err(|err| ProviderCallError::Transient {
                status: Some(status.as_u16()),
                detail: format!("{} invalid JSON response: {err}", params.provider_name),
            })?;

        let raw_content = extract_choice_content(&parsed).ok_or_else(|| {
            ProviderCallError::Transient {
                status: Some(status.as_u16()),
                detail: format!(
                    "{} response missing choices[0].message.content",
                    params.provider_name
                ),
            }
        })?;

        let cleaned = strip_think_tags(&raw_content);
        if cleaned.is_empty() {
            return Err(ProviderCallError::Transient {
                status: Some(status.as_u16()),
                detail: format!(
                    "{} returned empty response after stripping reasoning tags",
                    params.provider_name
                ),
            });
        }
        Ok(cleaned)
    }

    pub(crate) async fn transcribe_audio_openrouter(
        &self,
        key: &str,
        model: &str,
        api_base: &str,
        pcm_16k: &[f32],
        _ui_lang: Language,
    ) -> Result<String, ProviderCallError> {
        if pcm_16k.is_empty() {
            return Ok(String::new());
        }
        let wav_bytes = encode_pcm16k_f32_to_wav(pcm_16k);
        let b64_wav = base64::engine::general_purpose::STANDARD.encode(&wav_bytes);
        let url = format!("{}/chat/completions", api_base.trim_end_matches('/'));

        let payload = json!({
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": STT_STRICT_PROMPT },
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": b64_wav,
                                "format": "wav"
                            }
                        }
                    ]
                }
            ],
            "temperature": 0.0
        });

        let resp = self
            .http
            .post(&url)
            .bearer_auth(key)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header("HTTP-Referer", "https://thiruvalluvar.ai")
            .header("X-Title", "Thiruvalluvar AI")
            .json(&payload)
            .send()
            .await
            .map_err(|err| ProviderCallError::Transient {
                status: err.status().map(|s| s.as_u16()),
                detail: format!("openrouter STT request failed: {err}"),
            })?;

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(classify_http_error(status, &body));
        }

        let parsed: Value =
            serde_json::from_str(&body).map_err(|err| ProviderCallError::Transient {
                status: Some(status.as_u16()),
                detail: format!("openrouter STT invalid JSON response: {err}"),
            })?;

        let raw = extract_choice_content(&parsed).unwrap_or_default();
        Ok(clean_transcript_text(&raw))
    }

    pub(crate) async fn transcribe_audio_nim(
        &self,
        key: &str,
        model: &str,
        api_base: &str,
        pcm_16k: &[f32],
        ui_lang: Language,
    ) -> Result<String, ProviderCallError> {
        if pcm_16k.is_empty() {
            return Ok(String::new());
        }
        let wav_bytes = encode_pcm16k_f32_to_wav(pcm_16k);
        let b64_wav = base64::engine::general_purpose::STANDARD.encode(&wav_bytes);
        let url = format!("{}/chat/completions", api_base.trim_end_matches('/'));

        let system_prompt = "You are a strict bilingual Tamil and English speech-to-text transcriber for a Thirukkural app. Output ONLY the exact spoken transcript with zero commentary. Normalize spoken Kural numbers cleanly as digits (e.g. குறள் 128 or Kural 128).";
        let user_prompt = match ui_lang {
            Language::Tamil => {
                "Transcribe the spoken Tamil or English voice input verbatim. Write Tamil speech strictly in Tamil Unicode script (தமிழ்), not English phonetics, and normalize spoken Kural numbers as digits (e.g. குறள் 128). Output ONLY the transcript."
            }
            Language::English => STT_STRICT_PROMPT,
        };

        let payload = json!({
            "model": model,
            "messages": [
                { "role": "system", "content": system_prompt },
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": user_prompt },
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": b64_wav,
                                "format": "wav"
                            }
                        }
                    ]
                }
            ],
            "chat_template_kwargs": { "enable_thinking": false },
            "temperature": 0.0,
            "max_tokens": 160
        });

        let resp = self
            .http
            .post(&url)
            .bearer_auth(key)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .json(&payload)
            .send()
            .await
            .map_err(|err| ProviderCallError::Transient {
                status: err.status().map(|s| s.as_u16()),
                detail: format!("nvidia_nim STT request failed: {err}"),
            })?;

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(classify_http_error(status, &body));
        }

        let parsed: Value =
            serde_json::from_str(&body).map_err(|err| ProviderCallError::Transient {
                status: Some(status.as_u16()),
                detail: format!("nvidia_nim STT invalid JSON response: {err}"),
            })?;

        let raw = extract_choice_content(&parsed).unwrap_or_default();
        Ok(clean_transcript_text(&raw))
    }
}

fn should_retry_fallback_model(err: &ProviderCallError) -> bool {
    match err {
        ProviderCallError::ModelNotFound { .. } => true,
        ProviderCallError::BadRequest { detail, .. } => {
            let lower = detail.to_ascii_lowercase();
            lower.contains("model")
                && (lower.contains("not found")
                    || lower.contains("does not exist")
                    || lower.contains("unknown")
                    || lower.contains("invalid")
                    || lower.contains("unavailable"))
        }
        ProviderCallError::Transient {
            status: Some(code),
            detail,
        } if *code == StatusCode::NOT_FOUND.as_u16() => {
            let _ = detail;
            true
        }
        _ => false,
    }
}

fn extract_choice_content(parsed: &Value) -> Option<String> {
    let content = parsed
        .get("choices")?
        .as_array()?
        .first()?
        .get("message")?
        .get("content")?;

    if let Some(s) = content.as_str() {
        return Some(s.to_string());
    }
    if let Some(parts) = content.as_array() {
        let mut out = String::new();
        for part in parts {
            if let Some(text) = part.get("text").and_then(Value::as_str) {
                if !out.is_empty() && !text.is_empty() {
                    out.push('\n');
                }
                out.push_str(text);
            }
        }
        if !out.is_empty() {
            return Some(out);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_think_tags_handles_case_multiline_multiple_and_unclosed() {
        assert_eq!(
            strip_think_tags("<think>\nstep 1\nstep 2\n</think>\nFinal answer."),
            "Final answer."
        );
        assert_eq!(
            strip_think_tags("Start <THINK>inner</Think> middle <think>two</think> end"),
            "Start  middle  end"
        );
        assert_eq!(
            strip_think_tags("Grounded reply <think>unfinished thoughts..."),
            "Grounded reply"
        );
        assert_eq!(
            strip_think_tags("<think>சிந்தனை</think>குறள் 1: அகர முதல"),
            "குறள் 1: அகர முதல"
        );
        assert_eq!(strip_think_tags("<think>only thought</think>"), "");
    }
}

