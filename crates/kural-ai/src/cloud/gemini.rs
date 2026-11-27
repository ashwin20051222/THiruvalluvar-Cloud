use super::key_pool::mask_key;
use super::openai_compat::strip_think_tags;
use super::wav_encode::{decode_gemini_audio_b64, encode_pcm16k_f32_to_wav};
use super::{ProviderCallError, STT_STRICT_PROMPT, classify_http_error, clean_transcript_text};
use base64::Engine as _;
use kural_core::{AgeGroup, CloudConfig, Language, normalize_nfc_trimmed, sanitize_api_key};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const GEMINI_FALLBACK_TTS_MODEL: &str = "gemini-2.5-flash-tts";

fn sanitize_gemini_key(raw: &str) -> &str {
    sanitize_api_key(raw)
}

/// Client for Google Gemini (`AI Studio` & `Vertex Express` `AQ.` keys) supporting reasoning, STT, and TTS.
#[derive(Debug, Clone)]
pub(crate) struct GeminiClient {
    http: reqwest::Client,
    api_base: String,
    vertex_api_base: String,
    stt_model: String,
    reasoning_model: String,
    tts_model: String,
    cached_bases: Arc<Mutex<HashMap<String, String>>>,
}

impl GeminiClient {
    #[must_use]
    pub(crate) fn new(http: reqwest::Client, cfg: &CloudConfig) -> Self {
        Self {
            http,
            api_base: cfg.gemini_api_base.clone(),
            vertex_api_base: cfg.gemini_vertex_api_base.clone(),
            stt_model: cfg.gemini_stt_model.clone(),
            reasoning_model: cfg.gemini_reasoning_model.clone(),
            tts_model: cfg.gemini_tts_model.clone(),
            cached_bases: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub(crate) fn clear_cached_bases(&self) {
        self.cached_bases
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
    }

    pub(crate) async fn transcribe_audio(
        &self,
        key: &str,
        pcm_16k: &[f32],
        _ui_lang: Language,
    ) -> Result<String, ProviderCallError> {
        if pcm_16k.is_empty() {
            return Ok(String::new());
        }

        let wav_bytes = encode_pcm16k_f32_to_wav(pcm_16k);
        let b64_wav = base64::engine::general_purpose::STANDARD.encode(&wav_bytes);
        let payload = json!({
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        { "text": STT_STRICT_PROMPT },
                        {
                            "inlineData": {
                                "mimeType": "audio/wav",
                                "data": b64_wav
                            }
                        }
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.0
            }
        });

        let parsed = self
            .post_generate_content(key, &self.stt_model, &payload)
            .await?;
        let raw_text = extract_gemini_text(&parsed);
        Ok(clean_transcript_text(&raw_text))
    }

    pub(crate) async fn synthesize_speech(
        &self,
        key: &str,
        text: &str,
        _lang: Language,
        age: AgeGroup,
        _speed: f32,
    ) -> Result<(Vec<i16>, u32), ProviderCallError> {
        let clean_text = normalize_nfc_trimmed(text);
        if clean_text.is_empty() {
            return Err(ProviderCallError::BadRequest {
                status: 400,
                detail: "cannot synthesize empty TTS text".to_string(),
            });
        }

        let voice_name = match age {
            AgeGroup::Kids => "Aoede",
            AgeGroup::Youth => "Puck",
            AgeGroup::Adult => "Kore",
        };

        let payload = json!({
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        { "text": clean_text }
                    ]
                }
            ],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {
                            "voiceName": voice_name
                        }
                    }
                }
            }
        });

        let parsed = match self
            .post_generate_content(key, &self.tts_model, &payload)
            .await
        {
            Ok(v) => v,
            Err(ProviderCallError::ModelNotFound { .. })
                if self.tts_model.trim() != GEMINI_FALLBACK_TTS_MODEL =>
            {
                tracing::info!(
                    primary_model = %self.tts_model,
                    fallback_model = GEMINI_FALLBACK_TTS_MODEL,
                    "primary Gemini TTS model returned 404; trying fallback TTS model"
                );
                self.post_generate_content(key, GEMINI_FALLBACK_TTS_MODEL, &payload)
                    .await?
            }
            Err(err) => return Err(err),
        };

        let (b64_data, mime_type) = extract_gemini_audio(&parsed).ok_or_else(|| {
            ProviderCallError::Transient {
                status: Some(200),
                detail: "Gemini TTS response did not contain inline audio data".to_string(),
            }
        })?;

        decode_gemini_audio_b64(&b64_data, &mime_type).map_err(|err| ProviderCallError::Transient {
            status: Some(200),
            detail: err.to_string(),
        })
    }

    pub(crate) async fn generate_grounded_answer(
        &self,
        key: &str,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<String, ProviderCallError> {
        let payload = json!({
            "systemInstruction": {
                "parts": [
                    { "text": system_prompt }
                ]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        { "text": user_prompt }
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.2
            }
        });

        let parsed = self
            .post_generate_content(key, &self.reasoning_model, &payload)
            .await?;
        let raw_text = extract_gemini_text(&parsed);
        let cleaned = strip_think_tags(&raw_text);
        if cleaned.is_empty() {
            return Err(ProviderCallError::Transient {
                status: Some(200),
                detail: "Gemini reasoning response contained empty text".to_string(),
            });
        }
        Ok(cleaned)
    }

    fn cache_base(&self, key: &str, base: &str) {
        self.cached_bases
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(key.to_string(), base.to_string());
    }

    async fn post_generate_content(
        &self,
        key: &str,
        model: &str,
        payload: &Value,
    ) -> Result<Value, ProviderCallError> {
        let key = sanitize_gemini_key(key);
        let studio_base = self.api_base.trim_end_matches('/');
        let vertex_base = self.vertex_api_base.trim_end_matches('/');

        let cached = self
            .cached_bases
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(key)
            .cloned();
        if let Some(cached_base) = cached {
            let cached_url = format!("{cached_base}/models/{model}:generateContent");
            match self.send_gemini_post(&cached_url, key, payload).await {
                Ok(v) => return Ok(v),
                Err(err) if err.status_code() == Some(403) => {
                    tracing::debug!(
                        key = %mask_key(key),
                        model,
                        cached_base,
                        "cached Gemini base returned HTTP 403; evicting cache and falling back to discovery"
                    );
                    self.cached_bases
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .remove(key);
                }
                Err(err) => {
                    log_aq_401_if_applicable(key, model, &err);
                    return Err(err);
                }
            }
        }

        let primary_base = if !studio_base.is_empty() {
            studio_base
        } else {
            vertex_base
        };
        if primary_base.is_empty() {
            return Err(ProviderCallError::BadRequest {
                status: 400,
                detail: "Gemini API base URL is not configured".to_string(),
            });
        }

        let primary_url = format!("{primary_base}/models/{model}:generateContent");
        match self.send_gemini_post(&primary_url, key, payload).await {
            Ok(v) => {
                self.cache_base(key, primary_base);
                Ok(v)
            }
            Err(err) => {
                if key.starts_with("AQ.")
                    && err.status_code() == Some(403)
                    && primary_base == studio_base
                    && !vertex_base.is_empty()
                    && vertex_base != studio_base
                {
                    tracing::debug!(
                        key = %mask_key(key),
                        model,
                        "AI Studio returned HTTP 403 for AQ. key; retrying Vertex Express endpoint"
                    );
                    let vertex_url = format!("{vertex_base}/models/{model}:generateContent");
                    return match self.send_gemini_post(&vertex_url, key, payload).await {
                        Ok(v) => {
                            self.cache_base(key, vertex_base);
                            Ok(v)
                        }
                        Err(vertex_err) => {
                            log_aq_401_if_applicable(key, model, &vertex_err);
                            Err(vertex_err)
                        }
                    };
                }
                log_aq_401_if_applicable(key, model, &err);
                Err(err)
            }
        }
    }

    async fn send_gemini_post(
        &self,
        url: &str,
        key: &str,
        payload: &Value,
    ) -> Result<Value, ProviderCallError> {
        let key = sanitize_gemini_key(key);
        let resp = self
            .http
            .post(url)
            .header("x-goog-api-key", key)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .json(payload)
            .send()
            .await
            .map_err(|err| ProviderCallError::Transient {
                status: err.status().map(|s| s.as_u16()),
                detail: format!("Gemini request failed: {err}"),
            })?;

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(classify_http_error(status, &body));
        }

        serde_json::from_str(&body).map_err(|err| ProviderCallError::Transient {
            status: Some(status.as_u16()),
            detail: format!("Gemini invalid JSON response: {err}"),
        })
    }
}

fn log_aq_401_if_applicable(key: &str, model: &str, err: &ProviderCallError) {
    if key.starts_with("AQ.")
        && let ProviderCallError::AuthError { status: 401, detail } = err
        && detail
            .to_ascii_lowercase()
            .contains("access_token_type_unsupported")
    {
        tracing::warn!(
            key = %mask_key(key),
            model,
            "Gemini AQ. key rejected (HTTP 401 ACCESS_TOKEN_TYPE_UNSUPPORTED) — re-copy verbatim using the Copy Key button in Google AI Studio into ~/.config/thiruvalluvar-ai-pro/secrets.toml"
        );
    }
}

fn extract_gemini_text(parsed: &Value) -> String {
    let mut out = String::new();
    let Some(parts) = parsed
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(|c| c.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(Value::as_array)
    else {
        return out;
    };

    for part in parts {
        if part.get("thought").and_then(Value::as_bool).unwrap_or(false) {
            continue;
        }
        if let Some(text) = part.get("text").and_then(Value::as_str) {
            if !out.is_empty() && !text.is_empty() {
                out.push('\n');
            }
            out.push_str(text);
        }
    }
    out
}

fn extract_gemini_audio(parsed: &Value) -> Option<(String, String)> {
    let candidates = parsed.get("candidates")?.as_array()?;
    for candidate in candidates {
        let Some(parts) = candidate
            .get("content")
            .and_then(|c| c.get("parts"))
            .and_then(Value::as_array)
        else {
            continue;
        };
        for part in parts {
            let inline = part.get("inlineData").or_else(|| part.get("inline_data"));
            if let Some(inline) = inline
                && let Some(data) = inline.get("data").and_then(Value::as_str)
                && !data.trim().is_empty()
            {
                let mime = inline
                    .get("mimeType")
                    .or_else(|| inline.get("mime_type"))
                    .and_then(Value::as_str)
                    .unwrap_or("audio/L16;rate=24000")
                    .to_string();
                return Some((data.to_string(), mime));
            }
        }
    }
    None
}

