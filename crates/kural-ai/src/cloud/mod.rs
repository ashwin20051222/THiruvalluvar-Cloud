pub mod failover;
pub mod gemini;
pub mod key_pool;
pub mod openai_compat;
pub mod wav_encode;

pub use failover::{CloudProviderHealth, CloudRouter};
pub use key_pool::{KeyFailureKind, KeyLease, MultiKeyPool, mask_key};
pub use openai_compat::strip_think_tags;
pub use wav_encode::{decode_gemini_audio_b64, encode_pcm16k_f32_to_wav, resample_i16_linear};

use kural_core::normalize_nfc_trimmed;
use std::fmt;

pub(crate) const STT_STRICT_PROMPT: &str = "Transcribe the exact spoken Tamil or English speech verbatim. Output ONLY the transcript. If a Kural number is spoken in Tamil or English (e.g. நூற்று இருபத்தெட்டு or one twenty eight), normalize the number cleanly as digits (e.g. குறள் 128 or Kural 128).";

/// Normalized failure classification returned by individual cloud provider HTTP calls.
#[derive(Debug, Clone)]
pub enum ProviderCallError {
    RateLimited { status: u16, detail: String },
    QuotaExhausted { status: u16, detail: String },
    AuthError { status: u16, detail: String },
    ModelNotFound { status: u16, detail: String },
    Transient { status: Option<u16>, detail: String },
    BadRequest { status: u16, detail: String },
}

impl ProviderCallError {
    /// Map this provider call failure to a [`KeyFailureKind`] for [`MultiKeyPool`].
    #[must_use]
    pub const fn failure_kind(&self) -> KeyFailureKind {
        match self {
            Self::RateLimited { .. } => KeyFailureKind::RateLimited,
            Self::QuotaExhausted { .. } => KeyFailureKind::QuotaExhausted,
            Self::AuthError { .. } => KeyFailureKind::AuthError,
            Self::ModelNotFound { .. } | Self::Transient { .. } | Self::BadRequest { .. } => {
                KeyFailureKind::Transient
            }
        }
    }

    /// Return the HTTP status code if one was received from the upstream server.
    #[must_use]
    pub const fn status_code(&self) -> Option<u16> {
        match self {
            Self::RateLimited { status, .. }
            | Self::QuotaExhausted { status, .. }
            | Self::AuthError { status, .. }
            | Self::ModelNotFound { status, .. }
            | Self::BadRequest { status, .. } => Some(*status),
            Self::Transient { status, .. } => *status,
        }
    }
}

impl fmt::Display for ProviderCallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RateLimited { status, detail } => {
                write!(f, "rate limited (HTTP {status}): {detail}")
            }
            Self::QuotaExhausted { status, detail } => {
                write!(f, "quota exhausted (HTTP {status}): {detail}")
            }
            Self::AuthError { status, detail } => {
                write!(f, "authentication error (HTTP {status}): {detail}")
            }
            Self::ModelNotFound { status, detail } => {
                write!(f, "model not found (HTTP {status}): {detail}")
            }
            Self::Transient {
                status: Some(code),
                detail,
            } => write!(f, "transient error (HTTP {code}): {detail}"),
            Self::Transient {
                status: None,
                detail,
            } => write!(f, "transient error: {detail}"),
            Self::BadRequest { status, detail } => {
                write!(f, "bad request (HTTP {status}): {detail}")
            }
        }
    }
}

impl std::error::Error for ProviderCallError {}

pub(crate) fn truncate_error_body(raw: &str, max_chars: usize) -> String {
    let compact: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.chars().count() <= max_chars {
        return compact;
    }
    let truncated: String = compact.chars().take(max_chars).collect();
    format!("{truncated}...")
}

pub(crate) fn classify_http_error(status: reqwest::StatusCode, body: &str) -> ProviderCallError {
    let code = status.as_u16();
    let detail = truncate_error_body(body, 280);
    let lower = detail.to_ascii_lowercase();

    match code {
        401 | 403 => ProviderCallError::AuthError {
            status: code,
            detail,
        },
        402 => ProviderCallError::QuotaExhausted {
            status: code,
            detail,
        },
        429 => {
            if lower.contains("insufficient_quota")
                || lower.contains("billing")
                || lower.contains("credit")
                || lower.contains("freeusagelimiterror")
                || lower.contains("free usage limit")
            {
                ProviderCallError::QuotaExhausted {
                    status: code,
                    detail,
                }
            } else {
                ProviderCallError::RateLimited {
                    status: code,
                    detail,
                }
            }
        }
        404 => ProviderCallError::ModelNotFound {
            status: code,
            detail,
        },
        400 => {
            if lower.contains("api_key_invalid")
                || lower.contains("api key not valid")
                || lower.contains("invalid api key")
            {
                ProviderCallError::AuthError {
                    status: code,
                    detail,
                }
            } else {
                ProviderCallError::BadRequest {
                    status: code,
                    detail,
                }
            }
        }
        _ => ProviderCallError::Transient {
            status: Some(code),
            detail,
        },
    }
}

pub(crate) fn clean_transcript_text(raw: &str) -> String {
    let stripped = strip_think_tags(raw);
    let mut trimmed = stripped.trim();
    for quote in ['"', '\'', '`'] {
        if trimmed.len() >= 2 && trimmed.starts_with(quote) && trimmed.ends_with(quote) {
            trimmed = &trimmed[1..trimmed.len() - 1];
            trimmed = trimmed.trim();
        }
    }
    normalize_nfc_trimmed(trimmed)
}

