use crate::AiError;
use base64::Engine as _;

const WAV_SAMPLE_RATE_16K: u32 = 16_000;
const DEFAULT_GEMINI_PCM_RATE: u32 = 24_000;
const CLOUD_TTS_PEAK_CEILING: f32 = 0.8595;

/// Encode 16 kHz mono `f32` PCM samples into an in-memory 16-bit RIFF/WAVE buffer.
///
/// Non-finite (`NaN`, `Inf`) samples are sanitized to `0.0`.
#[must_use]
pub fn encode_pcm16k_f32_to_wav(samples_16k: &[f32]) -> Vec<u8> {
    let data_bytes = u32::try_from(samples_16k.len().saturating_mul(2)).unwrap_or(u32::MAX);
    let riff_size = data_bytes.saturating_add(36);
    let byte_rate = WAV_SAMPLE_RATE_16K.saturating_mul(2);

    let mut out = Vec::with_capacity(44 + samples_16k.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&WAV_SAMPLE_RATE_16K.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2_u16.to_le_bytes());
    out.extend_from_slice(&16_u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    for &raw in samples_16k {
        let s = if raw.is_finite() {
            raw.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let i16_val = (s * 32767.0)
            .round()
            .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
        out.extend_from_slice(&i16_val.to_le_bytes());
    }
    out
}

/// Decode base64-encoded Gemini audio (`audio/wav` or raw `audio/L16;rate=<N>`) to mono `i16` PCM
/// and sample rate in Hz, applying a `<= 0.86` peak ceiling so playback never exceeds `0.90`.
pub fn decode_gemini_audio_b64(b64_data: &str, mime_type: &str) -> Result<(Vec<i16>, u32), AiError> {
    let compact: String = b64_data.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.is_empty() {
        return Err(AiError::Cloud("empty base64 audio payload".to_string()));
    }

    let raw = base64::engine::general_purpose::STANDARD
        .decode(&compact)
        .map_err(|err| AiError::Cloud(format!("failed to decode base64 audio: {err}")))?;

    let is_riff_wav = raw.len() >= 12 && &raw[0..4] == b"RIFF" && &raw[8..12] == b"WAVE";
    let is_wav_mime = mime_type.to_ascii_lowercase().contains("wav");

    let (mut samples, sample_rate) = if is_riff_wav || is_wav_mime {
        crate::tts::parse_wav_pcm_mono_i16(&raw)?
    } else {
        let rate = parse_rate_from_mime(mime_type).unwrap_or(DEFAULT_GEMINI_PCM_RATE);
        let usable = (raw.len() / 2) * 2;
        if usable == 0 {
            return Err(AiError::Cloud(
                "Gemini PCM audio payload had fewer than 2 bytes".to_string(),
            ));
        }
        let pcm: Vec<i16> = raw[..usable]
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        (pcm, rate)
    };

    if samples.is_empty() {
        return Err(AiError::Cloud(
            "decoded Gemini audio contained zero samples".to_string(),
        ));
    }

    apply_peak_ceiling_i16(&mut samples, CLOUD_TTS_PEAK_CEILING);
    Ok((samples, sample_rate))
}

fn parse_rate_from_mime(mime_type: &str) -> Option<u32> {
    let lower = mime_type.to_ascii_lowercase();
    for part in lower.split(';') {
        let trimmed = part.trim();
        if let Some(val) = trimmed.strip_prefix("rate=") {
            let digits: String = val.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(rate) = digits.parse::<u32>()
                && rate > 0
            {
                return Some(rate);
            }
        }
    }
    None
}

fn apply_peak_ceiling_i16(samples: &mut [i16], ceiling: f32) {
    let max_abs = samples
        .iter()
        .map(|&s| (f32::from(s) / 32767.0).abs())
        .fold(0.0_f32, f32::max);
    if max_abs > ceiling && max_abs > 0.0 {
        let gain = ceiling / max_abs;
        for sample in samples {
            let scaled = (f32::from(*sample) * gain)
                .round()
                .clamp(f32::from(i16::MIN), f32::from(i16::MAX));
            *sample = scaled as i16;
        }
    }
}

/// Linearly resample mono `i16` PCM from `src_rate` Hz to `dst_rate` Hz.
#[must_use]
pub fn resample_i16_linear(samples: &[i16], src_rate: u32, dst_rate: u32) -> Vec<i16> {
    if samples.is_empty() || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return samples.to_vec();
    }
    let out_len = (((samples.len() as u64) * u64::from(dst_rate)) / u64::from(src_rate)) as usize;
    if out_len == 0 {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(out_len);
    let last_src = samples.len() - 1;
    for i in 0..out_len {
        let src_pos = (i as f64) * f64::from(src_rate) / f64::from(dst_rate);
        let idx0 = (src_pos.floor() as usize).min(last_src);
        let idx1 = (idx0 + 1).min(last_src);
        let frac = src_pos - (idx0 as f64);
        let s0 = f64::from(samples[idx0]);
        let s1 = f64::from(samples[idx1]);
        let interp = s0 + (s1 - s0) * frac;
        out.push(
            interp
                .round()
                .clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16,
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_roundtrip_and_nan_inf_sanitization() {
        let input = [0.5_f32, f32::NAN, -0.5, f32::INFINITY, f32::NEG_INFINITY, 2.0];
        let wav = encode_pcm16k_f32_to_wav(&input);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");

        let (parsed, sr) = crate::tts::parse_wav_pcm_mono_i16(&wav).expect("parse wav");
        assert_eq!(sr, 16_000);
        assert_eq!(parsed.len(), input.len());
        assert!((parsed[0] - 16384).abs() <= 1);
        assert_eq!(parsed[1], 0);
        assert!((parsed[2] + 16384).abs() <= 1);
        assert_eq!(parsed[3], 0);
        assert_eq!(parsed[4], 0);
        assert_eq!(parsed[5], 32767);
    }

    #[test]
    fn decodes_l16_rate_24000_and_clamps_peak() {
        let hot_pcm: [i16; 4] = [0, 32_767, -32_768, 10_000];
        let mut raw_bytes = Vec::with_capacity(8);
        for s in hot_pcm {
            raw_bytes.extend_from_slice(&s.to_le_bytes());
        }
        let b64 = base64::engine::general_purpose::STANDARD.encode(&raw_bytes);
        let spaced_b64 = format!("  {} \n {}  ", &b64[..4], &b64[4..]);

        let (decoded, sr) =
            decode_gemini_audio_b64(&spaced_b64, "audio/L16;codec=pcm;rate=24000")
                .expect("decode L16");
        assert_eq!(sr, 24_000);
        assert_eq!(decoded.len(), 4);

        let peak = decoded
            .iter()
            .map(|&s| (f32::from(s) / 32767.0).abs())
            .fold(0.0_f32, f32::max);
        assert!(peak <= 0.86, "expected peak <= 0.86, got {peak}");
        assert!(peak > 0.84, "expected peak near ceiling, got {peak}");
    }

    #[test]
    fn decodes_wav_b64_and_resamples_cleanly() {
        let wav = encode_pcm16k_f32_to_wav(&[0.25_f32; 160]);
        let b64 = base64::engine::general_purpose::STANDARD.encode(&wav);

        let (decoded, sr) = decode_gemini_audio_b64(&b64, "audio/wav").expect("decode wav");
        assert_eq!(sr, 16_000);
        assert_eq!(decoded.len(), 160);

        let upsampled = resample_i16_linear(&decoded, 16_000, 24_000);
        assert_eq!(upsampled.len(), 240);
        let unchanged = resample_i16_linear(&decoded, 16_000, 16_000);
        assert_eq!(unchanged, decoded);
    }
}

