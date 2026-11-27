use super::ProviderCallError;
use super::gemini::GeminiClient;
use super::key_pool::MultiKeyPool;
use super::openai_compat::{ChatCompletionParams, OpenAiCompatClient};
use crate::AiError;
use kural_core::{AgeGroup, CloudConfig, Language};
use std::fs;
use std::future::Future;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime};
use tokio::runtime::{Handle, Runtime};

static FALLBACK_RUNTIME: OnceLock<Runtime> = OnceLock::new();

fn fallback_runtime() -> &'static Runtime {
    FALLBACK_RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .thread_name("kural-cloud-rt")
            .build()
            .expect("cloud Tokio runtime")
    })
}

fn run_async<F, T>(fut: F) -> T
where
    F: Future<Output = T> + Send,
    T: Send,
{
    // Always execute cloud futures on our dedicated 'static runtime rather than
    // the caller's runtime so app/backend shutdown never aborts an in-flight
    // reqwest or Tokio timer on a shutting-down reactor.
    if Handle::try_current().is_ok() {
        std::thread::scope(|scope| {
            scope
                .spawn(|| fallback_runtime().block_on(fut))
                .join()
                .expect("cloud async bridge thread")
        })
    } else {
        fallback_runtime().block_on(fut)
    }
}

/// Snapshot of active cloud providers and configured key counts for UI/diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloudProviderHealth {
    pub enabled: bool,
    pub active_reasoning_provider: String,
    pub active_stt_provider: String,
    pub active_tts_provider: String,
    pub configured_key_counts: String,
}

#[derive(Debug, Clone)]
struct SecretsWatchState {
    path: Option<PathBuf>,
    last_mtime: Option<SystemTime>,
}

/// Multi-provider, multi-key cloud AI failover router (Reasoning, STT, and TTS).
#[derive(Debug)]
pub struct CloudRouter {
    config: CloudConfig,
    base_config: CloudConfig,
    secrets_watch: Mutex<SecretsWatchState>,
    nim_pool: MultiKeyPool,
    gemini_pool: MultiKeyPool,
    opencode_pool: MultiKeyPool,
    openrouter_pool: MultiKeyPool,
    gemini_client: GeminiClient,
    openai_client: OpenAiCompatClient,
    active_reasoning: Mutex<String>,
    active_stt: Mutex<String>,
    active_tts: Mutex<String>,
}

impl CloudRouter {
    /// Construct a [`CloudRouter`] with shared HTTP client, key pools, and failover state.
    #[must_use]
    pub fn new(config: CloudConfig) -> Self {
        Self::with_secrets_path(config, None)
    }

    /// Construct a [`CloudRouter`] that hot-reloads `[cloud]` overrides from the Pro
    /// `$XDG_CONFIG_HOME/thiruvalluvar-ai-pro/secrets.toml` path when its mtime changes.
    #[must_use]
    pub fn new_with_default_hot_reload(config: CloudConfig) -> Self {
        Self::with_secrets_path(config, kural_core::default_pro_secrets_path())
    }

    /// Construct a [`CloudRouter`] watching an optional `secrets_path` for mtime-based hot-reload.
    #[must_use]
    pub fn with_secrets_path(config: CloudConfig, secrets_path: Option<PathBuf>) -> Self {
        let timeout = Duration::from_millis(config.request_timeout_ms.max(1_000));
        let http = reqwest::Client::builder()
            .timeout(timeout)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        let key_cd = Duration::from_secs(config.key_cooldown_secs.max(1));
        let quota_cd = Duration::from_secs(config.quota_cooldown_secs.max(1));

        let nim_pool = MultiKeyPool::new(
            "nvidia_nim",
            config.nvidia_nim_api_keys.clone(),
            key_cd,
            quota_cd,
        );
        let gemini_pool = MultiKeyPool::new(
            "gemini",
            config.gemini_api_keys.clone(),
            key_cd,
            quota_cd,
        );
        let opencode_pool = MultiKeyPool::new(
            "opencode",
            config.opencode_api_keys.clone(),
            key_cd,
            quota_cd,
        );
        let openrouter_pool = MultiKeyPool::new(
            "openrouter",
            config.openrouter_api_keys.clone(),
            key_cd,
            quota_cd,
        );

        let initial_reasoning = detect_initial_reasoning_provider(
            &config,
            &nim_pool,
            &gemini_pool,
            &opencode_pool,
            &openrouter_pool,
        );
        let initial_stt =
            detect_initial_stt_provider(&config, &gemini_pool, &nim_pool, &openrouter_pool);
        let initial_tts = detect_initial_tts_provider(&config, &gemini_pool);

        let gemini_client = GeminiClient::new(http.clone(), &config);
        let openai_client = OpenAiCompatClient::new(http);
        let last_mtime = secrets_path
            .as_deref()
            .and_then(|p| fs::metadata(p).and_then(|m| m.modified()).ok());

        Self {
            base_config: config.clone(),
            config,
            secrets_watch: Mutex::new(SecretsWatchState {
                path: secrets_path,
                last_mtime,
            }),
            nim_pool,
            gemini_pool,
            opencode_pool,
            openrouter_pool,
            gemini_client,
            openai_client,
            active_reasoning: Mutex::new(initial_reasoning),
            active_stt: Mutex::new(initial_stt),
            active_tts: Mutex::new(initial_tts),
        }
    }

    /// Check the watched `secrets.toml` mtime and hot-reload keys if modified.
    pub fn maybe_reload_secrets(&self) {
        let mut state = self
            .secrets_watch
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let Some(path) = state.path.clone() else {
            return;
        };
        let new_mtime = fs::metadata(&path).and_then(|m| m.modified()).ok();
        if new_mtime == state.last_mtime {
            return;
        }

        match kural_core::load_cloud_secrets_patch_file(&path, &self.base_config) {
            Ok(updated) => {
                self.nim_pool.replace_keys(updated.nvidia_nim_api_keys.clone());
                self.gemini_pool.replace_keys(updated.gemini_api_keys.clone());
                self.opencode_pool.replace_keys(updated.opencode_api_keys.clone());
                self.openrouter_pool
                    .replace_keys(updated.openrouter_api_keys.clone());
                self.gemini_client.clear_cached_bases();
                state.last_mtime = new_mtime;
                drop(state);

                self.set_active_reasoning(&detect_initial_reasoning_provider(
                    &updated,
                    &self.nim_pool,
                    &self.gemini_pool,
                    &self.opencode_pool,
                    &self.openrouter_pool,
                ));
                self.set_active_stt(&detect_initial_stt_provider(
                    &updated,
                    &self.gemini_pool,
                    &self.nim_pool,
                    &self.openrouter_pool,
                ));
                self.set_active_tts(&detect_initial_tts_provider(&updated, &self.gemini_pool));

                tracing::info!(
                    path = %path.display(),
                    counts = %self.configured_key_counts_from_pools(),
                    "hot-reloaded cloud keys from secrets.toml"
                );
            }
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "failed to hot-reload secrets.toml; preserving existing keys"
                );
            }
        }
    }

    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    #[must_use]
    pub fn skip_local_onnx(&self) -> bool {
        self.config.enabled && self.config.skip_local_onnx
    }

    #[must_use]
    pub fn has_reasoning_provider(&self) -> bool {
        self.maybe_reload_secrets();
        self.config.enabled
            && (self.nim_pool.total_keys() > 0
                || self.gemini_pool.total_keys() > 0
                || self.opencode_pool.total_keys() > 0
                || self.openrouter_pool.total_keys() > 0)
    }

    #[must_use]
    pub fn has_stt_provider(&self) -> bool {
        self.maybe_reload_secrets();
        self.config.enabled
            && (self.gemini_pool.total_keys() > 0
                || self.nim_pool.total_keys() > 0
                || self.openrouter_pool.total_keys() > 0)
    }

    #[must_use]
    pub fn has_tts_provider(&self) -> bool {
        self.maybe_reload_secrets();
        self.config.enabled && self.gemini_pool.total_keys() > 0
    }

    /// Return the count of currently healthy (non-disabled, non-cooldown) Gemini keys.
    #[must_use]
    pub fn available_gemini_keys(&self) -> usize {
        self.maybe_reload_secrets();
        self.gemini_pool.available_keys()
    }

    #[must_use]
    pub fn active_reasoning_provider(&self) -> String {
        self.active_reasoning
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    #[must_use]
    pub fn active_stt_provider(&self) -> String {
        self.active_stt
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    #[must_use]
    pub fn active_tts_provider(&self) -> String {
        self.active_tts
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    fn configured_key_counts_from_pools(&self) -> String {
        format!(
            "NIM:{} Gemini:{} OpenCode:{} OpenRouter:{}",
            self.nim_pool.total_keys(),
            self.gemini_pool.total_keys(),
            self.opencode_pool.total_keys(),
            self.openrouter_pool.total_keys()
        )
    }

    #[must_use]
    pub fn configured_key_counts(&self) -> String {
        self.maybe_reload_secrets();
        self.configured_key_counts_from_pools()
    }

    #[must_use]
    pub fn configured_key_counts_summary(&self) -> String {
        self.configured_key_counts()
    }

    #[must_use]
    pub fn config(&self) -> &CloudConfig {
        &self.config
    }

    #[must_use]
    pub fn health(&self) -> CloudProviderHealth {
        self.maybe_reload_secrets();
        CloudProviderHealth {
            enabled: self.is_enabled(),
            active_reasoning_provider: self.active_reasoning_provider(),
            active_stt_provider: self.active_stt_provider(),
            active_tts_provider: self.active_tts_provider(),
            configured_key_counts: self.configured_key_counts_from_pools(),
        }
    }

    /// Force a specific provider key into cooldown for diagnostic/failover testing.
    pub fn simulate_key_rate_limited(&self, provider: &str, key_index: usize, cooldown: Duration) {
        if let Some(pool) = self.pool_for_provider(provider) {
            pool.simulate_cooldown(key_index, cooldown);
        }
    }

    /// Execute grounded LLM reasoning across configured providers and healthy key pools.
    pub async fn generate_grounded_answer(
        &self,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<String, AiError> {
        self.maybe_reload_secrets();
        if !self.config.enabled {
            return Err(AiError::Cloud("cloud AI is disabled in config".to_string()));
        }

        let order: Vec<String> = if self.config.reasoning_order.is_empty() {
            vec![
                "nvidia_nim".to_string(),
                "gemini".to_string(),
                "opencode".to_string(),
                "openrouter".to_string(),
            ]
        } else {
            self.config.reasoning_order.clone()
        };

        let mut errors: Vec<String> = Vec::new();
        for raw_provider in order {
            let provider = canonical_provider_name(&raw_provider);
            match provider {
                "nvidia_nim" => {
                    let leases = self.nim_pool.acquire_all_healthy_order();
                    if leases.is_empty() {
                        if self.nim_pool.total_keys() > 0 {
                            errors.push("nvidia_nim: all keys in cooldown/disabled".to_string());
                        }
                        continue;
                    }
                    for lease in leases {
                        let res = self
                            .openai_client
                            .chat_completion(ChatCompletionParams {
                                provider_name: "nvidia_nim",
                                api_base: &self.config.nvidia_nim_api_base,
                                key: &lease.secret,
                                model: &self.config.nvidia_nim_model,
                                fallback_model: Some(&self.config.nvidia_nim_fallback_model),
                                system_prompt,
                                user_prompt,
                                add_openrouter_headers: false,
                            })
                            .await;
                        match res {
                            Ok(answer) => {
                                self.nim_pool.record_success(lease.index);
                                self.set_active_reasoning("nvidia_nim");
                                return Ok(answer);
                            }
                            Err(err) => {
                                let detail = err.to_string();
                                self.nim_pool.record_failure(
                                    lease.index,
                                    err.failure_kind(),
                                    &detail,
                                );
                                tracing::warn!(
                                    provider = "nvidia_nim",
                                    key = %lease.masked,
                                    error = %detail,
                                    "reasoning key failed; failing over"
                                );
                                errors.push(format!("nvidia_nim({}): {detail}", lease.masked));
                            }
                        }
                    }
                }
                "gemini" => {
                    let leases = self.gemini_pool.acquire_all_healthy_order();
                    if leases.is_empty() {
                        if self.gemini_pool.total_keys() > 0 {
                            errors.push("gemini: all keys in cooldown/disabled".to_string());
                        }
                        continue;
                    }
                    for lease in leases {
                        match self
                            .gemini_client
                            .generate_grounded_answer(&lease.secret, system_prompt, user_prompt)
                            .await
                        {
                            Ok(answer) => {
                                self.gemini_pool.record_success(lease.index);
                                self.set_active_reasoning("gemini");
                                return Ok(answer);
                            }
                            Err(err) => {
                                let detail = err.to_string();
                                self.gemini_pool.record_failure(
                                    lease.index,
                                    err.failure_kind(),
                                    &detail,
                                );
                                tracing::warn!(
                                    provider = "gemini",
                                    key = %lease.masked,
                                    error = %detail,
                                    "reasoning key failed; failing over"
                                );
                                errors.push(format!("gemini({}): {detail}", lease.masked));
                            }
                        }
                    }
                }
                "opencode" => {
                    let leases = self.opencode_pool.acquire_all_healthy_order();
                    if leases.is_empty() {
                        if self.opencode_pool.total_keys() > 0 {
                            errors.push("opencode: all keys in cooldown/disabled".to_string());
                        }
                        continue;
                    }
                    let fallback = if self.config.opencode_model.trim() != "big-pickle" {
                        Some("big-pickle")
                    } else {
                        None
                    };
                    for lease in leases {
                        let res = self
                            .openai_client
                            .chat_completion(ChatCompletionParams {
                                provider_name: "opencode",
                                api_base: &self.config.opencode_api_base,
                                key: &lease.secret,
                                model: &self.config.opencode_model,
                                fallback_model: fallback,
                                system_prompt,
                                user_prompt,
                                add_openrouter_headers: false,
                            })
                            .await;
                        match res {
                            Ok(answer) => {
                                self.opencode_pool.record_success(lease.index);
                                self.set_active_reasoning("opencode");
                                return Ok(answer);
                            }
                            Err(err) => {
                                let detail = err.to_string();
                                self.opencode_pool.record_failure(
                                    lease.index,
                                    err.failure_kind(),
                                    &detail,
                                );
                                tracing::warn!(
                                    provider = "opencode",
                                    key = %lease.masked,
                                    error = %detail,
                                    "reasoning key failed; failing over"
                                );
                                errors.push(format!("opencode({}): {detail}", lease.masked));
                            }
                        }
                    }
                }
                "openrouter" => {
                    let leases = self.openrouter_pool.acquire_all_healthy_order();
                    if leases.is_empty() {
                        if self.openrouter_pool.total_keys() > 0 {
                            errors.push("openrouter: all keys in cooldown/disabled".to_string());
                        }
                        continue;
                    }
                    for lease in leases {
                        let res = self
                            .openai_client
                            .chat_completion(ChatCompletionParams {
                                provider_name: "openrouter",
                                api_base: &self.config.openrouter_api_base,
                                key: &lease.secret,
                                model: &self.config.openrouter_model,
                                fallback_model: None,
                                system_prompt,
                                user_prompt,
                                add_openrouter_headers: true,
                            })
                            .await;
                        match res {
                            Ok(answer) => {
                                self.openrouter_pool.record_success(lease.index);
                                self.set_active_reasoning("openrouter");
                                return Ok(answer);
                            }
                            Err(err) => {
                                let detail = err.to_string();
                                self.openrouter_pool.record_failure(
                                    lease.index,
                                    err.failure_kind(),
                                    &detail,
                                );
                                tracing::warn!(
                                    provider = "openrouter",
                                    key = %lease.masked,
                                    error = %detail,
                                    "reasoning key failed; failing over"
                                );
                                errors.push(format!("openrouter({}): {detail}", lease.masked));
                            }
                        }
                    }
                }
                unknown => {
                    tracing::debug!(provider = unknown, "skipping unknown cloud reasoning provider");
                }
            }
        }

        if errors.is_empty() {
            Err(AiError::Cloud(
                "no cloud reasoning API keys configured".to_string(),
            ))
        } else {
            Err(AiError::Cloud(format!(
                "all cloud reasoning providers failed: {}",
                errors.join("; ")
            )))
        }
    }

    /// Transcribe 16 kHz mono PCM via Gemini STT, failing over to NVIDIA NIM Omni Audio and OpenRouter.
    pub async fn transcribe_audio(
        &self,
        pcm_16k: &[f32],
        ui_lang: Language,
    ) -> Result<String, AiError> {
        self.maybe_reload_secrets();
        if !self.config.enabled {
            return Err(AiError::Cloud("cloud AI is disabled in config".to_string()));
        }
        if pcm_16k.is_empty() {
            return Ok(String::new());
        }

        let mut errors = Vec::new();
        for lease in self.gemini_pool.acquire_all_healthy_order() {
            match self
                .gemini_client
                .transcribe_audio(&lease.secret, pcm_16k, ui_lang)
                .await
            {
                Ok(text) => {
                    self.gemini_pool.record_success(lease.index);
                    self.set_active_stt("gemini");
                    return Ok(text);
                }
                Err(err) => {
                    let detail = err.to_string();
                    self.gemini_pool
                        .record_failure(lease.index, err.failure_kind(), &detail);
                    tracing::warn!(
                        provider = "gemini",
                        key = %lease.masked,
                        error = %detail,
                        "Gemini STT key failed; failing over"
                    );
                    errors.push(format!("gemini({}): {detail}", lease.masked));
                }
            }
        }

        for lease in self.nim_pool.acquire_all_healthy_order() {
            match self
                .openai_client
                .transcribe_audio_nim(
                    &lease.secret,
                    &self.config.nvidia_nim_stt_model,
                    &self.config.nvidia_nim_api_base,
                    pcm_16k,
                    ui_lang,
                )
                .await
            {
                Ok(text) => {
                    self.nim_pool.record_success(lease.index);
                    self.set_active_stt("nvidia_nim");
                    return Ok(text);
                }
                Err(err) => {
                    let detail = err.to_string();
                    self.nim_pool
                        .record_failure(lease.index, err.failure_kind(), &detail);
                    tracing::warn!(
                        provider = "nvidia_nim",
                        key = %lease.masked,
                        error = %detail,
                        "NVIDIA NIM Omni STT key failed; failing over"
                    );
                    errors.push(format!("nvidia_nim({}): {detail}", lease.masked));
                }
            }
        }

        for lease in self.openrouter_pool.acquire_all_healthy_order() {
            match self
                .openai_client
                .transcribe_audio_openrouter(
                    &lease.secret,
                    &self.config.openrouter_model,
                    &self.config.openrouter_api_base,
                    pcm_16k,
                    ui_lang,
                )
                .await
            {
                Ok(text) => {
                    self.openrouter_pool.record_success(lease.index);
                    self.set_active_stt("openrouter");
                    return Ok(text);
                }
                Err(err) => {
                    let detail = err.to_string();
                    self.openrouter_pool
                        .record_failure(lease.index, err.failure_kind(), &detail);
                    tracing::warn!(
                        provider = "openrouter",
                        key = %lease.masked,
                        error = %detail,
                        "OpenRouter STT key failed; failing over"
                    );
                    errors.push(format!("openrouter({}): {detail}", lease.masked));
                }
            }
        }

        if errors.is_empty() {
            Err(AiError::Cloud(
                "no healthy cloud STT API keys available".to_string(),
            ))
        } else {
            Err(AiError::Cloud(format!(
                "all cloud STT providers failed: {}",
                errors.join("; ")
            )))
        }
    }

    /// Synthesize speech via Gemini TTS, rotating across healthy Gemini keys on failure.
    pub async fn synthesize_speech(
        &self,
        text: &str,
        lang: Language,
        age: AgeGroup,
        speed: f32,
    ) -> Result<(Vec<i16>, u32), AiError> {
        self.maybe_reload_secrets();
        if !self.config.enabled {
            return Err(AiError::Cloud("cloud AI is disabled in config".to_string()));
        }

        let mut errors = Vec::new();
        for lease in self.gemini_pool.acquire_all_healthy_order() {
            match self
                .gemini_client
                .synthesize_speech(&lease.secret, text, lang, age, speed)
                .await
            {
                Ok(audio) => {
                    self.gemini_pool.record_success(lease.index);
                    self.set_active_tts("gemini");
                    return Ok(audio);
                }
                Err(err) => {
                    let detail = err.to_string();
                    self.gemini_pool
                        .record_failure(lease.index, err.failure_kind(), &detail);
                    tracing::warn!(
                        provider = "gemini",
                        key = %lease.masked,
                        error = %detail,
                        "Gemini TTS key failed; failing over"
                    );
                    errors.push(format!("gemini({}): {detail}", lease.masked));
                }
            }
        }

        if errors.is_empty() {
            Err(AiError::Cloud(
                "no healthy Gemini TTS API keys available".to_string(),
            ))
        } else {
            Err(AiError::Cloud(format!(
                "all Gemini TTS keys failed: {}",
                errors.join("; ")
            )))
        }
    }

    /// Blocking wrapper around [`Self::generate_grounded_answer`] safe from any thread/runtime.
    pub fn generate_grounded_answer_blocking(
        &self,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<String, AiError> {
        run_async(self.generate_grounded_answer(system_prompt, user_prompt))
    }

    /// Blocking wrapper around [`Self::transcribe_audio`] safe from any thread/runtime.
    pub fn transcribe_audio_blocking(
        &self,
        pcm_16k: &[f32],
        ui_lang: Language,
    ) -> Result<String, AiError> {
        run_async(self.transcribe_audio(pcm_16k, ui_lang))
    }

    /// Blocking wrapper around [`Self::synthesize_speech`] safe from any thread/runtime.
    pub fn synthesize_speech_blocking(
        &self,
        text: &str,
        lang: Language,
        age: AgeGroup,
        speed: f32,
    ) -> Result<(Vec<i16>, u32), AiError> {
        run_async(self.synthesize_speech(text, lang, age, speed))
    }

    /// Diagnostic helper: directly probe a single provider key without advancing pool failover state.
    pub fn probe_reasoning_key_blocking(
        &self,
        provider: &str,
        key: &str,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<String, ProviderCallError> {
        let canonical = canonical_provider_name(provider);
        run_async(async {
            match canonical {
                "nvidia_nim" => {
                    self.openai_client
                        .chat_completion(ChatCompletionParams {
                            provider_name: "nvidia_nim",
                            api_base: &self.config.nvidia_nim_api_base,
                            key,
                            model: &self.config.nvidia_nim_model,
                            fallback_model: Some(&self.config.nvidia_nim_fallback_model),
                            system_prompt,
                            user_prompt,
                            add_openrouter_headers: false,
                        })
                        .await
                }
                "gemini" => {
                    self.gemini_client
                        .generate_grounded_answer(key, system_prompt, user_prompt)
                        .await
                }
                "opencode" => {
                    let fb = if self.config.opencode_model.trim() != "big-pickle" {
                        Some("big-pickle")
                    } else {
                        None
                    };
                    self.openai_client
                        .chat_completion(ChatCompletionParams {
                            provider_name: "opencode",
                            api_base: &self.config.opencode_api_base,
                            key,
                            model: &self.config.opencode_model,
                            fallback_model: fb,
                            system_prompt,
                            user_prompt,
                            add_openrouter_headers: false,
                        })
                        .await
                }
                "openrouter" => {
                    self.openai_client
                        .chat_completion(ChatCompletionParams {
                            provider_name: "openrouter",
                            api_base: &self.config.openrouter_api_base,
                            key,
                            model: &self.config.openrouter_model,
                            fallback_model: None,
                            system_prompt,
                            user_prompt,
                            add_openrouter_headers: true,
                        })
                        .await
                }
                other => Err(ProviderCallError::BadRequest {
                    status: 400,
                    detail: format!("unknown provider '{other}'"),
                }),
            }
        })
    }

    /// Diagnostic helper: directly probe Gemini TTS with a single key.
    pub fn probe_gemini_tts_key_blocking(
        &self,
        key: &str,
        text: &str,
        lang: Language,
        age: AgeGroup,
        speed: f32,
    ) -> Result<(Vec<i16>, u32), ProviderCallError> {
        run_async(self.gemini_client.synthesize_speech(key, text, lang, age, speed))
    }

    /// Diagnostic helper: directly probe Gemini STT with a single key.
    pub fn probe_gemini_stt_key_blocking(
        &self,
        key: &str,
        pcm_16k: &[f32],
        ui_lang: Language,
    ) -> Result<String, ProviderCallError> {
        run_async(self.gemini_client.transcribe_audio(key, pcm_16k, ui_lang))
    }

    /// Diagnostic helper: directly probe NVIDIA NIM Omni audio STT with a single key.
    pub fn probe_nim_stt_key_blocking(
        &self,
        key: &str,
        pcm_16k: &[f32],
        ui_lang: Language,
    ) -> Result<String, ProviderCallError> {
        run_async(self.openai_client.transcribe_audio_nim(
            key,
            &self.config.nvidia_nim_stt_model,
            &self.config.nvidia_nim_api_base,
            pcm_16k,
            ui_lang,
        ))
    }

    fn pool_for_provider(&self, provider: &str) -> Option<&MultiKeyPool> {
        match canonical_provider_name(provider) {
            "nvidia_nim" => Some(&self.nim_pool),
            "gemini" => Some(&self.gemini_pool),
            "opencode" => Some(&self.opencode_pool),
            "openrouter" => Some(&self.openrouter_pool),
            _ => None,
        }
    }

    fn set_active_reasoning(&self, provider: &str) {
        let mut guard = self
            .active_reasoning
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        *guard = provider.to_string();
    }

    fn set_active_stt(&self, provider: &str) {
        let mut guard = self.active_stt.lock().unwrap_or_else(|p| p.into_inner());
        *guard = provider.to_string();
    }

    fn set_active_tts(&self, provider: &str) {
        let mut guard = self.active_tts.lock().unwrap_or_else(|p| p.into_inner());
        *guard = provider.to_string();
    }
}

fn canonical_provider_name(raw: &str) -> &str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "nvidia_nim" | "nim" | "nvidia" => "nvidia_nim",
        "gemini" | "google" => "gemini",
        "opencode" | "opencode_zen" => "opencode",
        "openrouter" => "openrouter",
        other => {
            let _ = other;
            raw.trim()
        }
    }
}

fn detect_initial_reasoning_provider(
    config: &CloudConfig,
    nim: &MultiKeyPool,
    gemini: &MultiKeyPool,
    opencode: &MultiKeyPool,
    openrouter: &MultiKeyPool,
) -> String {
    if !config.enabled {
        return "disabled".to_string();
    }
    for raw in &config.reasoning_order {
        let name = canonical_provider_name(raw);
        let count = match name {
            "nvidia_nim" => nim.total_keys(),
            "gemini" => gemini.total_keys(),
            "opencode" => opencode.total_keys(),
            "openrouter" => openrouter.total_keys(),
            _ => 0,
        };
        if count > 0 {
            return name.to_string();
        }
    }
    "local".to_string()
}

fn detect_initial_stt_provider(
    config: &CloudConfig,
    gemini: &MultiKeyPool,
    nim: &MultiKeyPool,
    openrouter: &MultiKeyPool,
) -> String {
    if !config.enabled {
        "disabled".to_string()
    } else if gemini.total_keys() > 0 {
        "gemini".to_string()
    } else if nim.total_keys() > 0 {
        "nvidia_nim".to_string()
    } else if openrouter.total_keys() > 0 {
        "openrouter".to_string()
    } else {
        "local".to_string()
    }
}

fn detect_initial_tts_provider(config: &CloudConfig, gemini: &MultiKeyPool) -> String {
    if !config.enabled {
        "disabled".to_string()
    } else if gemini.total_keys() > 0 {
        "gemini".to_string()
    } else {
        "local".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cloud::wav_encode::encode_pcm16k_f32_to_wav;
    use base64::Engine as _;
    use serde_json::{Value, json};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[derive(Debug, Clone)]
    struct RecordedRequest {
        _path: String,
        headers: String,
        body: String,
    }

    async fn spawn_mock_server<F>(handler: F) -> (String, Arc<Mutex<Vec<RecordedRequest>>>)
    where
        F: Fn(&RecordedRequest) -> (u16, String) + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_bg = Arc::clone(&recorded);
        let handler = Arc::new(handler);

        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let recorded_conn = Arc::clone(&recorded_bg);
                let handler_conn = Arc::clone(&handler);
                tokio::spawn(async move {
                    let mut buf = Vec::with_capacity(4096);
                    let mut tmp = [0_u8; 2048];
                    let header_end;
                    loop {
                        let n = match socket.read(&mut tmp).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => n,
                        };
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = pos + 4;
                            break;
                        }
                    }

                    let head_str = String::from_utf8_lossy(&buf[..header_end]).to_string();
                    let content_length = head_str
                        .lines()
                        .find_map(|line| {
                            let (name, val) = line.split_once(':')?;
                            if name.eq_ignore_ascii_case("content-length") {
                                val.trim().parse::<usize>().ok()
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);

                    while buf.len() < header_end + content_length {
                        let n = match socket.read(&mut tmp).await {
                            Ok(0) | Err(_) => break,
                            Ok(n) => n,
                        };
                        buf.extend_from_slice(&tmp[..n]);
                    }

                    let first_line = head_str.lines().next().unwrap_or_default();
                    let path = first_line
                        .split_whitespace()
                        .nth(1)
                        .unwrap_or_default()
                        .to_string();
                    let body_end = (header_end + content_length).min(buf.len());
                    let body = String::from_utf8_lossy(&buf[header_end..body_end]).to_string();

                    let req = RecordedRequest {
                        _path: path,
                        headers: head_str,
                        body,
                    };
                    recorded_conn
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .push(req.clone());

                    let (status, resp_body) = handler_conn(&req);
                    let reason = match status {
                        200 => "OK",
                        400 => "Bad Request",
                        401 => "Unauthorized",
                        402 => "Payment Required",
                        403 => "Forbidden",
                        404 => "Not Found",
                        429 => "Too Many Requests",
                        _ => "Internal Server Error",
                    };
                    let raw_resp = format!(
                        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                        resp_body.len()
                    );
                    let _ = socket.write_all(raw_resp.as_bytes()).await;
                    let _ = socket.shutdown().await;
                });
            }
        });

        (format!("http://{addr}"), recorded)
    }

    fn base_test_cloud_config() -> CloudConfig {
        CloudConfig {
            enabled: true,
            skip_local_onnx: true,
            request_timeout_ms: 5_000,
            key_cooldown_secs: 60,
            quota_cooldown_secs: 600,
            reasoning_order: vec![
                "nvidia_nim".to_string(),
                "gemini".to_string(),
                "opencode".to_string(),
                "openrouter".to_string(),
            ],
            nvidia_nim_api_base: String::new(),
            nvidia_nim_model: "nim-primary".to_string(),
            nvidia_nim_fallback_model: "nim-fallback".to_string(),
            nvidia_nim_stt_model: "nim-stt-omni".to_string(),
            nvidia_nim_api_keys: Vec::new(),
            gemini_api_base: String::new(),
            gemini_vertex_api_base: String::new(),
            gemini_stt_model: "gemini-2.5-flash".to_string(),
            gemini_reasoning_model: "gemini-2.5-flash".to_string(),
            gemini_tts_model: "gemini-2.5-flash-preview-tts".to_string(),
            gemini_api_keys: Vec::new(),
            opencode_api_base: String::new(),
            opencode_model: "opencode-primary".to_string(),
            opencode_api_keys: Vec::new(),
            openrouter_api_base: String::new(),
            openrouter_model: "or-primary".to_string(),
            openrouter_api_keys: Vec::new(),
        }
    }

    #[tokio::test]
    async fn nim_key1_429_fails_over_to_nim_key2_and_strips_think_tags() {
        let (nim_url, _reqs) = spawn_mock_server(|req| {
            if req.headers.contains("Bearer nim-test-key-1") {
                (429, r#"{"error":"rate limit"}"#.to_string())
            } else if req.headers.contains("Bearer nim-test-key-2") {
                let resp = json!({
                    "choices": [{
                        "message": {
                            "content": "<think>internal chain of thought</think>\nGrounded Kural 1 answer."
                        }
                    }]
                });
                (200, resp.to_string())
            } else {
                (401, r#"{"error":"bad key"}"#.to_string())
            }
        })
        .await;

        let mut cfg = base_test_cloud_config();
        cfg.nvidia_nim_api_base = nim_url;
        cfg.nvidia_nim_api_keys = vec!["nim-test-key-1".to_string(), "nim-test-key-2".to_string()];

        let router = CloudRouter::new(cfg);
        let ans = router
            .generate_grounded_answer("system", "user")
            .await
            .expect("failover to nim key 2");
        assert_eq!(ans, "Grounded Kural 1 answer.");
        assert_eq!(router.active_reasoning_provider(), "nvidia_nim");
    }

    #[tokio::test]
    async fn nim_404_retries_fallback_model_on_same_key() {
        let (nim_url, reqs) = spawn_mock_server(|req| {
            let body_json: Value = serde_json::from_str(&req.body).unwrap_or(Value::Null);
            let model = body_json
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if model == "nim-primary" {
                (404, r#"{"error":"model not found"}"#.to_string())
            } else if model == "nim-fallback" {
                (
                    200,
                    json!({"choices":[{"message":{"content":"Fallback model worked"}}]}).to_string(),
                )
            } else {
                (400, r#"{"error":"unexpected model"}"#.to_string())
            }
        })
        .await;

        let mut cfg = base_test_cloud_config();
        cfg.nvidia_nim_api_base = nim_url;
        cfg.nvidia_nim_api_keys = vec!["nim-test-only-key".to_string()];

        let router = CloudRouter::new(cfg);
        let ans = router
            .generate_grounded_answer("sys", "usr")
            .await
            .expect("fallback model on same key");
        assert_eq!(ans, "Fallback model worked");
        assert_eq!(reqs.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn nim_failure_fails_over_to_gemini_then_opencode_then_openrouter() {
        let (nim_url, _) = spawn_mock_server(|_| (429, r#"{"error":"nim 429"}"#.to_string())).await;
        let (gem_url, _) = spawn_mock_server(|_| {
            (
                200,
                json!({
                    "candidates": [{
                        "content": {
                            "parts": [{"text": "Gemini grounded reply"}]
                        }
                    }]
                })
                .to_string(),
            )
        })
        .await;

        let mut cfg = base_test_cloud_config();
        cfg.nvidia_nim_api_base = nim_url.clone();
        cfg.nvidia_nim_api_keys = vec!["nim-test-fail".to_string()];
        cfg.gemini_api_base = gem_url;
        cfg.gemini_api_keys = vec!["AIzaTestGeminiKey123".to_string()];

        let router = CloudRouter::new(cfg);
        let ans = router
            .generate_grounded_answer("sys", "usr")
            .await
            .expect("failover nim -> gemini");
        assert_eq!(ans, "Gemini grounded reply");
        assert_eq!(router.active_reasoning_provider(), "gemini");

        // Now fail NIM + Gemini -> OpenCode -> OpenRouter
        let (gem_fail_url, _) =
            spawn_mock_server(|_| (503, r#"{"error":"gemini down"}"#.to_string())).await;
        let (oc_fail_url, _) =
            spawn_mock_server(|_| (402, r#"{"error":"opencode quota"}"#.to_string())).await;
        let (or_ok_url, or_reqs) = spawn_mock_server(|_| {
            (
                200,
                json!({"choices":[{"message":{"content":"OpenRouter saved the day"}}]}).to_string(),
            )
        })
        .await;

        let mut cfg2 = base_test_cloud_config();
        cfg2.nvidia_nim_api_base = nim_url;
        cfg2.nvidia_nim_api_keys = vec!["nim-test-fail".to_string()];
        cfg2.gemini_api_base = gem_fail_url;
        cfg2.gemini_api_keys = vec!["AIzaFail".to_string()];
        cfg2.opencode_api_base = oc_fail_url;
        cfg2.opencode_api_keys = vec!["oc-fail".to_string()];
        cfg2.openrouter_api_base = or_ok_url;
        cfg2.openrouter_api_keys = vec!["sk-or-ok".to_string()];

        let router2 = CloudRouter::new(cfg2);
        let ans2 = router2
            .generate_grounded_answer("sys", "usr")
            .await
            .expect("failover to openrouter");
        assert_eq!(ans2, "OpenRouter saved the day");
        assert_eq!(router2.active_reasoning_provider(), "openrouter");
        {
            let recorded = or_reqs.lock().unwrap();
            assert!(recorded[0].headers.to_ascii_lowercase().contains("x-title: thiruvalluvar ai"));
        }

        // All fail -> Err
        let (or_fail_url, _) =
            spawn_mock_server(|_| (500, r#"{"error":"all down"}"#.to_string())).await;
        let mut cfg3 = base_test_cloud_config();
        cfg3.openrouter_api_base = or_fail_url;
        cfg3.openrouter_api_keys = vec!["sk-or-fail".to_string()];
        let router3 = CloudRouter::new(cfg3);
        let err = router3
            .generate_grounded_answer("sys", "usr")
            .await
            .unwrap_err();
        assert!(matches!(err, AiError::Cloud(_)));
    }

    #[tokio::test]
    async fn gemini_aq_key_routes_vertex_first_and_falls_back_to_studio_while_aiza_uses_studio() {
        let vertex_hits = Arc::new(AtomicUsize::new(0));
        let vertex_hits_bg = Arc::clone(&vertex_hits);
        let (vertex_url, vertex_reqs) = spawn_mock_server(move |req| {
            vertex_hits_bg.fetch_add(1, Ordering::SeqCst);
            let headers_lower = req.headers.to_ascii_lowercase();
            assert!(!headers_lower.contains("authorization: bearer"));
            assert!(!req._path.contains("?key="));
            if headers_lower.contains("x-goog-api-key: aq.testvertexonlykey") {
                (
                    200,
                    json!({
                        "candidates": [{
                            "content": {
                                "parts": [{"text": "Vertex fallback ok"}]
                            }
                        }]
                    })
                    .to_string(),
                )
            } else {
                (404, r#"{"error":"not found on vertex"}"#.to_string())
            }
        })
        .await;

        let studio_hits = Arc::new(AtomicUsize::new(0));
        let studio_hits_bg = Arc::clone(&studio_hits);
        let (studio_url, studio_reqs) = spawn_mock_server(move |req| {
            studio_hits_bg.fetch_add(1, Ordering::SeqCst);
            let headers_lower = req.headers.to_ascii_lowercase();
            assert!(!headers_lower.contains("authorization: bearer"));
            assert!(!req._path.contains("?key="));
            let body_json: Value = serde_json::from_str(&req.body).unwrap_or(Value::Null);
            let role = body_json["contents"][0]["role"].as_str().unwrap_or_default();
            assert_eq!(role, "user");

            if headers_lower.contains("x-goog-api-key: aq.testvertexonlykey") {
                (
                    403,
                    r#"{"error":{"code":403,"status":"PERMISSION_DENIED"}}"#.to_string(),
                )
            } else if headers_lower.contains("x-goog-api-key: aq.test401unsupported") {
                (
                    401,
                    r#"{"error":{"code":401,"message":"ACCESS_TOKEN_TYPE_UNSUPPORTED"}}"#.to_string(),
                )
            } else {
                (
                    200,
                    json!({
                        "candidates": [{
                            "content": {
                                "parts": [{"text": "Studio primary ok"}]
                            }
                        }]
                    })
                    .to_string(),
                )
            }
        })
        .await;

        // 1. AQ. key routes to AI Studio first (200 -> 0 Vertex hits, cached for repeated calls)
        //    and strips surrounding quotes/whitespace from the key.
        let mut cfg_aq_studio = base_test_cloud_config();
        cfg_aq_studio.reasoning_order = vec!["gemini".to_string()];
        cfg_aq_studio.gemini_vertex_api_base = vertex_url.clone();
        cfg_aq_studio.gemini_api_base = studio_url.clone();
        cfg_aq_studio.gemini_api_keys = vec![" \"AQ.TestQuotedKey99\" ".to_string()];

        let router_aq_studio = CloudRouter::new(cfg_aq_studio);
        let res1 = router_aq_studio
            .generate_grounded_answer("sys", "usr")
            .await
            .expect("AQ studio first");
        assert_eq!(res1, "Studio primary ok");
        let res2 = router_aq_studio
            .generate_grounded_answer("sys", "usr2")
            .await
            .expect("AQ studio cached");
        assert_eq!(res2, "Studio primary ok");
        assert_eq!(vertex_hits.load(Ordering::SeqCst), 0);
        assert_eq!(studio_hits.load(Ordering::SeqCst), 2);
        {
            let recorded = studio_reqs.lock().unwrap();
            assert!(recorded[0].headers.contains("x-goog-api-key: AQ.TestQuotedKey99\r\n"));
        }

        // 2. AQ. key with 403 on AI Studio retries Vertex Express (200) and caches Vertex base.
        let mut cfg_aq_vertex = base_test_cloud_config();
        cfg_aq_vertex.reasoning_order = vec!["gemini".to_string()];
        cfg_aq_vertex.gemini_vertex_api_base = vertex_url.clone();
        cfg_aq_vertex.gemini_api_base = studio_url.clone();
        cfg_aq_vertex.gemini_api_keys = vec!["AQ.TestVertexOnlyKey".to_string()];

        let router_aq_vertex = CloudRouter::new(cfg_aq_vertex);
        let res_v1 = router_aq_vertex
            .generate_grounded_answer("sys", "usr")
            .await
            .expect("AQ 403 -> vertex");
        assert_eq!(res_v1, "Vertex fallback ok");
        assert_eq!(studio_hits.load(Ordering::SeqCst), 3);
        assert_eq!(vertex_hits.load(Ordering::SeqCst), 1);

        // Second call uses cached Vertex base directly (0 new AI Studio hits).
        let res_v2 = router_aq_vertex
            .generate_grounded_answer("sys", "usr2")
            .await
            .expect("AQ vertex cached");
        assert_eq!(res_v2, "Vertex fallback ok");
        assert_eq!(studio_hits.load(Ordering::SeqCst), 3);
        assert_eq!(vertex_hits.load(Ordering::SeqCst), 2);
        assert_eq!(vertex_reqs.lock().unwrap().len(), 2);

        // 3. AQ. key with 401 ACCESS_TOKEN_TYPE_UNSUPPORTED on AI Studio does NOT retry Vertex.
        let mut cfg_aq_401 = base_test_cloud_config();
        cfg_aq_401.reasoning_order = vec!["gemini".to_string()];
        cfg_aq_401.gemini_vertex_api_base = vertex_url.clone();
        cfg_aq_401.gemini_api_base = studio_url.clone();
        cfg_aq_401.gemini_api_keys = vec!["AQ.Test401Unsupported".to_string()];

        let router_aq_401 = CloudRouter::new(cfg_aq_401);
        let err_401 = router_aq_401
            .generate_grounded_answer("sys", "usr")
            .await
            .unwrap_err();
        assert!(matches!(err_401, AiError::Cloud(_)));
        assert_eq!(studio_hits.load(Ordering::SeqCst), 4);
        assert_eq!(vertex_hits.load(Ordering::SeqCst), 2);

        // 4. AIza key goes directly to AI Studio (0 Vertex hits).
        let mut cfg_aiza = base_test_cloud_config();
        cfg_aiza.reasoning_order = vec!["gemini".to_string()];
        cfg_aiza.gemini_vertex_api_base = vertex_url;
        cfg_aiza.gemini_api_base = studio_url;
        cfg_aiza.gemini_api_keys = vec!["AIzaTestDirectStudio".to_string()];

        let router_aiza = CloudRouter::new(cfg_aiza);
        let res_aiza = router_aiza
            .generate_grounded_answer("sys", "usr")
            .await
            .expect("AIza direct studio");
        assert_eq!(res_aiza, "Studio primary ok");
        assert_eq!(vertex_hits.load(Ordering::SeqCst), 2);
        assert_eq!(studio_hits.load(Ordering::SeqCst), 5);
    }

    #[tokio::test]
    async fn secrets_toml_hot_reloads_on_mtime_change_and_reenables_disabled_key() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let secrets_path = dir.path().join("secrets.toml");
        fs::write(
            &secrets_path,
            "[cloud]\ngemini_api_keys = [\"AQ.TestBadKey1111\"]\n",
        )
        .unwrap();

        let (studio_url, _) = spawn_mock_server(|req| {
            let headers = req.headers.to_ascii_lowercase();
            if headers.contains("x-goog-api-key: aizatestreloaded2222") {
                (
                    200,
                    json!({
                        "candidates": [{
                            "content": {
                                "parts": [{"text": "Hot-reloaded Gemini ok"}]
                            }
                        }]
                    })
                    .to_string(),
                )
            } else {
                (
                    401,
                    r#"{"error":{"code":401,"message":"ACCESS_TOKEN_TYPE_UNSUPPORTED"}}"#.to_string(),
                )
            }
        })
        .await;

        let mut cfg = base_test_cloud_config();
        cfg.reasoning_order = vec!["gemini".to_string()];
        cfg.gemini_api_base = studio_url;
        cfg.gemini_api_keys = vec!["AQ.TestBadKey1111".to_string()];

        let router = CloudRouter::with_secrets_path(cfg, Some(secrets_path.clone()));
        assert_eq!(router.available_gemini_keys(), 1);

        // First call returns 401 and disables the key.
        let err = router
            .generate_grounded_answer("sys", "usr")
            .await
            .unwrap_err();
        assert!(matches!(err, AiError::Cloud(_)));
        assert_eq!(router.available_gemini_keys(), 0);

        // Corrupt secrets.toml with bumped mtime preserves existing state without panicking.
        let t_corrupt = SystemTime::now() + Duration::from_secs(2);
        fs::write(&secrets_path, "[cloud\nbroken_toml").unwrap();
        fs::File::options()
            .write(true)
            .open(&secrets_path)
            .unwrap()
            .set_modified(t_corrupt)
            .unwrap();
        router.maybe_reload_secrets();
        assert_eq!(router.available_gemini_keys(), 0);

        // Valid updated secrets.toml with newer mtime reloads keys and re-enables pool slots.
        let t_valid = SystemTime::now() + Duration::from_secs(4);
        fs::write(
            &secrets_path,
            "[cloud]\ngemini_api_keys = [\" \\\"AIzaTestReloaded2222\\\" \"]\n",
        )
        .unwrap();
        fs::File::options()
            .write(true)
            .open(&secrets_path)
            .unwrap()
            .set_modified(t_valid)
            .unwrap();

        assert_eq!(router.available_gemini_keys(), 2);
        let ans = router
            .generate_grounded_answer("sys", "usr")
            .await
            .expect("hot reload restores Gemini");
        assert_eq!(ans, "Hot-reloaded Gemini ok");
        assert_eq!(router.active_reasoning_provider(), "gemini");
    }

    #[tokio::test]
    async fn gemini_stt_rotates_keys_on_429_and_normalizes_kural_number() {
        let (studio_url, reqs) = spawn_mock_server(|req| {
            let headers = req.headers.to_ascii_lowercase();
            let body_json: Value = serde_json::from_str(&req.body).unwrap_or(Value::Null);
            let prompt = body_json["contents"][0]["parts"][0]["text"]
                .as_str()
                .unwrap_or_default();
            assert!(prompt.contains("Kural 128"));
            if headers.contains("x-goog-api-key: aq.teststtratelimited1") {
                (429, r#"{"error":"rate limit exceeded"}"#.to_string())
            } else if headers.contains("x-goog-api-key: aizateststthealthy2") {
                (
                    200,
                    json!({
                        "candidates": [{
                            "content": {
                                "parts": [{"text": "\"குறள் 128\""}]
                            }
                        }]
                    })
                    .to_string(),
                )
            } else {
                (401, r#"{"error":"unexpected key"}"#.to_string())
            }
        })
        .await;

        let mut cfg = base_test_cloud_config();
        cfg.gemini_api_base = studio_url;
        cfg.gemini_api_keys = vec![
            "AQ.TestSttRateLimited1".to_string(),
            "AIzaTestSttHealthy2".to_string(),
        ];

        let router = CloudRouter::new(cfg);
        let pcm = [0.1_f32; 320];
        let transcript = router
            .transcribe_audio(&pcm, Language::Tamil)
            .await
            .expect("STT rotates from 429 key 1 to healthy key 2");
        assert_eq!(transcript, "குறள் 128");
        assert_eq!(router.active_stt_provider(), "gemini");
        assert_eq!(router.available_gemini_keys(), 1);
        assert_eq!(reqs.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn gemini_mock_stt_and_tts_end_to_end() {
        let wav = encode_pcm16k_f32_to_wav(&[0.2_f32; 320]);
        let wav_b64 = base64::engine::general_purpose::STANDARD.encode(&wav);

        let (gem_url, reqs) = spawn_mock_server(move |req| {
            let body_json: Value = serde_json::from_str(&req.body).unwrap_or(Value::Null);
            let has_audio_modalities = body_json
                .pointer("/generationConfig/responseModalities")
                .and_then(Value::as_array)
                .is_some_and(|arr| arr.iter().any(|v| v == "AUDIO"));
            if has_audio_modalities {
                let voice = body_json
                    .pointer("/generationConfig/speechConfig/voiceConfig/prebuiltVoiceConfig/voiceName")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                assert_eq!(voice, "Aoede");
                (
                    200,
                    json!({
                        "candidates": [{
                            "content": {
                                "parts": [{
                                    "inlineData": {
                                        "mimeType": "audio/wav",
                                        "data": wav_b64
                                    }
                                }]
                            }
                        }]
                    })
                    .to_string(),
                )
            } else {
                (
                    200,
                    json!({
                        "candidates": [{
                            "content": {
                                "parts": [{"text": "\"குறள் 128\""}]
                            }
                        }]
                    })
                    .to_string(),
                )
            }
        })
        .await;

        let mut cfg = base_test_cloud_config();
        cfg.gemini_api_base = gem_url;
        cfg.gemini_api_keys = vec!["AIzaMockSpeechKey".to_string()];

        let router = CloudRouter::new(cfg);

        let (samples, sr) = router
            .synthesize_speech("அகர முதல", Language::Tamil, AgeGroup::Kids, 1.0)
            .await
            .expect("mock gemini tts");
        assert_eq!(sr, 16_000);
        assert_eq!(samples.len(), 320);
        assert_eq!(router.active_tts_provider(), "gemini");

        let pcm_f32: Vec<f32> = samples.iter().map(|&s| f32::from(s) / 32768.0).collect();
        let transcript = router
            .transcribe_audio(&pcm_f32, Language::Tamil)
            .await
            .expect("mock gemini stt");
        assert_eq!(transcript, "குறள் 128");
        assert_eq!(router.active_stt_provider(), "gemini");
        assert_eq!(reqs.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn stt_fails_over_from_gemini_401_to_nvidia_nim_omni_and_normalizes_kural() {
        let (gem_fail_url, _) = spawn_mock_server(|_| {
            (
                401,
                r#"{"error":{"code":401,"message":"ACCESS_TOKEN_TYPE_UNSUPPORTED"}}"#.to_string(),
            )
        })
        .await;
        let (nim_url, nim_reqs) = spawn_mock_server(|req| {
            let headers_lower = req.headers.to_ascii_lowercase();
            assert!(headers_lower.contains("bearer nim-test-omni-key"));
            let body_json: Value = serde_json::from_str(&req.body).unwrap_or(Value::Null);
            assert_eq!(body_json["model"], "nim-stt-omni");
            assert_eq!(body_json["chat_template_kwargs"]["enable_thinking"], false);
            assert!(
                body_json["messages"][1]["content"][1]["input_audio"]["data"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty())
            );
            (
                200,
                json!({
                    "choices": [{
                        "message": {
                            "content": "\"Explain Kural 128\""
                        }
                    }]
                })
                .to_string(),
            )
        })
        .await;

        let mut cfg = base_test_cloud_config();
        cfg.gemini_api_base = gem_fail_url;
        cfg.gemini_api_keys = vec!["AQ.TestBadSttKey".to_string()];
        cfg.nvidia_nim_api_base = nim_url;
        cfg.nvidia_nim_api_keys = vec!["nim-test-omni-key".to_string()];

        let router = CloudRouter::new(cfg);
        assert!(router.has_stt_provider());
        let pcm = [0.15_f32; 320];
        let transcript = router
            .transcribe_audio(&pcm, Language::English)
            .await
            .expect("Gemini 401 STT fails over to NIM Omni STT");
        assert_eq!(transcript, "Explain Kural 128");
        assert_eq!(router.active_stt_provider(), "nvidia_nim");
        assert_eq!(nim_reqs.lock().unwrap().len(), 1);
    }
}

