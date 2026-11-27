use crate::CoreError;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const APP_DIR_NAME: &str = "thiruvalluvar-ai-pro";

#[derive(Debug, Clone, Default)]
struct CloudEnvKeys {
    kural_nvidia_nim_api_keys: Option<String>,
    nvidia_api_key: Option<String>,
    kural_gemini_api_keys: Option<String>,
    gemini_api_key: Option<String>,
    kural_opencode_api_keys: Option<String>,
    opencode_api_key: Option<String>,
    kural_openrouter_api_keys: Option<String>,
    openrouter_api_key: Option<String>,
}

impl CloudEnvKeys {
    fn from_process() -> Self {
        Self {
            kural_nvidia_nim_api_keys: non_empty_env_string("KURAL_NVIDIA_NIM_API_KEYS"),
            nvidia_api_key: non_empty_env_string("NVIDIA_API_KEY"),
            kural_gemini_api_keys: non_empty_env_string("KURAL_GEMINI_API_KEYS"),
            gemini_api_key: non_empty_env_string("GEMINI_API_KEY"),
            kural_opencode_api_keys: non_empty_env_string("KURAL_OPENCODE_API_KEYS"),
            opencode_api_key: non_empty_env_string("OPENCODE_API_KEY"),
            kural_openrouter_api_keys: non_empty_env_string("KURAL_OPENROUTER_API_KEYS"),
            openrouter_api_key: non_empty_env_string("OPENROUTER_API_KEY"),
        }
    }
}

#[derive(Debug, Clone)]
struct ConfigEnv {
    kural_config: Option<PathBuf>,
    cwd_config: PathBuf,
    cwd_secrets: PathBuf,
    cwd_dotenv: PathBuf,
    xdg_config_home: Option<PathBuf>,
    home: Option<PathBuf>,
    xdg_data_home: Option<PathBuf>,
    system_share_config: PathBuf,
    opt_config: PathBuf,
    workspace_base: Option<PathBuf>,
    exe_dir: Option<PathBuf>,
    cloud_env_keys: CloudEnvKeys,
}

impl ConfigEnv {
    fn from_process() -> Self {
        let workspace_base = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .ok()
            .filter(|p| p.is_dir());
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(Path::to_path_buf));

        Self {
            kural_config: non_empty_env_path("KURAL_CONFIG"),
            cwd_config: PathBuf::from("config.toml"),
            cwd_secrets: PathBuf::from("secrets.toml"),
            cwd_dotenv: PathBuf::from(".env"),
            xdg_config_home: non_empty_env_path("XDG_CONFIG_HOME"),
            home: non_empty_env_path("HOME"),
            xdg_data_home: non_empty_env_path("XDG_DATA_HOME"),
            system_share_config: PathBuf::from("/usr/share/thiruvalluvar-ai-pro/config.toml"),
            opt_config: PathBuf::from("/opt/thiruvalluvar-ai-pro/config.toml"),
            workspace_base,
            exe_dir,
            cloud_env_keys: CloudEnvKeys::from_process(),
        }
    }

    fn xdg_config_file(&self) -> Option<PathBuf> {
        let base = self
            .xdg_config_home
            .clone()
            .or_else(|| self.home.as_ref().map(|h| h.join(".config")))?;
        Some(base.join(APP_DIR_NAME).join("config.toml"))
    }

    fn xdg_secrets_file(&self) -> Option<PathBuf> {
        let base = self
            .xdg_config_home
            .clone()
            .or_else(|| self.home.as_ref().map(|h| h.join(".config")))?;
        Some(base.join(APP_DIR_NAME).join("secrets.toml"))
    }

    fn xdg_data_dir(&self) -> PathBuf {
        self.xdg_data_home
            .clone()
            .or_else(|| self.home.as_ref().map(|h| h.join(".local").join("share")))
            .unwrap_or_else(|| PathBuf::from("."))
            .join(APP_DIR_NAME)
    }
}

fn non_empty_env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn non_empty_env_string(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.trim().is_empty())
}

/// Strip surrounding whitespace and matching/stray single or double quotes from an API key.
#[must_use]
pub fn sanitize_api_key(raw: &str) -> &str {
    raw.trim().trim_matches('"').trim_matches('\'').trim()
}

/// Mask an API key for safe logging, keeping only the first 10 and last 4 characters.
pub fn mask_api_key(key: &str) -> String {
    let trimmed = sanitize_api_key(key);
    let char_count = trimmed.chars().count();
    if char_count <= 10 {
        return "***".to_string();
    }
    let prefix: String = trimmed.chars().take(10).collect();
    let suffix: String = trimmed
        .chars()
        .skip(char_count.saturating_sub(4))
        .collect();
    format!("{prefix}...{suffix}")
}

/// Return the default Pro secrets path (`$XDG_CONFIG_HOME/thiruvalluvar-ai-pro/secrets.toml`
/// or `$HOME/.config/thiruvalluvar-ai-pro/secrets.toml`), never reading legacy `thiruvalluvar-ai/`.
#[must_use]
pub fn default_pro_secrets_path() -> Option<PathBuf> {
    ConfigEnv::from_process().xdg_secrets_file()
}

/// Clone `base`, merge `[cloud]` overrides and keys from `path`, and normalize all key lists.
pub fn load_cloud_secrets_patch_file(
    path: &Path,
    base: &CloudConfig,
) -> Result<CloudConfig, CoreError> {
    let mut updated = base.clone();
    merge_secrets_file(&mut updated, path)?;
    normalize_key_list(&mut updated.nvidia_nim_api_keys);
    normalize_key_list(&mut updated.gemini_api_keys);
    normalize_key_list(&mut updated.opencode_api_keys);
    normalize_key_list(&mut updated.openrouter_api_keys);
    Ok(updated)
}

/// Top-level application configuration loaded from `config.toml` and cloud secret overlays.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct AppConfig {
    pub paths: PathsConfig,
    pub audio: AudioConfig,
    pub age_ai: AgeAiConfig,
    pub ai: AiConfig,
    pub ui: UiConfig,
    pub cloud: CloudConfig,
}

impl AppConfig {
    /// Load configuration using the precedence order:
    /// 1. Explicit `--config <PATH>` or `KURAL_CONFIG` environment variable
    /// 2. `./config.toml`
    /// 3. `$XDG_CONFIG_HOME/thiruvalluvar-ai-pro/config.toml` (`~/.config/thiruvalluvar-ai-pro/config.toml`)
    /// 4. `/usr/share/thiruvalluvar-ai-pro/config.toml`
    /// 5. `/opt/thiruvalluvar-ai-pro/config.toml`
    /// 6. Workspace dev fallback or compiled defaults.
    ///
    /// Cloud secrets merge from `$XDG_CONFIG_HOME/thiruvalluvar-ai-pro/secrets.toml`,
    /// sibling `secrets.toml`, `./secrets.toml`, `.env`, and environment variables.
    ///
    /// When corpus/models reside in a read-only system directory (or `user_state_db`'s
    /// target directory is not writable by the current user), `paths.user_state_db`
    /// automatically redirects to `$XDG_DATA_HOME/thiruvalluvar-ai-pro/user_state.db`.
    pub fn load(cli_config: Option<&Path>) -> Result<Self, CoreError> {
        let env = ConfigEnv::from_process();
        Self::load_with_env(cli_config, &env)
    }

    fn load_with_env(cli_config: Option<&Path>, env: &ConfigEnv) -> Result<Self, CoreError> {
        let fallback_base = env
            .workspace_base
            .clone()
            .or_else(|| env.exe_dir.clone())
            .unwrap_or_else(|| PathBuf::from("."));

        let load_explicit = |path: &Path| -> Result<(Self, PathBuf, Option<PathBuf>), CoreError> {
            if !path.is_file() {
                return Err(CoreError::Io {
                    path: path.to_path_buf(),
                    source: std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        "explicit config file not found",
                    ),
                });
            }
            let parsed = Self::from_file(path)?;
            let parent = config_base_dir(path, &fallback_base);
            Ok((parsed, parent, Some(path.to_path_buf())))
        };

        let (mut cfg, base_dir, loaded_path) = if let Some(path) = cli_config {
            load_explicit(path)?
        } else if let Some(env_cfg) = env.kural_config.as_deref() {
            load_explicit(env_cfg)?
        } else if env.cwd_config.is_file() {
            let parsed = Self::from_file(&env.cwd_config)?;
            let parent = config_base_dir(&env.cwd_config, &fallback_base);
            (parsed, parent, Some(env.cwd_config.clone()))
        } else if let Some(xdg_cfg) = env.xdg_config_file().filter(|p| p.is_file()) {
            let parsed = Self::from_file(&xdg_cfg)?;
            let parent = config_base_dir(&xdg_cfg, &fallback_base);
            (parsed, parent, Some(xdg_cfg))
        } else if env.system_share_config.is_file() {
            let parsed = Self::from_file(&env.system_share_config)?;
            let parent = config_base_dir(&env.system_share_config, &fallback_base);
            (parsed, parent, Some(env.system_share_config.clone()))
        } else if env.opt_config.is_file() {
            let parsed = Self::from_file(&env.opt_config)?;
            let parent = config_base_dir(&env.opt_config, &fallback_base);
            (parsed, parent, Some(env.opt_config.clone()))
        } else if let Some(ws_cfg) = env
            .workspace_base
            .as_ref()
            .map(|b| b.join("config.toml"))
            .filter(|p| p.is_file())
        {
            let parsed = Self::from_file(&ws_cfg)?;
            let parent = config_base_dir(&ws_cfg, &fallback_base);
            (parsed, parent, Some(ws_cfg))
        } else {
            (Self::default(), fallback_base, None)
        };

        cfg.resolve_paths(&base_dir);
        cfg.redirect_user_state_if_readonly(loaded_path.as_deref(), env)?;
        cfg.merge_secrets_and_env(loaded_path.as_deref(), env)?;
        cfg.validate()?;
        Ok(cfg)
    }

    fn merge_secrets_and_env(
        &mut self,
        loaded_path: Option<&Path>,
        env: &ConfigEnv,
    ) -> Result<(), CoreError> {
        let mut merged_paths: Vec<PathBuf> = Vec::new();

        if let Some(xdg_secrets) = env.xdg_secrets_file().filter(|p| p.is_file()) {
            merge_secrets_file(&mut self.cloud, &xdg_secrets)?;
            merged_paths.push(xdg_secrets);
        }

        if let Some(loaded) = loaded_path {
            let sibling = loaded
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .join("secrets.toml");
            if sibling.is_file()
                && !same_file_path(&sibling, &env.cwd_secrets)
                && !merged_paths.iter().any(|p| same_file_path(p, &sibling))
            {
                merge_secrets_file(&mut self.cloud, &sibling)?;
                merged_paths.push(sibling);
            }
        }

        if env.cwd_secrets.is_file()
            && !merged_paths
                .iter()
                .any(|p| same_file_path(p, &env.cwd_secrets))
        {
            merge_secrets_file(&mut self.cloud, &env.cwd_secrets)?;
        }

        let mut env_keys = env.cloud_env_keys.clone();
        merge_dotenv_keys(&mut env_keys, &env.cwd_dotenv)?;

        extend_csv_keys(
            &mut self.cloud.nvidia_nim_api_keys,
            env_keys.kural_nvidia_nim_api_keys.as_deref(),
        );
        extend_csv_keys(
            &mut self.cloud.nvidia_nim_api_keys,
            env_keys.nvidia_api_key.as_deref(),
        );
        extend_csv_keys(
            &mut self.cloud.gemini_api_keys,
            env_keys.kural_gemini_api_keys.as_deref(),
        );
        extend_csv_keys(
            &mut self.cloud.gemini_api_keys,
            env_keys.gemini_api_key.as_deref(),
        );
        extend_csv_keys(
            &mut self.cloud.opencode_api_keys,
            env_keys.kural_opencode_api_keys.as_deref(),
        );
        extend_csv_keys(
            &mut self.cloud.opencode_api_keys,
            env_keys.opencode_api_key.as_deref(),
        );
        extend_csv_keys(
            &mut self.cloud.openrouter_api_keys,
            env_keys.kural_openrouter_api_keys.as_deref(),
        );
        extend_csv_keys(
            &mut self.cloud.openrouter_api_keys,
            env_keys.openrouter_api_key.as_deref(),
        );

        normalize_key_list(&mut self.cloud.nvidia_nim_api_keys);
        normalize_key_list(&mut self.cloud.gemini_api_keys);
        normalize_key_list(&mut self.cloud.opencode_api_keys);
        normalize_key_list(&mut self.cloud.openrouter_api_keys);

        Ok(())
    }

    fn redirect_user_state_if_readonly(
        &mut self,
        loaded_config_path: Option<&Path>,
        env: &ConfigEnv,
    ) -> Result<(), CoreError> {
        let sys_share_dir = env.system_share_config.parent();
        let opt_dir = env.opt_config.parent();

        let points_to_system_share =
            is_system_share_path(loaded_config_path, sys_share_dir, opt_dir)
                || is_system_share_path(Some(&self.paths.kural_db), sys_share_dir, opt_dir)
                || is_system_share_path(Some(&self.paths.models_dir), sys_share_dir, opt_dir)
                || is_system_share_path(Some(&self.paths.user_state_db), sys_share_dir, opt_dir);

        let needs_redirect =
            points_to_system_share || !user_state_dir_is_writable(&self.paths.user_state_db);

        if needs_redirect {
            let xdg_dir = env.xdg_data_dir();
            fs::create_dir_all(&xdg_dir).map_err(|source| CoreError::Io {
                path: xdg_dir.clone(),
                source,
            })?;
            self.paths.user_state_db = xdg_dir.join("user_state.db");
        }
        Ok(())
    }

    fn from_file(path: &Path) -> Result<Self, CoreError> {
        let raw = fs::read_to_string(path).map_err(|source| CoreError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        toml::from_str(&raw).map_err(|source| CoreError::ConfigParse {
            path: path.to_path_buf(),
            source,
        })
    }

    /// Resolve relative `[paths]` against `base_dir`.
    pub fn resolve_paths(&mut self, base_dir: &Path) {
        if self.paths.kural_db.is_relative() {
            self.paths.kural_db = base_dir.join(&self.paths.kural_db);
        }
        if self.paths.user_state_db.is_relative() {
            self.paths.user_state_db = base_dir.join(&self.paths.user_state_db);
        }
        if self.paths.models_dir.is_relative() {
            self.paths.models_dir = base_dir.join(&self.paths.models_dir);
        }
    }

    /// Validate numerical ranges and enum string invariants.
    pub fn validate(&self) -> Result<(), CoreError> {
        if !self.audio.master_volume.is_finite() || !(0.0..=1.0).contains(&self.audio.master_volume)
        {
            return Err(CoreError::ConfigValidation(format!(
                "audio.master_volume ({}) must be finite and in [0.0, 1.0]",
                self.audio.master_volume
            )));
        }
        if !self.audio.vad_threshold.is_finite() || !(0.0..=1.0).contains(&self.audio.vad_threshold)
        {
            return Err(CoreError::ConfigValidation(format!(
                "audio.vad_threshold ({}) must be finite and in [0.0, 1.0]",
                self.audio.vad_threshold
            )));
        }
        if self.audio.earcon_guard_ms == 0
            || self.audio.echo_cooldown_ms == 0
            || self.audio.age_sample_duration_ms == 0
        {
            return Err(CoreError::ConfigValidation(
                "audio.earcon_guard_ms, echo_cooldown_ms, and age_sample_duration_ms must be > 0"
                    .into(),
            ));
        }
        if self.audio.listening_timeout_ms == 0 || self.audio.max_command_duration_ms == 0 {
            return Err(CoreError::ConfigValidation(
                "audio.listening_timeout_ms and audio.max_command_duration_ms must be > 0".into(),
            ));
        }
        if self.audio.voice_loop_max_silence_timeouts < 1 {
            return Err(CoreError::ConfigValidation(
                "audio.voice_loop_max_silence_timeouts must be >= 1".into(),
            ));
        }
        if !self.age_ai.max_clipping_ratio.is_finite()
            || !(0.0..=1.0).contains(&self.age_ai.max_clipping_ratio)
        {
            return Err(CoreError::ConfigValidation(format!(
                "age_ai.max_clipping_ratio ({}) must be in [0.0, 1.0]",
                self.age_ai.max_clipping_ratio
            )));
        }
        if !self.age_ai.low_confidence_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.age_ai.low_confidence_threshold)
        {
            return Err(CoreError::ConfigValidation(format!(
                "age_ai.low_confidence_threshold ({}) must be in [0.0, 1.0]",
                self.age_ai.low_confidence_threshold
            )));
        }
        if !self.age_ai.min_snr_db.is_finite()
            || !self.age_ai.min_rms_level.is_finite()
            || !self.age_ai.f0_offset_hz.is_finite()
            || !self.age_ai.vtl_offset_cm.is_finite()
            || self.age_ai.min_rms_level < 0.0
        {
            return Err(CoreError::ConfigValidation(
                "age_ai calibration fields must be finite with min_rms_level >= 0".into(),
            ));
        }
        if self.ai.onnx_intra_threads < 1 {
            return Err(CoreError::ConfigValidation(format!(
                "ai.onnx_intra_threads ({}) must be >= 1",
                self.ai.onnx_intra_threads
            )));
        }
        if self.ai.stt_timeout_ms == 0
            || self.ai.tts_timeout_ms == 0
            || self.ai.inference_timeout_ms == 0
        {
            return Err(CoreError::ConfigValidation(
                "ai.stt_timeout_ms, ai.tts_timeout_ms, and ai.inference_timeout_ms must be > 0"
                    .into(),
            ));
        }
        for (name, v) in [
            (
                "ai.min_vec_candidate_cosine",
                self.ai.min_vec_candidate_cosine,
            ),
            ("ai.oos_min_vector_cosine", self.ai.oos_min_vector_cosine),
            ("ai.kb_min_vector_cosine", self.ai.kb_min_vector_cosine),
        ] {
            if !v.is_finite() || !(-1.0..=1.0).contains(&v) {
                return Err(CoreError::ConfigValidation(format!(
                    "{name} ({v}) must be finite and in [-1.0, 1.0]"
                )));
            }
        }
        if !self.ai.oos_min_rrf_score.is_finite()
            || self.ai.oos_min_rrf_score < 0.0
            || !self.ai.kb_min_rrf_score.is_finite()
            || self.ai.kb_min_rrf_score < 0.0
        {
            return Err(CoreError::ConfigValidation(
                "ai RRF thresholds must be finite and >= 0.0".into(),
            ));
        }
        if !matches!(
            self.ui.viewport_mode.as_str(),
            "desktop" | "pi_preview" | "pi7_preview" | "pi7_hd_preview" | "kiosk"
        ) {
            return Err(CoreError::ConfigValidation(format!(
                "ui.viewport_mode '{}' must be one of desktop | pi_preview | pi7_preview | pi7_hd_preview | kiosk",
                self.ui.viewport_mode
            )));
        }
        if self.cloud.request_timeout_ms == 0
            || self.cloud.key_cooldown_secs == 0
            || self.cloud.quota_cooldown_secs == 0
        {
            return Err(CoreError::ConfigValidation(
                "cloud.request_timeout_ms, cloud.key_cooldown_secs, and cloud.quota_cooldown_secs must be > 0"
                    .into(),
            ));
        }
        Ok(())
    }
}

fn is_system_share_path(
    path: Option<&Path>,
    sys_share_dir: Option<&Path>,
    opt_dir: Option<&Path>,
) -> bool {
    let Some(p) = path else {
        return false;
    };
    if p.starts_with("/usr/share/")
        || p.starts_with("/usr/local/share/")
        || p.starts_with("/opt/")
        || p == Path::new("/usr/share")
        || p == Path::new("/opt")
    {
        return true;
    }
    if let Some(sys) = sys_share_dir
        && p.starts_with(sys)
    {
        return true;
    }
    if let Some(opt) = opt_dir
        && p.starts_with(opt)
    {
        return true;
    }
    false
}

fn user_state_dir_is_writable(db_path: &Path) -> bool {
    let target_dir = db_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    // Find the nearest existing ancestor directory and verify actual write access.
    let mut probe_dir = target_dir;
    while !probe_dir.exists() {
        let Some(parent) = probe_dir.parent().filter(|p| !p.as_os_str().is_empty()) else {
            probe_dir = Path::new(".");
            break;
        };
        probe_dir = parent;
    }

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let probe = probe_dir.join(format!(".kural_write_probe_{}_{nanos}", std::process::id()));
    match OpenOptions::new().write(true).create_new(true).open(&probe) {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

fn config_base_dir(config_path: &Path, fallback: &Path) -> PathBuf {
    let abs = if config_path.is_absolute() {
        config_path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(config_path))
            .unwrap_or_else(|_| fallback.join(config_path))
    };
    abs.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| fallback.to_path_buf())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PathsConfig {
    pub kural_db: PathBuf,
    pub user_state_db: PathBuf,
    pub models_dir: PathBuf,
}

impl Default for PathsConfig {
    fn default() -> Self {
        Self {
            kural_db: PathBuf::from("data/thirukkural.db"),
            user_state_db: PathBuf::from("data/user_state.db"),
            models_dir: PathBuf::from("models"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioConfig {
    pub input_device: String,
    pub output_device: String,
    pub master_volume: f32,
    pub earcon_guard_ms: u32,
    pub echo_cooldown_ms: u32,
    pub listening_timeout_ms: u32,
    pub max_command_duration_ms: u32,
    pub age_sample_duration_ms: u32,
    pub vad_threshold: f32,
    pub aec_enabled: bool,
    pub mic_to_listen_guard_ms: u64,
    pub voice_loop_max_silence_timeouts: u8,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            input_device: "default".to_string(),
            output_device: "default".to_string(),
            master_volume: 0.85,
            earcon_guard_ms: 220,
            echo_cooldown_ms: 250,
            listening_timeout_ms: 7000,
            max_command_duration_ms: 9000,
            age_sample_duration_ms: 3200,
            vad_threshold: 0.42,
            aec_enabled: false,
            mic_to_listen_guard_ms: 400,
            voice_loop_max_silence_timeouts: 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AgeAiConfig {
    pub min_voiced_ms: u32,
    pub min_snr_db: f32,
    pub max_clipping_ratio: f32,
    pub min_rms_level: f32,
    pub low_confidence_threshold: f32,
    pub f0_offset_hz: f32,
    pub vtl_offset_cm: f32,
}

impl Default for AgeAiConfig {
    fn default() -> Self {
        Self {
            min_voiced_ms: 1200,
            min_snr_db: 8.0,
            max_clipping_ratio: 0.02,
            min_rms_level: 0.010,
            low_confidence_threshold: 0.70,
            f0_offset_hz: 0.0,
            vtl_offset_cm: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AiConfig {
    pub onnx_intra_threads: i32,
    pub onnx_allow_spinning: bool,
    pub min_vec_candidate_cosine: f32,
    pub oos_min_vector_cosine: f32,
    pub oos_min_rrf_score: f32,
    pub kb_min_vector_cosine: f32,
    pub kb_min_rrf_score: f32,
    pub tts_cache_max_entries: usize,
    pub tts_cache_max_bytes: usize,
    pub stt_timeout_ms: u64,
    pub tts_timeout_ms: u64,
    pub inference_timeout_ms: u64,
}

impl Default for AiConfig {
    fn default() -> Self {
        Self {
            onnx_intra_threads: 1,
            onnx_allow_spinning: false,
            min_vec_candidate_cosine: 0.25,
            oos_min_vector_cosine: 0.36,
            oos_min_rrf_score: 0.022,
            kb_min_vector_cosine: 0.42,
            kb_min_rrf_score: 0.025,
            tts_cache_max_entries: 16,
            tts_cache_max_bytes: 16_777_216,
            stt_timeout_ms: 8_000,
            tts_timeout_ms: 45_000,
            inference_timeout_ms: 5_000,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiConfig {
    pub viewport_mode: String,
    pub toast_duration_ms: u64,
}

impl Default for UiConfig {
    fn default() -> Self {
        Self {
            viewport_mode: "desktop".to_string(),
            toast_duration_ms: 1800,
        }
    }
}

/// Cloud AI provider configuration (NVIDIA NIM, Gemini, OpenCode Zen, OpenRouter).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CloudConfig {
    pub enabled: bool,
    pub skip_local_onnx: bool,
    pub request_timeout_ms: u64,
    pub key_cooldown_secs: u64,
    pub quota_cooldown_secs: u64,
    pub reasoning_order: Vec<String>,
    pub nvidia_nim_api_base: String,
    pub nvidia_nim_model: String,
    pub nvidia_nim_fallback_model: String,
    pub nvidia_nim_stt_model: String,
    pub nvidia_nim_api_keys: Vec<String>,
    pub gemini_api_base: String,
    pub gemini_vertex_api_base: String,
    pub gemini_stt_model: String,
    pub gemini_reasoning_model: String,
    pub gemini_tts_model: String,
    pub gemini_api_keys: Vec<String>,
    pub opencode_api_base: String,
    pub opencode_model: String,
    pub opencode_api_keys: Vec<String>,
    pub openrouter_api_base: String,
    pub openrouter_model: String,
    pub openrouter_api_keys: Vec<String>,
}

impl Default for CloudConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            skip_local_onnx: true,
            request_timeout_ms: 15_000,
            key_cooldown_secs: 60,
            quota_cooldown_secs: 300,
            reasoning_order: vec![
                "nvidia_nim".into(),
                "gemini".into(),
                "opencode".into(),
                "openrouter".into(),
            ],
            nvidia_nim_api_base: "https://integrate.api.nvidia.com/v1".into(),
            nvidia_nim_model: "nvidia/nemotron-3-ultra-550b-a55b".into(),
            nvidia_nim_fallback_model: "nvidia/llama-3.3-nemotron-super-49b-v1.5".into(),
            nvidia_nim_stt_model: "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning".into(),
            nvidia_nim_api_keys: Vec::new(),
            gemini_api_base: "https://generativelanguage.googleapis.com/v1beta".into(),
            gemini_vertex_api_base: "https://aiplatform.googleapis.com/v1/publishers/google".into(),
            gemini_stt_model: "gemini-2.5-flash".into(),
            gemini_reasoning_model: "gemini-2.5-flash".into(),
            gemini_tts_model: "gemini-2.5-flash-preview-tts".into(),
            gemini_api_keys: Vec::new(),
            opencode_api_base: "https://opencode.ai/zen/v1".into(),
            opencode_model: "big-pickle".into(),
            opencode_api_keys: Vec::new(),
            openrouter_api_base: "https://openrouter.ai/api/v1".into(),
            openrouter_model: "nvidia/nemotron-3-super-120b-a12b:free".into(),
            openrouter_api_keys: Vec::new(),
        }
    }
}

impl fmt::Debug for CloudConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mask_list =
            |keys: &[String]| -> Vec<String> { keys.iter().map(|k| mask_api_key(k)).collect() };
        f.debug_struct("CloudConfig")
            .field("enabled", &self.enabled)
            .field("skip_local_onnx", &self.skip_local_onnx)
            .field("request_timeout_ms", &self.request_timeout_ms)
            .field("key_cooldown_secs", &self.key_cooldown_secs)
            .field("quota_cooldown_secs", &self.quota_cooldown_secs)
            .field("reasoning_order", &self.reasoning_order)
            .field("nvidia_nim_api_base", &self.nvidia_nim_api_base)
            .field("nvidia_nim_model", &self.nvidia_nim_model)
            .field("nvidia_nim_fallback_model", &self.nvidia_nim_fallback_model)
            .field("nvidia_nim_stt_model", &self.nvidia_nim_stt_model)
            .field("nvidia_nim_api_keys", &mask_list(&self.nvidia_nim_api_keys))
            .field("gemini_api_base", &self.gemini_api_base)
            .field("gemini_vertex_api_base", &self.gemini_vertex_api_base)
            .field("gemini_stt_model", &self.gemini_stt_model)
            .field("gemini_reasoning_model", &self.gemini_reasoning_model)
            .field("gemini_tts_model", &self.gemini_tts_model)
            .field("gemini_api_keys", &mask_list(&self.gemini_api_keys))
            .field("opencode_api_base", &self.opencode_api_base)
            .field("opencode_model", &self.opencode_model)
            .field("opencode_api_keys", &mask_list(&self.opencode_api_keys))
            .field("openrouter_api_base", &self.openrouter_api_base)
            .field("openrouter_model", &self.openrouter_model)
            .field("openrouter_api_keys", &mask_list(&self.openrouter_api_keys))
            .finish()
    }
}

impl CloudConfig {
    /// Return a compact summary of configured API key counts per provider.
    pub fn configured_key_counts_summary(&self) -> String {
        format!(
            "NIM:{} Gemini:{} OpenCode:{} OpenRouter:{}",
            self.nvidia_nim_api_keys.len(),
            self.gemini_api_keys.len(),
            self.opencode_api_keys.len(),
            self.openrouter_api_keys.len()
        )
    }

    /// Return `true` if at least one reasoning provider has an API key configured.
    pub fn has_any_reasoning_key(&self) -> bool {
        !self.nvidia_nim_api_keys.is_empty()
            || !self.gemini_api_keys.is_empty()
            || !self.opencode_api_keys.is_empty()
            || !self.openrouter_api_keys.is_empty()
    }

    /// Return `true` if at least one cloud STT provider has an API key configured.
    pub fn has_stt_key(&self) -> bool {
        !self.gemini_api_keys.is_empty()
            || !self.nvidia_nim_api_keys.is_empty()
            || !self.openrouter_api_keys.is_empty()
    }

    /// Return `true` if at least one cloud TTS provider has an API key configured.
    pub fn has_tts_key(&self) -> bool {
        !self.gemini_api_keys.is_empty()
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct SecretsFile {
    cloud: Option<CloudSecretsPatch>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct CloudSecretsPatch {
    enabled: Option<bool>,
    skip_local_onnx: Option<bool>,
    request_timeout_ms: Option<u64>,
    key_cooldown_secs: Option<u64>,
    quota_cooldown_secs: Option<u64>,
    reasoning_order: Option<Vec<String>>,
    nvidia_nim_api_base: Option<String>,
    nvidia_nim_model: Option<String>,
    nvidia_nim_fallback_model: Option<String>,
    nvidia_nim_stt_model: Option<String>,
    nvidia_nim_api_keys: Option<Vec<String>>,
    gemini_api_base: Option<String>,
    gemini_vertex_api_base: Option<String>,
    gemini_stt_model: Option<String>,
    gemini_reasoning_model: Option<String>,
    gemini_tts_model: Option<String>,
    gemini_api_keys: Option<Vec<String>>,
    opencode_api_base: Option<String>,
    opencode_model: Option<String>,
    opencode_api_keys: Option<Vec<String>>,
    openrouter_api_base: Option<String>,
    openrouter_model: Option<String>,
    openrouter_api_keys: Option<Vec<String>>,
}

impl CloudSecretsPatch {
    fn apply_to(&self, cloud: &mut CloudConfig) {
        if let Some(v) = self.enabled {
            cloud.enabled = v;
        }
        if let Some(v) = self.skip_local_onnx {
            cloud.skip_local_onnx = v;
        }
        if let Some(v) = self.request_timeout_ms {
            cloud.request_timeout_ms = v;
        }
        if let Some(v) = self.key_cooldown_secs {
            cloud.key_cooldown_secs = v;
        }
        if let Some(v) = self.quota_cooldown_secs {
            cloud.quota_cooldown_secs = v;
        }
        if let Some(v) = &self.reasoning_order {
            cloud.reasoning_order.clone_from(v);
        }
        if let Some(v) = &self.nvidia_nim_api_base {
            cloud.nvidia_nim_api_base.clone_from(v);
        }
        if let Some(v) = &self.nvidia_nim_model {
            cloud.nvidia_nim_model.clone_from(v);
        }
        if let Some(v) = &self.nvidia_nim_fallback_model {
            cloud.nvidia_nim_fallback_model.clone_from(v);
        }
        if let Some(v) = &self.nvidia_nim_stt_model {
            cloud.nvidia_nim_stt_model.clone_from(v);
        }
        if let Some(keys) = &self.nvidia_nim_api_keys {
            cloud.nvidia_nim_api_keys.extend(keys.iter().cloned());
        }
        if let Some(v) = &self.gemini_api_base {
            cloud.gemini_api_base.clone_from(v);
        }
        if let Some(v) = &self.gemini_vertex_api_base {
            cloud.gemini_vertex_api_base.clone_from(v);
        }
        if let Some(v) = &self.gemini_stt_model {
            cloud.gemini_stt_model.clone_from(v);
        }
        if let Some(v) = &self.gemini_reasoning_model {
            cloud.gemini_reasoning_model.clone_from(v);
        }
        if let Some(v) = &self.gemini_tts_model {
            cloud.gemini_tts_model.clone_from(v);
        }
        if let Some(keys) = &self.gemini_api_keys {
            cloud.gemini_api_keys.extend(keys.iter().cloned());
        }
        if let Some(v) = &self.opencode_api_base {
            cloud.opencode_api_base.clone_from(v);
        }
        if let Some(v) = &self.opencode_model {
            cloud.opencode_model.clone_from(v);
        }
        if let Some(keys) = &self.opencode_api_keys {
            cloud.opencode_api_keys.extend(keys.iter().cloned());
        }
        if let Some(v) = &self.openrouter_api_base {
            cloud.openrouter_api_base.clone_from(v);
        }
        if let Some(v) = &self.openrouter_model {
            cloud.openrouter_model.clone_from(v);
        }
        if let Some(keys) = &self.openrouter_api_keys {
            cloud.openrouter_api_keys.extend(keys.iter().cloned());
        }
    }
}

fn merge_secrets_file(cloud: &mut CloudConfig, path: &Path) -> Result<(), CoreError> {
    let raw = fs::read_to_string(path).map_err(|source| CoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let parsed: SecretsFile = toml::from_str(&raw).map_err(|source| CoreError::ConfigParse {
        path: path.to_path_buf(),
        source,
    })?;
    if let Some(patch) = parsed.cloud {
        patch.apply_to(cloud);
    }
    Ok(())
}

fn merge_dotenv_keys(env_keys: &mut CloudEnvKeys, dotenv_path: &Path) -> Result<(), CoreError> {
    if !dotenv_path.is_file() {
        return Ok(());
    }
    let raw = fs::read_to_string(dotenv_path).map_err(|source| CoreError::Io {
        path: dotenv_path.to_path_buf(),
        source,
    })?;
    for raw_line in raw.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line
            .strip_prefix("export ")
            .map(str::trim_start)
            .unwrap_or(line);
        let Some((raw_key, raw_val)) = line.split_once('=') else {
            continue;
        };
        let key = raw_key.trim();
        let val = raw_val.trim();
        let unquoted = val
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .or_else(|| val.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
            .unwrap_or(val)
            .trim();
        if unquoted.is_empty() {
            continue;
        }
        let slot = match key {
            "KURAL_NVIDIA_NIM_API_KEYS" => &mut env_keys.kural_nvidia_nim_api_keys,
            "NVIDIA_API_KEY" => &mut env_keys.nvidia_api_key,
            "KURAL_GEMINI_API_KEYS" => &mut env_keys.kural_gemini_api_keys,
            "GEMINI_API_KEY" => &mut env_keys.gemini_api_key,
            "KURAL_OPENCODE_API_KEYS" => &mut env_keys.kural_opencode_api_keys,
            "OPENCODE_API_KEY" => &mut env_keys.opencode_api_key,
            "KURAL_OPENROUTER_API_KEYS" => &mut env_keys.kural_openrouter_api_keys,
            "OPENROUTER_API_KEY" => &mut env_keys.openrouter_api_key,
            _ => continue,
        };
        if slot.is_none() {
            *slot = Some(unquoted.to_string());
        }
    }
    Ok(())
}

fn extend_csv_keys(target: &mut Vec<String>, raw: Option<&str>) {
    let Some(raw) = raw else {
        return;
    };
    for part in raw.split(',') {
        let trimmed = sanitize_api_key(part);
        if !trimmed.is_empty() {
            target.push(trimmed.to_string());
        }
    }
}

fn normalize_key_list(keys: &mut Vec<String>) {
    let mut seen = HashSet::new();
    let mut normalized = Vec::with_capacity(keys.len());
    for key in keys.drain(..) {
        let trimmed = sanitize_api_key(&key);
        if trimmed.is_empty() {
            continue;
        }
        let owned = trimmed.to_string();
        if seen.insert(owned.clone()) {
            normalized.push(owned);
        }
    }
    *keys = normalized;
}

fn same_file_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn default_config_validates_cleanly() {
        let cfg = AppConfig::default();
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.ai.tts_cache_max_bytes, 16_777_216);
        assert_eq!(cfg.audio.earcon_guard_ms, 220);
    }

    #[test]
    fn load_resolves_relative_paths_and_rejects_invalid_bounds() {
        let dir = TempDir::new().expect("tempdir");
        let cfg_path = dir.path().join("custom.toml");
        fs::write(
            &cfg_path,
            "[paths]\nkural_db = \"db/k.db\"\n[audio]\nmaster_volume = 0.6\n",
        )
        .expect("write cfg");

        let cfg = AppConfig::load(Some(&cfg_path)).expect("load config");
        assert_eq!(cfg.paths.kural_db, dir.path().join("db/k.db"));
        assert!((cfg.audio.master_volume - 0.6).abs() < 1e-6);

        let bad_path = dir.path().join("bad.toml");
        fs::write(&bad_path, "[audio]\nmaster_volume = 1.5\n").expect("write bad cfg");
        let err = AppConfig::load(Some(&bad_path)).unwrap_err();
        assert!(matches!(err, CoreError::ConfigValidation(_)));
    }

    #[test]
    fn config_precedence_checks_cli_kural_env_cwd_xdg_usr_share_and_opt() {
        let root = TempDir::new().expect("tempdir");
        let cwd_dir = root.path().join("cwd");
        let xdg_cfg = root.path().join("xdg_cfg");
        let home = root.path().join("home");
        let usr_dir = root.path().join("usr_share_app");
        let opt_dir = root.path().join("opt_app");
        let cli_cfg = root.path().join("cli.toml");
        let env_cfg = root.path().join("env.toml");

        for d in [
            &cwd_dir,
            &xdg_cfg.join("thiruvalluvar-ai-pro"),
            &home.join(".config/thiruvalluvar-ai-pro"),
            &usr_dir,
            &opt_dir,
        ] {
            fs::create_dir_all(d).expect("mkdir");
        }

        fs::write(&cli_cfg, "[audio]\nmaster_volume = 0.11\n").unwrap();
        fs::write(&env_cfg, "[audio]\nmaster_volume = 0.22\n").unwrap();
        let cwd_toml = cwd_dir.join("config.toml");
        fs::write(&cwd_toml, "[audio]\nmaster_volume = 0.33\n").unwrap();
        let xdg_toml = xdg_cfg.join("thiruvalluvar-ai-pro/config.toml");
        fs::write(&xdg_toml, "[audio]\nmaster_volume = 0.44\n").unwrap();
        let home_xdg_toml = home.join(".config/thiruvalluvar-ai-pro/config.toml");
        fs::write(&home_xdg_toml, "[audio]\nmaster_volume = 0.45\n").unwrap();
        let usr_toml = usr_dir.join("config.toml");
        fs::write(&usr_toml, "[audio]\nmaster_volume = 0.55\n").unwrap();
        let opt_toml = opt_dir.join("config.toml");
        fs::write(&opt_toml, "[audio]\nmaster_volume = 0.66\n").unwrap();

        let base_env = ConfigEnv {
            kural_config: Some(env_cfg.clone()),
            cwd_config: cwd_toml.clone(),
            cwd_secrets: root.path().join("no_secrets.toml"),
            cwd_dotenv: root.path().join("no.env"),
            xdg_config_home: Some(xdg_cfg.clone()),
            home: Some(home.clone()),
            xdg_data_home: Some(root.path().join("xdg_data")),
            system_share_config: usr_toml.clone(),
            opt_config: opt_toml.clone(),
            workspace_base: None,
            exe_dir: None,
            cloud_env_keys: CloudEnvKeys::default(),
        };

        // 1. CLI --config beats KURAL_CONFIG & everything else
        let c1 = AppConfig::load_with_env(Some(&cli_cfg), &base_env).unwrap();
        assert!((c1.audio.master_volume - 0.11).abs() < 1e-6);

        // 2. KURAL_CONFIG beats ./config.toml
        let c2 = AppConfig::load_with_env(None, &base_env).unwrap();
        assert!((c2.audio.master_volume - 0.22).abs() < 1e-6);

        // 3. ./config.toml beats XDG
        let mut e3 = base_env.clone();
        e3.kural_config = None;
        let c3 = AppConfig::load_with_env(None, &e3).unwrap();
        assert!((c3.audio.master_volume - 0.33).abs() < 1e-6);

        // 4. $XDG_CONFIG_HOME/thiruvalluvar-ai/config.toml beats ~/.config and /usr/share
        let mut e4 = e3.clone();
        e4.cwd_config = root.path().join("missing/config.toml");
        let c4 = AppConfig::load_with_env(None, &e4).unwrap();
        assert!((c4.audio.master_volume - 0.44).abs() < 1e-6);

        // 5. ~/.config/thiruvalluvar-ai/config.toml fallback when XDG_CONFIG_HOME is unset
        let mut e5 = e4.clone();
        e5.xdg_config_home = None;
        let c5 = AppConfig::load_with_env(None, &e5).unwrap();
        assert!((c5.audio.master_volume - 0.45).abs() < 1e-6);

        // 6. /usr/share/thiruvalluvar-ai/config.toml beats /opt
        let mut e6 = e5.clone();
        fs::remove_file(&home_xdg_toml).unwrap();
        let c6 = AppConfig::load_with_env(None, &e6).unwrap();
        assert!((c6.audio.master_volume - 0.55).abs() < 1e-6);

        // 7. /opt/thiruvalluvar-ai/config.toml fallback when /usr/share missing
        fs::remove_file(&usr_toml).unwrap();
        let c7 = AppConfig::load_with_env(None, &e6).unwrap();
        assert!((c7.audio.master_volume - 0.66).abs() < 1e-6);
        e6.home = None;
        let _ = e6;
    }

    #[test]
    fn system_share_and_readonly_dir_redirect_user_state_to_xdg_data_home() {
        let root = TempDir::new().expect("tempdir");
        let fake_home = root.path().join("fake_home");
        fs::create_dir_all(&fake_home).unwrap();

        // Case A: Config pointing to /usr/share/thiruvalluvar-ai-pro/ (like config.package.toml)
        let pkg_cfg = root.path().join("config.package.toml");
        fs::write(
            &pkg_cfg,
            "[paths]\nkural_db = \"/usr/share/thiruvalluvar-ai-pro/data/thirukkural.db\"\n\
             user_state_db = \"data/user_state.db\"\n\
             models_dir = \"/usr/share/thiruvalluvar-ai-pro/models\"\n",
        )
        .unwrap();

        let env = ConfigEnv {
            kural_config: None,
            cwd_config: root.path().join("none.toml"),
            cwd_secrets: root.path().join("no_secrets.toml"),
            cwd_dotenv: root.path().join("no.env"),
            xdg_config_home: None,
            home: Some(fake_home.clone()),
            xdg_data_home: None,
            system_share_config: PathBuf::from("/usr/share/thiruvalluvar-ai-pro/config.toml"),
            opt_config: PathBuf::from("/opt/thiruvalluvar-ai-pro/config.toml"),
            workspace_base: None,
            exe_dir: None,
            cloud_env_keys: CloudEnvKeys::default(),
        };

        let loaded = AppConfig::load_with_env(Some(&pkg_cfg), &env).expect("pkg cfg loads");
        let expected_state = fake_home.join(".local/share/thiruvalluvar-ai-pro/user_state.db");
        assert_eq!(loaded.paths.user_state_db, expected_state);
        assert!(expected_state.parent().unwrap().is_dir());

        // Case B: Custom read-only 0o555 directory redirects to XDG_DATA_HOME when set
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let ro_dir = root.path().join("ro_bundle");
            let ro_data = ro_dir.join("data");
            fs::create_dir_all(&ro_data).unwrap();
            let ro_cfg = ro_dir.join("config.toml");
            fs::write(
                &ro_cfg,
                "[paths]\nkural_db = \"data/k.db\"\nuser_state_db = \"data/user_state.db\"\n",
            )
            .unwrap();
            fs::set_permissions(&ro_data, fs::Permissions::from_mode(0o555)).unwrap();

            let xdg_data = root.path().join("custom_xdg_data");
            let mut env_ro = env;
            env_ro.xdg_data_home = Some(xdg_data.clone());
            let loaded_ro = AppConfig::load_with_env(Some(&ro_cfg), &env_ro).expect("ro loads");
            assert_eq!(
                loaded_ro.paths.user_state_db,
                xdg_data.join("thiruvalluvar-ai-pro/user_state.db")
            );
            // Restore perms so TempDir cleanup succeeds
            fs::set_permissions(&ro_data, fs::Permissions::from_mode(0o755)).unwrap();
        }
    }

    #[test]
    fn cloud_config_defaults_helpers_and_validation() {
        let cloud = CloudConfig::default();
        assert!(cloud.enabled);
        assert!(cloud.skip_local_onnx);
        assert_eq!(cloud.request_timeout_ms, 15_000);
        assert_eq!(cloud.key_cooldown_secs, 60);
        assert_eq!(cloud.quota_cooldown_secs, 300);
        assert_eq!(
            cloud.reasoning_order,
            vec!["nvidia_nim", "gemini", "opencode", "openrouter"]
        );
        assert_eq!(cloud.nvidia_nim_api_base, "https://integrate.api.nvidia.com/v1");
        assert_eq!(cloud.nvidia_nim_model, "nvidia/nemotron-3-ultra-550b-a55b");
        assert_eq!(
            cloud.nvidia_nim_fallback_model,
            "nvidia/llama-3.3-nemotron-super-49b-v1.5"
        );
        assert_eq!(
            cloud.gemini_api_base,
            "https://generativelanguage.googleapis.com/v1beta"
        );
        assert_eq!(
            cloud.gemini_vertex_api_base,
            "https://aiplatform.googleapis.com/v1/publishers/google"
        );
        assert_eq!(cloud.gemini_stt_model, "gemini-2.5-flash");
        assert_eq!(cloud.gemini_reasoning_model, "gemini-2.5-flash");
        assert_eq!(cloud.gemini_tts_model, "gemini-2.5-flash-preview-tts");
        assert_eq!(cloud.opencode_api_base, "https://opencode.ai/zen/v1");
        assert_eq!(cloud.opencode_model, "big-pickle");
        assert_eq!(cloud.openrouter_api_base, "https://openrouter.ai/api/v1");
        assert_eq!(
            cloud.openrouter_model,
            "nvidia/nemotron-3-super-120b-a12b:free"
        );
        assert_eq!(
            cloud.configured_key_counts_summary(),
            "NIM:0 Gemini:0 OpenCode:0 OpenRouter:0"
        );
        assert!(!cloud.has_any_reasoning_key());
        assert!(!cloud.has_stt_key());
        assert!(!cloud.has_tts_key());

        let mut or_only = cloud.clone();
        or_only.openrouter_api_keys.push("or-test-key".into());
        assert!(or_only.has_any_reasoning_key());
        assert!(or_only.has_stt_key());
        assert!(!or_only.has_tts_key());

        let mut gem_only = cloud;
        gem_only.gemini_api_keys.push("gem-test-key".into());
        assert!(gem_only.has_any_reasoning_key());
        assert!(gem_only.has_stt_key());
        assert!(gem_only.has_tts_key());

        let mut cfg = AppConfig::default();
        cfg.cloud.request_timeout_ms = 0;
        assert!(matches!(cfg.validate(), Err(CoreError::ConfigValidation(_))));

        cfg = AppConfig::default();
        cfg.cloud.key_cooldown_secs = 0;
        assert!(matches!(cfg.validate(), Err(CoreError::ConfigValidation(_))));

        cfg = AppConfig::default();
        cfg.cloud.quota_cooldown_secs = 0;
        assert!(matches!(cfg.validate(), Err(CoreError::ConfigValidation(_))));
    }

    #[test]
    fn secrets_toml_merging_from_xdg_sibling_cwd_dedup_and_trimming() {
        let root = TempDir::new().expect("tempdir");
        let xdg_cfg = root.path().join("xdg_cfg");
        let xdg_app = xdg_cfg.join("thiruvalluvar-ai-pro");
        let xdg_legacy = xdg_cfg.join("thiruvalluvar-ai");
        let sibling_dir = root.path().join("sibling");
        let cwd_dir = root.path().join("cwd");
        for d in [&xdg_app, &xdg_legacy, &sibling_dir, &cwd_dir] {
            fs::create_dir_all(d).unwrap();
        }

        let cfg_path = sibling_dir.join("config.toml");
        fs::write(
            &cfg_path,
            "[cloud]\nenabled = true\nkey_cooldown_secs = 45\n",
        )
        .unwrap();
        fs::write(
            xdg_app.join("secrets.toml"),
            "[cloud]\n\
             request_timeout_ms = 22000\n\
             nvidia_nim_api_keys = [\"  nim_key_alpha_1234  \", \"\", \"   \", \"nim_key_beta_5678\"]\n\
             gemini_api_keys = [\"gem_key_one_1234\"]\n",
        )
        .unwrap();
        fs::write(
            sibling_dir.join("secrets.toml"),
            "[cloud]\n\
             gemini_api_keys = [\"gem_key_one_1234\", \"gem_key_two_5678\"]\n\
             opencode_api_keys = [\"oc_key_one_1234\"]\n",
        )
        .unwrap();
        let cwd_secrets = cwd_dir.join("secrets.toml");
        fs::write(
            &cwd_secrets,
            "[cloud]\n\
             quota_cooldown_secs = 120\n\
             nvidia_nim_api_keys = [\"nim_key_beta_5678\", \"nim_key_gamma_9012\"]\n\
             openrouter_api_keys = [\"or_key_one_1234\"]\n",
        )
        .unwrap();

        let env = ConfigEnv {
            kural_config: None,
            cwd_config: cwd_dir.join("config.toml"),
            cwd_secrets: cwd_secrets.clone(),
            cwd_dotenv: root.path().join("no.env"),
            xdg_config_home: Some(xdg_cfg),
            home: Some(root.path().join("home")),
            xdg_data_home: Some(root.path().join("xdg_data")),
            system_share_config: root.path().join("missing_sys.toml"),
            opt_config: root.path().join("missing_opt.toml"),
            workspace_base: None,
            exe_dir: None,
            cloud_env_keys: CloudEnvKeys::default(),
        };

        let loaded = AppConfig::load_with_env(Some(&cfg_path), &env).expect("load with secrets");
        assert!(loaded.cloud.enabled);
        assert_eq!(loaded.cloud.key_cooldown_secs, 45);
        assert_eq!(loaded.cloud.request_timeout_ms, 22_000);
        assert_eq!(loaded.cloud.quota_cooldown_secs, 120);
        assert_eq!(
            loaded.cloud.nvidia_nim_api_keys,
            vec![
                "nim_key_alpha_1234",
                "nim_key_beta_5678",
                "nim_key_gamma_9012"
            ]
        );
        assert_eq!(
            loaded.cloud.gemini_api_keys,
            vec!["gem_key_one_1234", "gem_key_two_5678"]
        );
        assert_eq!(loaded.cloud.opencode_api_keys, vec!["oc_key_one_1234"]);
        assert_eq!(loaded.cloud.openrouter_api_keys, vec!["or_key_one_1234"]);
        assert_eq!(
            loaded.cloud.configured_key_counts_summary(),
            "NIM:3 Gemini:2 OpenCode:1 OpenRouter:1"
        );

        // Corrupt secrets.toml must return CoreError::ConfigParse
        fs::write(&cwd_secrets, "[cloud\nbad_toml").unwrap();
        let err = AppConfig::load_with_env(Some(&cfg_path), &env).unwrap_err();
        assert!(matches!(err, CoreError::ConfigParse { .. }));
    }

    #[test]
    fn pro_secrets_is_strictly_isolated_from_legacy_dir() {
        let root = TempDir::new().expect("tempdir");
        let xdg_cfg = root.path().join("xdg_cfg");
        let xdg_pro = xdg_cfg.join("thiruvalluvar-ai-pro");
        let xdg_legacy = xdg_cfg.join("thiruvalluvar-ai");
        fs::create_dir_all(&xdg_pro).unwrap();
        fs::create_dir_all(&xdg_legacy).unwrap();

        let cfg_path = root.path().join("config.toml");
        fs::write(&cfg_path, "").unwrap();
        fs::write(
            xdg_legacy.join("secrets.toml"),
            "[cloud]\nnvidia_nim_api_keys = [\"legacy_key_0001\"]\n",
        )
        .unwrap();

        let env = ConfigEnv {
            kural_config: None,
            cwd_config: root.path().join("missing.toml"),
            cwd_secrets: root.path().join("missing_secrets.toml"),
            cwd_dotenv: root.path().join("missing.env"),
            xdg_config_home: Some(xdg_cfg),
            home: Some(root.path().join("home")),
            xdg_data_home: Some(root.path().join("xdg_data")),
            system_share_config: root.path().join("missing_sys.toml"),
            opt_config: root.path().join("missing_opt.toml"),
            workspace_base: None,
            exe_dir: None,
            cloud_env_keys: CloudEnvKeys::default(),
        };

        // Without Pro secrets.toml, must NEVER read or fall back to ~/.config/thiruvalluvar-ai/.
        let loaded_without_pro = AppConfig::load_with_env(Some(&cfg_path), &env).unwrap();
        assert!(loaded_without_pro.cloud.nvidia_nim_api_keys.is_empty());

        // Once Pro secrets.toml exists, only Pro keys are loaded.
        fs::write(
            xdg_pro.join("secrets.toml"),
            "[cloud]\nnvidia_nim_api_keys = [\"pro_key_0002\"]\n",
        )
        .unwrap();
        let loaded_pro = AppConfig::load_with_env(Some(&cfg_path), &env).unwrap();
        assert_eq!(
            loaded_pro.cloud.nvidia_nim_api_keys,
            vec!["pro_key_0002"]
        );
    }

    #[test]
    fn env_and_dotenv_key_merging() {
        let root = TempDir::new().expect("tempdir");
        let cfg_path = root.path().join("config.toml");
        fs::write(&cfg_path, "").unwrap();
        let dotenv_path = root.path().join(".env");
        fs::write(
            &dotenv_path,
            "# Comment line\n\n\
             KURAL_NVIDIA_NIM_API_KEYS=\" nim_dotenv_shadowed \"\n\
             NVIDIA_API_KEY='nim_dotenv_single'\n\
             GEMINI_API_KEY=gem_dotenv_single\n\
             export KURAL_OPENROUTER_API_KEYS=\"or_dotenv_1, , or_dotenv_2\"\n",
        )
        .unwrap();

        let env = ConfigEnv {
            kural_config: None,
            cwd_config: root.path().join("missing_cwd.toml"),
            cwd_secrets: root.path().join("no_secrets.toml"),
            cwd_dotenv: dotenv_path,
            xdg_config_home: Some(root.path().join("xdg_cfg")),
            home: Some(root.path().join("home")),
            xdg_data_home: Some(root.path().join("xdg_data")),
            system_share_config: root.path().join("missing_sys.toml"),
            opt_config: root.path().join("missing_opt.toml"),
            workspace_base: None,
            exe_dir: None,
            cloud_env_keys: CloudEnvKeys {
                kural_nvidia_nim_api_keys: Some(" nim_env_1 , , nim_env_2 ".into()),
                nvidia_api_key: None,
                kural_gemini_api_keys: Some("gem_env_1, gem_dotenv_single".into()),
                gemini_api_key: None,
                kural_opencode_api_keys: None,
                opencode_api_key: Some("oc_env_single".into()),
                kural_openrouter_api_keys: None,
                openrouter_api_key: Some("or_dotenv_2".into()),
            },
        };

        let loaded = AppConfig::load_with_env(Some(&cfg_path), &env).expect("load with env/dotenv");
        assert_eq!(
            loaded.cloud.nvidia_nim_api_keys,
            vec!["nim_env_1", "nim_env_2", "nim_dotenv_single"]
        );
        assert_eq!(
            loaded.cloud.gemini_api_keys,
            vec!["gem_env_1", "gem_dotenv_single"]
        );
        assert_eq!(loaded.cloud.opencode_api_keys, vec!["oc_env_single"]);
        assert_eq!(
            loaded.cloud.openrouter_api_keys,
            vec!["or_dotenv_1", "or_dotenv_2"]
        );
    }

    #[test]
    fn mask_api_key_and_debug_redaction() {
        assert_eq!(mask_api_key(""), "***");
        assert_eq!(mask_api_key("short"), "***");
        assert_eq!(mask_api_key("1234567890"), "***");
        assert_eq!(mask_api_key("  1234567890  "), "***");
        assert_eq!(mask_api_key("abcdefghij1234"), "abcdefghij...1234");
        assert_eq!(mask_api_key("αβγδεζηθικλμνξ"), "αβγδεζηθικ...λμνξ");

        let cloud = CloudConfig {
            nvidia_nim_api_keys: vec!["nim_secret_value_9999".into()],
            gemini_api_keys: vec!["gem_secret_value_8888".into()],
            opencode_api_keys: vec!["oc_secret_value_7777".into()],
            openrouter_api_keys: vec!["or_secret_value_6666".into()],
            ..CloudConfig::default()
        };
        let dbg = format!("{cloud:?}");
        assert!(!dbg.contains("nim_secret_value_9999"));
        assert!(!dbg.contains("gem_secret_value_8888"));
        assert!(!dbg.contains("oc_secret_value_7777"));
        assert!(!dbg.contains("or_secret_value_6666"));
        assert!(dbg.contains("nim_secret...9999"));
        assert!(dbg.contains("gem_secret...8888"));
        assert!(dbg.contains("oc_secret_...7777"));
        assert!(dbg.contains("or_secret_...6666"));
    }

    #[test]
    fn sanitize_and_load_cloud_secrets_patch_file_strips_quotes_and_whitespace() {
        assert_eq!(sanitize_api_key(" \"AQ.TestKey1234\" "), "AQ.TestKey1234");
        assert_eq!(sanitize_api_key("  'AIzaTest1234'  "), "AIzaTest1234");
        assert_eq!(sanitize_api_key("  \"\"  "), "");

        let dir = TempDir::new().expect("tempdir");
        let secrets_path = dir.path().join("secrets.toml");
        fs::write(
            &secrets_path,
            "[cloud]\n\
             gemini_api_keys = [\" \\\"AQ.TestKey1234\\\" \", \"'AIzaTest1234'\", \"AQ.TestKey1234\", \"\"]\n\
             nvidia_nim_api_keys = [\" 'nim-test-1111' \"]\n",
        )
        .unwrap();

        let base = CloudConfig::default();
        let patched = load_cloud_secrets_patch_file(&secrets_path, &base).expect("load patch");
        assert_eq!(
            patched.gemini_api_keys,
            vec!["AQ.TestKey1234", "AIzaTest1234"]
        );
        assert_eq!(patched.nvidia_nim_api_keys, vec!["nim-test-1111"]);

        if let Some(pro_path) = default_pro_secrets_path() {
            let s = pro_path.to_string_lossy();
            assert!(s.ends_with("thiruvalluvar-ai-pro/secrets.toml"));
            assert!(!s.contains("/thiruvalluvar-ai/secrets.toml"));
        }
    }
}
