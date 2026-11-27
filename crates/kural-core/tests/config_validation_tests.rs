use kural_core::{AppConfig, CloudConfig, CoreError, mask_api_key};
use std::fs;
use std::path::PathBuf;
use tempfile::TempDir;

#[test]
fn load_honors_kural_config_env_var() {
    if std::env::var_os("KURAL_CONFIG_TEST_CHILD").is_some() {
        let expect_missing = std::env::var_os("KURAL_CONFIG_EXPECT_MISSING").is_some();
        if expect_missing {
            let err = AppConfig::load(None).expect_err("missing KURAL_CONFIG path must fail");
            assert!(
                matches!(err, CoreError::Io { .. }),
                "expected CoreError::Io for missing KURAL_CONFIG, got {err:?}"
            );
            return;
        }

        let cfg = AppConfig::load(None).expect("AppConfig::load(None) must honor KURAL_CONFIG");
        assert!((cfg.audio.master_volume - 0.42).abs() < 1e-6);
        assert_eq!(cfg.audio.voice_loop_max_silence_timeouts, 4);
        assert_eq!(cfg.ai.stt_timeout_ms, 12_345);
        assert_eq!(cfg.ai.tts_timeout_ms, 23_456);
        assert_eq!(cfg.ai.inference_timeout_ms, 6_789);
        assert_eq!(cfg.ui.viewport_mode, "pi7_preview");
        let expected_db = PathBuf::from(
            std::env::var_os("KURAL_EXPECTED_DB").expect("KURAL_EXPECTED_DB env var"),
        );
        assert_eq!(cfg.paths.kural_db, expected_db);
        return;
    }

    let dir = TempDir::new().expect("tempdir");
    let toml_path = dir.path().join("env_config.toml");
    fs::write(
        &toml_path,
        "[paths]\n\
         kural_db = \"custom/kural.db\"\n\
         [audio]\n\
         master_volume = 0.42\n\
         voice_loop_max_silence_timeouts = 4\n\
         [ai]\n\
         stt_timeout_ms = 12345\n\
         tts_timeout_ms = 23456\n\
         inference_timeout_ms = 6789\n\
         [ui]\n\
         viewport_mode = \"pi7_preview\"\n",
    )
    .expect("write temp config");

    let exe = std::env::current_exe().expect("current_exe");
    let ok_out = std::process::Command::new(&exe)
        .arg("--exact")
        .arg("load_honors_kural_config_env_var")
        .env("KURAL_CONFIG", &toml_path)
        .env("KURAL_CONFIG_TEST_CHILD", "1")
        .env("KURAL_EXPECTED_DB", dir.path().join("custom/kural.db"))
        .output()
        .expect("spawn child test process");
    assert!(
        ok_out.status.success(),
        "KURAL_CONFIG valid child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&ok_out.stdout),
        String::from_utf8_lossy(&ok_out.stderr)
    );

    let missing_path = dir.path().join("does_not_exist.toml");
    let err_out = std::process::Command::new(&exe)
        .arg("--exact")
        .arg("load_honors_kural_config_env_var")
        .env("KURAL_CONFIG", &missing_path)
        .env("KURAL_CONFIG_TEST_CHILD", "1")
        .env("KURAL_CONFIG_EXPECT_MISSING", "1")
        .output()
        .expect("spawn child missing-config test process");
    assert!(
        err_out.status.success(),
        "KURAL_CONFIG missing-file child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&err_out.stdout),
        String::from_utf8_lossy(&err_out.stderr)
    );
}

#[test]
fn validate_rejects_zero_timeouts_and_silence_limit_and_accepts_positive() {
    let mut cfg = AppConfig::default();
    assert!(cfg.validate().is_ok());

    let mut bad_stt = cfg.clone();
    bad_stt.ai.stt_timeout_ms = 0;
    assert!(matches!(
        bad_stt.validate(),
        Err(CoreError::ConfigValidation(_))
    ));

    let mut bad_tts = cfg.clone();
    bad_tts.ai.tts_timeout_ms = 0;
    assert!(matches!(
        bad_tts.validate(),
        Err(CoreError::ConfigValidation(_))
    ));

    let mut bad_inf = cfg.clone();
    bad_inf.ai.inference_timeout_ms = 0;
    assert!(matches!(
        bad_inf.validate(),
        Err(CoreError::ConfigValidation(_))
    ));

    let mut bad_silence = cfg.clone();
    bad_silence.audio.voice_loop_max_silence_timeouts = 0;
    assert!(matches!(
        bad_silence.validate(),
        Err(CoreError::ConfigValidation(_))
    ));

    // Boundary positive values (1) and non-trivial positive values must validate cleanly.
    cfg.ai.stt_timeout_ms = 1;
    cfg.ai.tts_timeout_ms = 1;
    cfg.ai.inference_timeout_ms = 1;
    cfg.audio.voice_loop_max_silence_timeouts = 1;
    assert!(cfg.validate().is_ok());

    cfg.ai.stt_timeout_ms = 8_000;
    cfg.ai.tts_timeout_ms = 15_000;
    cfg.ai.inference_timeout_ms = 5_000;
    cfg.audio.voice_loop_max_silence_timeouts = 3;
    assert!(cfg.validate().is_ok());
}

#[test]
fn cloud_config_validation_rejects_zero_timeouts_and_cooldowns() {
    let base = AppConfig::default();
    assert!(base.cloud.enabled);
    assert!(base.cloud.skip_local_onnx);
    assert_eq!(base.cloud.request_timeout_ms, 15_000);
    assert_eq!(base.cloud.key_cooldown_secs, 60);
    assert_eq!(base.cloud.quota_cooldown_secs, 300);

    let mut bad_timeout = base.clone();
    bad_timeout.cloud.request_timeout_ms = 0;
    assert!(matches!(
        bad_timeout.validate(),
        Err(CoreError::ConfigValidation(_))
    ));

    let mut bad_key_cd = base.clone();
    bad_key_cd.cloud.key_cooldown_secs = 0;
    assert!(matches!(
        bad_key_cd.validate(),
        Err(CoreError::ConfigValidation(_))
    ));

    let mut bad_quota_cd = base;
    bad_quota_cd.cloud.quota_cooldown_secs = 0;
    assert!(matches!(
        bad_quota_cd.validate(),
        Err(CoreError::ConfigValidation(_))
    ));
}

#[test]
fn cloud_config_debug_redacts_keys_and_mask_api_key_handles_utf8() {
    assert_eq!(mask_api_key(""), "***");
    assert_eq!(mask_api_key("   short   "), "***");
    assert_eq!(mask_api_key("1234567890"), "***");
    assert_eq!(mask_api_key("abcdefghij1234"), "abcdefghij...1234");
    assert_eq!(mask_api_key("αβγδεζηθικλμνξ"), "αβγδεζηθικ...λμνξ");

    let cloud = CloudConfig {
        nvidia_nim_api_keys: vec!["nim_secret_value_1111".into()],
        gemini_api_keys: vec!["gem_secret_value_2222".into()],
        opencode_api_keys: vec!["oc_secret_value_3333".into()],
        openrouter_api_keys: vec!["or_secret_value_4444".into()],
        ..CloudConfig::default()
    };
    let dbg = format!("{cloud:?}");
    assert!(!dbg.contains("nim_secret_value_1111"));
    assert!(!dbg.contains("gem_secret_value_2222"));
    assert!(!dbg.contains("oc_secret_value_3333"));
    assert!(!dbg.contains("or_secret_value_4444"));
    assert!(dbg.contains("nim_secret...1111"));
    assert!(dbg.contains("gem_secret...2222"));
    assert!(dbg.contains("oc_secret_...3333"));
    assert!(dbg.contains("or_secret_...4444"));
    assert_eq!(
        cloud.configured_key_counts_summary(),
        "NIM:1 Gemini:1 OpenCode:1 OpenRouter:1"
    );
}

#[test]
fn load_merges_secrets_toml_dotenv_and_env_vars_in_isolated_child() {
    if std::env::var_os("KURAL_CLOUD_SECRETS_TEST_CHILD").is_some() {
        let cfg = AppConfig::load(None).expect("load with cloud secrets & env");
        assert_eq!(cfg.cloud.request_timeout_ms, 21_000);
        assert_eq!(
            cfg.cloud.nvidia_nim_api_keys,
            vec![
                "nim_xdg_key_0001".to_string(),
                "nim_cwd_key_0002".to_string(),
                "nim_env_key_0003".to_string(),
                "nim_single_env_0004".to_string(),
            ]
        );
        assert_eq!(
            cfg.cloud.gemini_api_keys,
            vec![
                "gem_sib_key_0001".to_string(),
                "gem_dotenv_key_0002".to_string(),
            ]
        );
        assert_eq!(
            cfg.cloud.opencode_api_keys,
            vec!["oc_dotenv_key_0001".to_string()]
        );
        assert_eq!(
            cfg.cloud.openrouter_api_keys,
            vec!["or_env_key_0001".to_string()]
        );
        return;
    }

    let root = TempDir::new().expect("tempdir");
    let cwd_dir = root.path().join("cwd");
    let cfg_dir = root.path().join("cfg_dir");
    let xdg_cfg = root.path().join("xdg_cfg");
    let xdg_app = xdg_cfg.join("thiruvalluvar-ai-pro");
    let home_dir = root.path().join("home");
    for d in [&cwd_dir, &cfg_dir, &xdg_app, &home_dir] {
        fs::create_dir_all(d).expect("mkdir");
    }

    let cfg_path = cfg_dir.join("config.toml");
    fs::write(&cfg_path, "[cloud]\nrequest_timeout_ms = 21000\n").expect("write config.toml");
    fs::write(
        cfg_dir.join("secrets.toml"),
        "[cloud]\ngemini_api_keys = [\"gem_sib_key_0001\"]\n",
    )
    .expect("write sibling secrets.toml");
    fs::write(
        xdg_app.join("secrets.toml"),
        "[cloud]\nnvidia_nim_api_keys = [\"nim_xdg_key_0001\", \"\"]\n",
    )
    .expect("write xdg secrets.toml");
    fs::write(
        cwd_dir.join("secrets.toml"),
        "[cloud]\nnvidia_nim_api_keys = [\"nim_xdg_key_0001\", \"  nim_cwd_key_0002  \"]\n",
    )
    .expect("write cwd secrets.toml");
    fs::write(
        cwd_dir.join(".env"),
        "# Test dotenv\n\
         KURAL_NVIDIA_NIM_API_KEYS=\"should_be_shadowed_by_env\"\n\
         GEMINI_API_KEY='gem_dotenv_key_0002'\n\
         KURAL_OPENCODE_API_KEYS=oc_dotenv_key_0001\n",
    )
    .expect("write .env");

    let exe = std::env::current_exe().expect("current_exe");
    let out = std::process::Command::new(&exe)
        .current_dir(&cwd_dir)
        .arg("--exact")
        .arg("load_merges_secrets_toml_dotenv_and_env_vars_in_isolated_child")
        .env("KURAL_CLOUD_SECRETS_TEST_CHILD", "1")
        .env("KURAL_CONFIG", &cfg_path)
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("HOME", &home_dir)
        .env(
            "KURAL_NVIDIA_NIM_API_KEYS",
            "nim_env_key_0003, , nim_cwd_key_0002",
        )
        .env("NVIDIA_API_KEY", "nim_single_env_0004")
        .env("KURAL_OPENROUTER_API_KEYS", "or_env_key_0001")
        .env_remove("GEMINI_API_KEY")
        .env_remove("KURAL_GEMINI_API_KEYS")
        .env_remove("KURAL_OPENCODE_API_KEYS")
        .env_remove("OPENCODE_API_KEY")
        .env_remove("OPENROUTER_API_KEY")
        .output()
        .expect("spawn child test");
    assert!(
        out.status.success(),
        "cloud secrets child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}
