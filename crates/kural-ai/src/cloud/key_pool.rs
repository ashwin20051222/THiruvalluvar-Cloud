use kural_core::sanitize_api_key;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub use kural_core::mask_api_key as mask_key;

/// Classification of an API key failure for cooldown and session-disablement policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyFailureKind {
    /// HTTP 429 rate limit — enters short `key_cooldown`.
    RateLimited,
    /// HTTP 402 or explicit quota/billing exhaustion — enters longer `quota_cooldown`.
    QuotaExhausted,
    /// HTTP 401/403 authentication/authorization error — disabled for the rest of the session.
    AuthError,
    /// Network timeout, 5xx, or unexpected transient response — enters `key_cooldown`.
    Transient,
}

/// Active lease for a single API key from [`MultiKeyPool`].
#[derive(Clone)]
pub struct KeyLease {
    pub index: usize,
    pub secret: String,
    pub masked: String,
}

impl fmt::Debug for KeyLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KeyLease")
            .field("index", &self.index)
            .field("masked", &self.masked)
            .finish_non_exhaustive()
    }
}

#[derive(Clone)]
struct KeyEntry {
    secret: String,
    masked: String,
    cooldown_until: Option<Instant>,
    disabled: bool,
    failures: u64,
    successes: u64,
}

struct PoolState {
    provider: &'static str,
    entries: Vec<KeyEntry>,
    next_index: usize,
    key_cooldown: Duration,
    quota_cooldown: Duration,
}

/// Thread-safe round-robin pool of API keys with per-key cooldowns and session disablement.
#[derive(Clone)]
pub struct MultiKeyPool {
    inner: Arc<Mutex<PoolState>>,
}

impl fmt::Debug for MultiKeyPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let masked: Vec<&str> = state.entries.iter().map(|e| e.masked.as_str()).collect();
        f.debug_struct("MultiKeyPool")
            .field("provider", &state.provider)
            .field("total_keys", &state.entries.len())
            .field("masked_keys", &masked)
            .finish_non_exhaustive()
    }
}

fn build_entries(keys: Vec<String>) -> Vec<KeyEntry> {
    let mut entries = Vec::new();
    for raw in keys {
        let trimmed = sanitize_api_key(&raw);
        if trimmed.is_empty() {
            continue;
        }
        if entries.iter().any(|e: &KeyEntry| e.secret == trimmed) {
            continue;
        }
        entries.push(KeyEntry {
            masked: mask_key(trimmed),
            secret: trimmed.to_string(),
            cooldown_until: None,
            disabled: false,
            failures: 0,
            successes: 0,
        });
    }
    entries
}

impl MultiKeyPool {
    /// Create a key pool for `provider`, sanitizing, deduplicating, and masking secrets for logging.
    #[must_use]
    pub fn new(
        provider: &'static str,
        keys: Vec<String>,
        key_cooldown: Duration,
        quota_cooldown: Duration,
    ) -> Self {
        let entries = build_entries(keys);

        Self {
            inner: Arc::new(Mutex::new(PoolState {
                provider,
                entries,
                next_index: 0,
                key_cooldown,
                quota_cooldown,
            })),
        }
    }

    /// Replace all keys in this pool, sanitizing, deduplicating, resetting the round-robin cursor,
    /// and clearing any prior session disablement or cooldowns.
    pub fn replace_keys(&self, keys: Vec<String>) {
        let entries = build_entries(keys);
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.entries = entries;
        state.next_index = 0;
    }

    /// Return all currently healthy keys ordered round-robin from `next_index`, advancing the cursor.
    #[must_use]
    pub fn acquire_all_healthy_order(&self) -> Vec<KeyLease> {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let len = state.entries.len();
        if len == 0 {
            return Vec::new();
        }

        let now = Instant::now();
        for entry in &mut state.entries {
            if let Some(until) = entry.cooldown_until
                && now >= until
            {
                entry.cooldown_until = None;
            }
        }

        let start = state.next_index % len;
        let mut out = Vec::with_capacity(len);
        for offset in 0..len {
            let idx = (start + offset) % len;
            let entry = &state.entries[idx];
            if !entry.disabled && entry.cooldown_until.is_none() {
                out.push(KeyLease {
                    index: idx,
                    secret: entry.secret.clone(),
                    masked: entry.masked.clone(),
                });
            }
        }
        state.next_index = (start + 1) % len;
        out
    }

    /// Mark key `index` healthy after a successful call.
    pub fn record_success(&self, index: usize) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(entry) = state.entries.get_mut(index) {
            entry.cooldown_until = None;
            entry.successes = entry.successes.saturating_add(1);
        }
    }

    /// Apply cooldown or session disablement for key `index` based on `kind`.
    pub fn record_failure(&self, index: usize, kind: KeyFailureKind, detail: &str) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let provider = state.provider;
        let key_cooldown = state.key_cooldown;
        let quota_cooldown = state.quota_cooldown;
        let Some(entry) = state.entries.get_mut(index) else {
            return;
        };
        entry.failures = entry.failures.saturating_add(1);
        let now = Instant::now();

        match kind {
            KeyFailureKind::RateLimited => {
                entry.cooldown_until = Some(now + key_cooldown);
                tracing::warn!(
                    provider,
                    key = %entry.masked,
                    key_index = index,
                    cooldown_secs = key_cooldown.as_secs(),
                    detail,
                    "cloud API key rate limited; entering cooldown"
                );
            }
            KeyFailureKind::QuotaExhausted => {
                entry.cooldown_until = Some(now + quota_cooldown);
                tracing::warn!(
                    provider,
                    key = %entry.masked,
                    key_index = index,
                    cooldown_secs = quota_cooldown.as_secs(),
                    detail,
                    "cloud API key quota exhausted; entering quota cooldown"
                );
            }
            KeyFailureKind::AuthError => {
                entry.disabled = true;
                entry.cooldown_until = None;
                tracing::warn!(
                    provider,
                    key = %entry.masked,
                    key_index = index,
                    detail,
                    "cloud API key rejected (401/403); disabled for session"
                );
            }
            KeyFailureKind::Transient => {
                entry.cooldown_until = Some(now + key_cooldown);
                tracing::warn!(
                    provider,
                    key = %entry.masked,
                    key_index = index,
                    cooldown_secs = key_cooldown.as_secs(),
                    detail,
                    "cloud API key transient failure; entering cooldown"
                );
            }
        }
    }

    /// Put key `index` into cooldown for `duration` (used by diagnostics & failover tests).
    pub fn simulate_cooldown(&self, index: usize, duration: Duration) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(entry) = state.entries.get_mut(index) {
            entry.cooldown_until = Some(Instant::now() + duration);
        }
    }

    /// Total number of non-empty keys in this pool.
    #[must_use]
    pub fn total_keys(&self) -> usize {
        let state = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.entries.len()
    }

    /// Count of keys that are neither disabled nor currently in cooldown.
    #[must_use]
    pub fn available_keys(&self) -> usize {
        let state = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let now = Instant::now();
        state
            .entries
            .iter()
            .filter(|e| !e.disabled && e.cooldown_until.is_none_or(|until| now >= until))
            .count()
    }

    /// Return masked display representations for all keys in this pool.
    #[must_use]
    pub fn masked_keys(&self) -> Vec<String> {
        let state = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.entries.iter().map(|e| e.masked.clone()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_robin_rotates_and_filters_empty_and_duplicate_keys() {
        let pool = MultiKeyPool::new(
            "test_provider",
            vec![
                "   ".to_string(),
                "sk-test-alpha-1111".to_string(),
                "sk-test-beta-2222".to_string(),
                "sk-test-alpha-1111".to_string(),
                "sk-test-gamma-3333".to_string(),
            ],
            Duration::from_secs(30),
            Duration::from_secs(300),
        );

        assert_eq!(pool.total_keys(), 3);
        assert_eq!(pool.available_keys(), 3);

        let order1: Vec<usize> = pool
            .acquire_all_healthy_order()
            .into_iter()
            .map(|l| l.index)
            .collect();
        assert_eq!(order1, vec![0, 1, 2]);

        let order2: Vec<usize> = pool
            .acquire_all_healthy_order()
            .into_iter()
            .map(|l| l.index)
            .collect();
        assert_eq!(order2, vec![1, 2, 0]);

        let order3: Vec<usize> = pool
            .acquire_all_healthy_order()
            .into_iter()
            .map(|l| l.index)
            .collect();
        assert_eq!(order3, vec![2, 0, 1]);
    }

    #[test]
    fn rate_limit_quota_and_auth_failures_update_availability() {
        let pool = MultiKeyPool::new(
            "test_provider",
            vec![
                "nim-test-secret-one-1111".to_string(),
                "nim-test-secret-two-2222".to_string(),
                "nim-test-secret-three-3333".to_string(),
            ],
            Duration::from_secs(60),
            Duration::from_secs(600),
        );

        // 429 rate limit puts key 0 in cooldown
        pool.record_failure(0, KeyFailureKind::RateLimited, "HTTP 429");
        assert_eq!(pool.available_keys(), 2);
        let healthy: Vec<usize> = pool
            .acquire_all_healthy_order()
            .into_iter()
            .map(|l| l.index)
            .collect();
        assert_eq!(healthy, vec![1, 2]);

        // 402 quota exhaustion puts key 1 in cooldown
        pool.record_failure(1, KeyFailureKind::QuotaExhausted, "HTTP 402");
        assert_eq!(pool.available_keys(), 1);
        let healthy2: Vec<usize> = pool
            .acquire_all_healthy_order()
            .into_iter()
            .map(|l| l.index)
            .collect();
        assert_eq!(healthy2, vec![2]);

        // 401 auth error disables key 2 permanently for session
        pool.record_failure(2, KeyFailureKind::AuthError, "HTTP 401");
        assert_eq!(pool.available_keys(), 0);
        assert!(pool.acquire_all_healthy_order().is_empty());

        // Recording success on key 0 clears its cooldown
        pool.record_success(0);
        assert_eq!(pool.available_keys(), 1);
    }

    #[test]
    fn cooldown_expiry_restores_key_automatically() {
        let pool = MultiKeyPool::new(
            "test_provider",
            vec!["AIzaTestKey1234567890".to_string()],
            Duration::from_millis(25),
            Duration::from_secs(60),
        );

        pool.record_failure(0, KeyFailureKind::RateLimited, "429");
        assert_eq!(pool.available_keys(), 0);
        assert!(pool.acquire_all_healthy_order().is_empty());

        std::thread::sleep(Duration::from_millis(40));
        assert_eq!(pool.available_keys(), 1);
        let leases = pool.acquire_all_healthy_order();
        assert_eq!(leases.len(), 1);
        assert_eq!(leases[0].index, 0);
    }

    #[test]
    fn key_masking_hides_secret_in_debug_and_masked_list() {
        let secret = "nim-test-SUPERSECRETVALUE9876543210";
        let pool = MultiKeyPool::new(
            "nvidia_nim",
            vec![secret.to_string()],
            Duration::from_secs(10),
            Duration::from_secs(60),
        );

        let pool_dbg = format!("{pool:?}");
        assert!(!pool_dbg.contains(secret));
        assert!(!pool_dbg.contains("SUPERSECRET"));

        let leases = pool.acquire_all_healthy_order();
        let lease_dbg = format!("{:?}", leases[0]);
        assert!(!lease_dbg.contains(secret));
        assert!(!lease_dbg.contains("SUPERSECRET"));
        assert!(!pool.masked_keys()[0].contains("SUPERSECRET"));
    }

    #[test]
    fn replace_keys_sanitizes_quotes_resets_cursor_and_recovers_disabled_slots() {
        let pool = MultiKeyPool::new(
            "gemini",
            vec![
                " \"AQ.TestKey1234\" ".to_string(),
                " 'AIzaTest1234' ".to_string(),
                "AQ.TestKey1234".to_string(),
                "  \"\"  ".to_string(),
            ],
            Duration::from_secs(60),
            Duration::from_secs(300),
        );
        assert_eq!(pool.total_keys(), 2);

        let initial = pool.acquire_all_healthy_order();
        assert_eq!(initial[0].secret, "AQ.TestKey1234");
        assert_eq!(initial[1].secret, "AIzaTest1234");

        // Disable key 0 (401) and cool down key 1 (429).
        pool.record_failure(0, KeyFailureKind::AuthError, "HTTP 401");
        pool.record_failure(1, KeyFailureKind::RateLimited, "HTTP 429");
        assert_eq!(pool.available_keys(), 0);
        assert!(pool.acquire_all_healthy_order().is_empty());

        // Hot-reload replacement restores availability and resets next_index to 0.
        pool.replace_keys(vec![
            " 'AQ.TestKey1234' ".to_string(),
            " \"AIzaTest9999\" ".to_string(),
        ]);
        assert_eq!(pool.total_keys(), 2);
        assert_eq!(pool.available_keys(), 2);

        let reloaded = pool.acquire_all_healthy_order();
        assert_eq!(reloaded.len(), 2);
        assert_eq!(reloaded[0].index, 0);
        assert_eq!(reloaded[0].secret, "AQ.TestKey1234");
        assert_eq!(reloaded[1].secret, "AIzaTest9999");
    }
}

