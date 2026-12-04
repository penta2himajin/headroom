//! Cache-mode prefix tracking: freeze the provider prompt-cache prefix,
//! compress only the newest delta (the Python proxy's "cache" mode).

use std::collections::HashMap;

use serde_json::Value;

/// Append one length-prefixed, NUL-terminated component to a hash input.
///
/// Session identity is security/behavior-critical cache state: plain string
/// concatenation makes `("ab", "c")` collide with `("a", "bc")`. The length
/// prefix makes every component boundary unambiguous even when user content
/// contains NUL bytes or separators.
fn push_len_prefixed(material: &mut String, part: &str) {
    material.push_str(&part.len().to_string());
    material.push(':');
    material.push_str(part);
    material.push('\0');
}

fn append_system_value(parts: &mut Vec<String>, system: &Value) {
    match system {
        Value::String(s) => parts.push(s.clone()),
        Value::Array(blocks) => {
            for block in blocks {
                if let Some(text) = block.get("text").and_then(Value::as_str) {
                    parts.push(text.to_string());
                }
            }
        }
        _ => {}
    }
}

fn message_text_parts(message: &Value) -> Vec<String> {
    match message.get("content") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(blocks)) => blocks
            .iter()
            .filter_map(|block| block.get("text").and_then(Value::as_str).map(str::to_string))
            .collect(),
        _ => Vec::new(),
    }
}

/// Derive the fallback session key from the stable conversation identity.
///
/// The key folds the provider top-level `system` prompt and ONLY the leading
/// contiguous run of `role == "system"` messages. Claude Code and similar
/// clients interleave later system-reminder turns into the message history;
/// those are conversation content, not identity, and must not rotate the
/// session id (#188 / #2085).
pub fn session_key(body: &Value) -> String {
    let mut parts = Vec::new();
    if let Some(system) = body.get("system") {
        append_system_value(&mut parts, system);
    }
    if let Some(Value::Array(messages)) = body.get("messages") {
        for message in messages {
            if message.get("role").and_then(Value::as_str) == Some("system") {
                parts.extend(message_text_parts(message));
            } else {
                break;
            }
        }
    }
    let mut material = String::new();
    for part in &parts {
        push_len_prefixed(&mut material, part);
    }
    headroom_core::ccr::ccr_hash(&material)
}

/// Drop comparison-only transport annotations from a message before
/// fingerprinting. Clients move cache breakpoints between turns; that is not
/// a semantic rewrite of the conversation.
fn canonical_for_fingerprint(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for key in keys {
                if key == "cache_control" || key == "cachePoint" {
                    continue;
                }
                out.insert(key.clone(), canonical_for_fingerprint(&map[key]));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonical_for_fingerprint).collect()),
        _ => value.clone(),
    }
}

fn canonical_string(value: &Value) -> String {
    serde_json::to_string(&canonical_for_fingerprint(value)).unwrap_or_default()
}

/// Stable fingerprint for one original client message.
pub fn message_fingerprint(message: &Value) -> String {
    let canonical = canonical_string(message);
    let mut material = String::new();
    push_len_prefixed(&mut material, &canonical);
    headroom_core::ccr::ccr_hash(&material)
}

/// Fingerprint every message in order. These hashes are compare-only lineage
/// keys; request bytes are never reconstructed from them.
pub fn message_fingerprints(messages: &[Value]) -> Vec<String> {
    messages.iter().map(message_fingerprint).collect()
}

fn is_prefix_or_equal(previous: &[String], incoming: &[String]) -> bool {
    previous.len() <= incoming.len()
        && previous.iter().zip(incoming.iter()).all(|(a, b)| a == b)
}

/// Per-session state retained for the legacy scalar API.
#[derive(Debug, Clone)]
pub struct SessionState {
    pub frozen_messages: usize,
    pub last_seen_ms: i64,
}

/// The plan for one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrozenPlan {
    pub freeze_message_count: usize,
}

#[derive(Debug, Clone)]
struct LineageState {
    hashes: Vec<String>,
    frozen_messages: usize,
    last_seen_ms: i64,
}

/// Prefix-cache state for one conversation lineage.
///
/// A lineage is defined by the original client message sequence. When a later
/// request append-only extends that sequence the tracker is reused; rewritten
/// or divergent histories get their own tracker rather than cross-poisoning
/// the frozen prefix count.
#[derive(Debug, Clone)]
pub struct PrefixCacheTracker {
    lineages: Vec<LineageState>,
    overflow: Option<LineageState>,
    max_lineages: usize,
}

impl PrefixCacheTracker {
    pub fn new(max_lineages: usize) -> Self {
        Self { lineages: Vec::new(), overflow: None, max_lineages }
    }

    fn evict_expired(&mut self, now_ms: i64, ttl_ms: i64) {
        self.lineages.retain(|lineage| now_ms - lineage.last_seen_ms < ttl_ms);
        if self
            .overflow
            .as_ref()
            .map(|lineage| now_ms - lineage.last_seen_ms >= ttl_ms)
            .unwrap_or(false)
        {
            self.overflow = None;
        }
    }

    fn resolve_state(
        state: &mut LineageState,
        hashes: &[String],
        now_ms: i64,
    ) -> FrozenPlan {
        let freeze = state.frozen_messages.min(hashes.len());
        state.hashes = hashes.to_vec();
        state.frozen_messages = hashes.len();
        state.last_seen_ms = now_ms;
        FrozenPlan { freeze_message_count: freeze }
    }

    /// Resolve the freeze plan for one fingerprinted message history.
    pub fn resolve_hashes(
        &mut self,
        hashes: &[String],
        now_ms: i64,
        session_ttl_ms: i64,
    ) -> FrozenPlan {
        self.evict_expired(now_ms, session_ttl_ms);

        if self.max_lineages == 0 {
            if self.lineages.is_empty() {
                self.lineages.push(LineageState {
                    hashes: Vec::new(),
                    frozen_messages: 0,
                    last_seen_ms: now_ms,
                });
            }
            return Self::resolve_state(&mut self.lineages[0], hashes, now_ms);
        }

        let mut best: Option<usize> = None;
        for (idx, lineage) in self.lineages.iter().enumerate() {
            if !is_prefix_or_equal(&lineage.hashes, hashes) {
                continue;
            }
            let better = best
                .map(|best_idx| lineage.hashes.len() > self.lineages[best_idx].hashes.len())
                .unwrap_or(true);
            if better {
                best = Some(idx);
            }
        }
        if let Some(idx) = best {
            return Self::resolve_state(&mut self.lineages[idx], hashes, now_ms);
        }

        if self.lineages.len() < self.max_lineages {
            self.lineages.push(LineageState {
                hashes: hashes.to_vec(),
                frozen_messages: hashes.len(),
                last_seen_ms: now_ms,
            });
            return FrozenPlan { freeze_message_count: 0 };
        }

        // At the cap new divergent histories share one overflow lineage. The
        // established lineages are never evicted, so a fan-out storm cannot
        // destroy already-warm conversations.
        match self.overflow.as_mut() {
            Some(state) if is_prefix_or_equal(&state.hashes, hashes) => {
                Self::resolve_state(state, hashes, now_ms)
            }
            Some(state) => {
                state.hashes = hashes.to_vec();
                state.frozen_messages = hashes.len();
                state.last_seen_ms = now_ms;
                FrozenPlan { freeze_message_count: 0 }
            }
            None => {
                self.overflow = Some(LineageState {
                    hashes: hashes.to_vec(),
                    frozen_messages: hashes.len(),
                    last_seen_ms: now_ms,
                });
                FrozenPlan { freeze_message_count: 0 }
            }
        }
    }

    /// Number of established non-overflow lineages (test/diagnostic support).
    pub fn lineage_count(&self) -> usize {
        self.lineages.len()
    }
}

impl Default for PrefixCacheTracker {
    fn default() -> Self {
        Self::new(default_max_lineages())
    }
}

fn default_max_lineages() -> usize {
    std::env::var("HEADROOM_MAX_LINEAGES_PER_SESSION")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(32)
}

#[derive(Default)]
struct SessionLineages {
    scalar: Option<SessionState>,
    prefix: Option<PrefixCacheTracker>,
}

/// Session tracker with TTL-based expiry.
#[derive(Default)]
pub struct SessionTracker {
    sessions: std::sync::Mutex<HashMap<String, SessionLineages>>,
}

const MAX_SESSIONS: usize = 1000;

impl SessionTracker {
    pub fn new() -> Self {
        Self::default()
    }

    fn evict_overflow(sessions: &mut HashMap<String, SessionLineages>) {
        if sessions.len() <= MAX_SESSIONS {
            return;
        }
        let mut by_age: Vec<(String, i64)> = sessions
            .iter()
            .map(|(key, entry)| {
                let seen = entry
                    .scalar
                    .as_ref()
                    .map(|state| state.last_seen_ms)
                    .or_else(|| {
                        entry.prefix.as_ref().and_then(|prefix| {
                            prefix
                                .lineages
                                .iter()
                                .map(|lineage| lineage.last_seen_ms)
                                .max()
                        })
                    })
                    .unwrap_or(0);
                (key.clone(), seen)
            })
            .collect();
        by_age.sort_by_key(|(_, seen)| *seen);
        for (key, _) in by_age.into_iter().take(sessions.len() - MAX_SESSIONS) {
            sessions.remove(&key);
        }
    }

    /// Legacy scalar resolution retained for callers that do not expose the
    /// original message bodies. New code should use `resolve_with_messages`.
    pub fn resolve(
        &self,
        key: &str,
        messages_len: usize,
        now_ms: i64,
        session_ttl_ms: i64,
    ) -> FrozenPlan {
        let mut sessions = self.sessions.lock().unwrap();
        Self::evict_overflow(&mut sessions);
        let entry = sessions.entry(key.to_string()).or_default();
        let plan = match entry.scalar.as_ref() {
            Some(state) if now_ms - state.last_seen_ms < session_ttl_ms => FrozenPlan {
                freeze_message_count: state.frozen_messages.min(messages_len),
            },
            _ => FrozenPlan { freeze_message_count: 0 },
        };
        entry.scalar = Some(SessionState { frozen_messages: messages_len, last_seen_ms: now_ms });
        plan
    }

    /// Resolve the freeze plan using original client messages as lineage
    /// fingerprints. This is the #2085-safe path for parallel conversations
    /// that share a fallback session id.
    pub fn resolve_with_messages(
        &self,
        key: &str,
        messages: &[Value],
        now_ms: i64,
        session_ttl_ms: i64,
    ) -> FrozenPlan {
        let hashes = message_fingerprints(messages);
        self.resolve_with_fingerprints(key, &hashes, now_ms, session_ttl_ms)
    }

    /// Resolve with precomputed message fingerprints.
    pub fn resolve_with_fingerprints(
        &self,
        key: &str,
        hashes: &[String],
        now_ms: i64,
        session_ttl_ms: i64,
    ) -> FrozenPlan {
        let mut sessions = self.sessions.lock().unwrap();
        Self::evict_overflow(&mut sessions);
        let entry = sessions.entry(key.to_string()).or_default();
        let tracker = entry
            .prefix
            .get_or_insert_with(|| PrefixCacheTracker::new(default_max_lineages()));
        tracker.resolve_hashes(hashes, now_ms, session_ttl_ms)
    }

    /// Number of established lineages for one session key (test/diagnostic
    /// support).
    pub fn lineage_count(&self, key: &str) -> usize {
        let sessions = self.sessions.lock().unwrap();
        sessions
            .get(key)
            .and_then(|entry| entry.prefix.as_ref())
            .map(PrefixCacheTracker::lineage_count)
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn body() -> Value {
        json!({
            "system": "sys",
            "messages": [
                {"role": "user", "content": "hello"},
            ]
        })
    }

    fn msg(text: &str) -> Value {
        json!({"role": "user", "content": text})
    }

    #[test]
    fn leading_system_only_identity() {
        let base = json!({
            "system": "top",
            "messages": [
                {"role": "system", "content": "lead one"},
                {"role": "system", "content": [{"type": "text", "text": "lead two"}]},
                {"role": "user", "content": "hello"},
                {"role": "system", "content": "mid-conversation reminder"},
            ]
        });
        let mut later = base.clone();
        later["messages"][3]["content"] = json!("a different reminder");
        assert_eq!(session_key(&base), session_key(&later));

        let mut changed_leading = base.clone();
        changed_leading["messages"][0]["content"] = json!("changed leading");
        assert_ne!(session_key(&base), session_key(&changed_leading));
    }

    #[test]
    fn session_key_is_separator_safe() {
        let ab_c = json!({
            "system": "ab",
            "messages": [{"role": "system", "content": "c"}, {"role": "user", "content": "x"}]
        });
        let a_bc = json!({
            "system": "a",
            "messages": [{"role": "system", "content": "bc"}, {"role": "user", "content": "x"}]
        });
        assert_ne!(session_key(&ab_c), session_key(&a_bc));
    }

    #[test]
    fn freeze_previous_prefix() {
        let tracker = SessionTracker::new();
        let key = session_key(&body());
        assert_eq!(tracker.resolve(&key, 2, 0, 600_000).freeze_message_count, 0);
        assert_eq!(tracker.resolve(&key, 4, 10, 600_000).freeze_message_count, 2);
        assert_eq!(tracker.resolve(&key, 3, 20, 600_000).freeze_message_count, 3);
    }

    #[test]
    fn ttl_expiry_resets() {
        let tracker = SessionTracker::new();
        let key = session_key(&body());
        assert_eq!(tracker.resolve(&key, 2, 0, 600_000).freeze_message_count, 0);
        assert_eq!(tracker.resolve(&key, 4, 10, 600_000).freeze_message_count, 2);
        assert_eq!(tracker.resolve(&key, 6, 700_000, 600_000).freeze_message_count, 0);
    }

    #[test]
    fn append_only_history_reuses_lineage() {
        let tracker = SessionTracker::new();
        let key = "same-session";
        let first = vec![msg("one"), msg("two")];
        let mut second = first.clone();
        second.push(msg("three"));
        assert_eq!(tracker.resolve_with_messages(key, &first, 0, 600_000).freeze_message_count, 0);
        assert_eq!(tracker.resolve_with_messages(key, &second, 1, 600_000).freeze_message_count, 2);
        assert_eq!(tracker.lineage_count(key), 1);
    }

    #[test]
    fn parallel_subagents_do_not_poison_each_other() {
        let tracker = SessionTracker::new();
        let key = "same-model-and-system";
        let a1 = vec![msg("shared system-ish first"), msg("agent A task")];
        let b1 = vec![msg("shared system-ish first"), msg("agent B task")];
        let mut a2 = a1.clone();
        a2.push(msg("agent A result"));
        let mut b2 = b1.clone();
        b2.push(msg("agent B result"));

        assert_eq!(tracker.resolve_with_messages(key, &a1, 0, 600_000).freeze_message_count, 0);
        assert_eq!(tracker.resolve_with_messages(key, &b1, 1, 600_000).freeze_message_count, 0);
        assert_eq!(tracker.resolve_with_messages(key, &a2, 2, 600_000).freeze_message_count, 2);
        assert_eq!(tracker.resolve_with_messages(key, &b2, 3, 600_000).freeze_message_count, 2);
        assert_eq!(tracker.lineage_count(key), 2);
    }

    #[test]
    fn rewritten_history_starts_new_lineage() {
        let tracker = SessionTracker::new();
        let key = "rewritten";
        let original = vec![msg("one"), msg("two"), msg("three")];
        let compacted = vec![msg("one"), msg("summary")];
        assert_eq!(tracker.resolve_with_messages(key, &original, 0, 600_000).freeze_message_count, 0);
        assert_eq!(tracker.resolve_with_messages(key, &compacted, 1, 600_000).freeze_message_count, 0);
        assert_eq!(tracker.lineage_count(key), 2);
    }

    #[test]
    fn cache_control_move_does_not_rewrite_lineage() {
        let tracker = SessionTracker::new();
        let key = "cache-control";
        let first = vec![json!({"role":"user","content":[{"type":"text","text":"x","cache_control":{"type":"ephemeral"}}]})];
        let second = vec![
            json!({"role":"user","content":[{"type":"text","text":"x"}]}),
            msg("next"),
        ];
        tracker.resolve_with_messages(key, &first, 0, 600_000);
        assert_eq!(tracker.resolve_with_messages(key, &second, 1, 600_000).freeze_message_count, 1);
        assert_eq!(tracker.lineage_count(key), 1);
    }

    #[test]
    fn cap_uses_overflow_without_evicting_established_lineages() {
        let mut tracker = PrefixCacheTracker::new(2);
        let fp = |s: &str| vec![s.to_string()];
        tracker.resolve_hashes(&fp("a"), 0, 600_000);
        tracker.resolve_hashes(&fp("b"), 1, 600_000);
        tracker.resolve_hashes(&fp("c"), 2, 600_000);
        tracker.resolve_hashes(&fp("d"), 3, 600_000);
        assert_eq!(tracker.lineage_count(), 2);
        assert_eq!(tracker.resolve_hashes(&["a".into(), "a next".into()], 4, 600_000).freeze_message_count, 1);
    }

    #[test]
    fn zero_cap_disables_splitting() {
        let mut tracker = PrefixCacheTracker::new(0);
        let a = vec!["a".to_string()];
        let b = vec!["b".to_string()];
        assert_eq!(tracker.resolve_hashes(&a, 0, 600_000).freeze_message_count, 0);
        assert_eq!(tracker.resolve_hashes(&b, 1, 600_000).freeze_message_count, 1);
        assert_eq!(tracker.lineage_count(), 1);
    }
}
