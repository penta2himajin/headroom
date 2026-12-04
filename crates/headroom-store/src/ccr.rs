//! CCR (Compress-Cache-Retrieve) store: the hash -> original map.
//!
//! Wire-compatible with the Python headroom's `~/.headroom/ccr_store.db`:
//! same SQLite schema, same JSON entry blob, same purge discipline, so a
//! store written by either implementation is readable by the other.

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rusqlite::Connection;
use serde::{Deserialize, Serialize};

use crate::retrieve::RetrieveOutcome;

/// Default TTL: 30 minutes (session-scale), matches Python DEFAULT_CCR_TTL_SECONDS.
pub const DEFAULT_TTL_SECONDS: u64 = 1800;
/// Lower bound for any configured TTL (#258, #4561).
pub const MIN_TTL_SECONDS: u64 = 60;
/// Upper bound for any configured TTL: 30 days.
pub const MAX_TTL_SECONDS: u64 = 86_400 * 30;
/// Default capacity, matches Python CCRConfig.store_max_entries.
pub const DEFAULT_MAX_ENTRIES: usize = 1000;

/// Keep recently-expired rows long enough for retrieval to report
/// [RetrieveOutcome::Expired]; only ancient rows are purged on open.
const EXPIRED_RETENTION_GRACE_SECONDS: f64 = 24.0 * 60.0 * 60.0;

/// Clamp a TTL (seconds) into the supported window so a misconfigured env
/// var can never produce a sub-minute or multi-year TTL (#258, #4561).
pub fn clamp_ttl(ttl: u64) -> u64 {
    ttl.clamp(MIN_TTL_SECONDS, MAX_TTL_SECONDS)
}

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS ccr_entries (
    hash TEXT PRIMARY KEY,
    entry_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    ttl INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ccr_expiry_deadline
    ON ccr_entries (created_at + ttl);
";

/// Error type for store operations. All operations are fail-open by design:
/// callers treat errors as "miss" and never propagate compression failures.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("ambiguous id prefix: matches multiple rows ({0})")]
    Ambiguous(String),
}

/// A stored entry. Field names mirror the Python `CompressionEntry` dataclass
/// so the JSON blob in the DB is interchangeable.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CompressionEntry {
    pub hash: String,
    pub original_content: String,
    pub compressed_content: String,
    #[serde(default)]
    pub original_tokens: i64,
    #[serde(default)]
    pub compressed_tokens: i64,
    #[serde(default)]
    pub original_item_count: Option<i64>,
    #[serde(default)]
    pub compressed_item_count: Option<i64>,
    #[serde(default)]
    pub tool_name: Option<String>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub query_context: Option<String>,
    pub created_at: f64,
    #[serde(default = "default_ttl")]
    pub ttl: u64,
    #[serde(default)]
    pub tool_signature_hash: Option<String>,
    #[serde(default)]
    pub compression_strategy: Option<String>,
    #[serde(default)]
    pub retrieval_count: i64,
    #[serde(default)]
    pub search_queries: Vec<String>,
    #[serde(default)]
    pub last_accessed: Option<f64>,
}

fn default_ttl() -> u64 {
    DEFAULT_TTL_SECONDS
}

/// Where the store lives.
#[derive(Debug, Clone)]
pub struct StoreConfig {
    /// SQLite path. None => HEADROOM_CCR_SQLITE_PATH or ~/.headroom/ccr_store.db.
    pub path: Option<PathBuf>,
    pub ttl: u64,
    pub max_entries: usize,
}

/// Store counters for diagnostics (entries, capacity, effective TTL).
#[derive(Debug, Clone, Serialize)]
pub struct CcrStoreStats {
    pub entries: usize,
    pub max_entries: usize,
    pub ttl_secs: u64,
}

impl Default for StoreConfig {
    fn default() -> Self {
        Self {
            path: None,
            ttl: env_ttl(),
            max_entries: DEFAULT_MAX_ENTRIES,
        }
    }
}

/// Configured TTL from `HEADROOM_CCR_TTL_SECONDS`, clamped to
/// [MIN_TTL_SECONDS, MAX_TTL_SECONDS]. Unset or unparseable values fall
/// back to the default (#258, #4561).
fn env_ttl() -> u64 {
    std::env::var("HEADROOM_CCR_TTL_SECONDS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(clamp_ttl)
        .unwrap_or(DEFAULT_TTL_SECONDS)
}

impl StoreConfig {
    fn resolve_path(&self) -> PathBuf {
        if let Some(p) = &self.path {
            return p.clone();
        }
        if let Ok(p) = std::env::var("HEADROOM_CCR_SQLITE_PATH") {
            if !p.is_empty() {
                return PathBuf::from(p);
            }
        }
        let dir = std::env::var("HEADROOM_WORKSPACE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| default_workspace_dir());
        dir.join("ccr_store.db")
    }
}

/// ~/.headroom (Linux default workspace).
pub fn default_workspace_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    Path::new(&home).join(".headroom")
}

fn now_unix() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// SQLite-backed CCR store. One connection guarded by a mutex; the Python
/// service runs WAL so cross-process concurrent access is safe.
pub struct CompressionStore {
    conn: std::sync::Mutex<Connection>,
    ttl: u64,
    max_entries: usize,
    #[allow(dead_code)]
    path: PathBuf,
}

struct OriginalSpec<'a> {
    hash: &'a str,
    original: &'a str,
    compressed: &'a str,
    original_tokens: i64,
    compressed_tokens: i64,
    tool_name: Option<&'a str>,
    strategy: Option<&'a str>,
}

impl CompressionStore {
    /// Open (creating if needed) the store. Applies WAL + busy_timeout, sets
    /// 0600 perms on a fresh file, and purges only long-expired rows so a
    /// recently-expired entry can still be reported as [RetrieveOutcome::Expired].
    pub fn open(config: &StoreConfig) -> Result<Self, StoreError> {
        let path = config.resolve_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let fresh = !path.exists();
        let conn = Connection::open(&path)?;
        conn.busy_timeout(Duration::from_millis(5000))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        if fresh {
            let _ = set_private_perms(&path);
        } else {
            // Keep perms tight even for pre-existing files (best effort).
            let _ = set_private_perms(&path);
        }
        conn.execute_batch(SCHEMA)?;
        let store = Self {
            conn: std::sync::Mutex::new(conn),
            ttl: clamp_ttl(config.ttl),
            max_entries: config.max_entries,
            path,
        };
        store.purge_ancient_expired()?;
        Ok(store)
    }

    /// In-memory store (HEADROOM_STATELESS / tests).
    pub fn open_memory() -> Result<Self, StoreError> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch(SCHEMA)?;
        Ok(Self {
            conn: std::sync::Mutex::new(conn),
            ttl: DEFAULT_TTL_SECONDS,
            max_entries: DEFAULT_MAX_ENTRIES,
            path: PathBuf::from(":memory:"),
        })
    }

    /// Store an original under `hash_key`. Refuses bare CCR markers (the
    /// Python store does the same — never stash a placeholder as an original).
    /// Hashes are normalized to lowercase on write so lookups are
    /// case-insensitive regardless of what the caller emitted.
    pub fn store(&self, entry: CompressionEntry) -> Result<String, StoreError> {
        let mut entry = entry;
        entry.hash = entry.hash.to_lowercase();
        if entry.original_content.contains("<<ccr:") && is_bare_marker(&entry.original_content) {
            return Ok(entry.hash);
        }
        let json =
            serde_json::to_string(&entry).map_err(|e| StoreError::Io(std::io::Error::other(e)))?;
        let conn = self.conn.lock().unwrap();
        let existed = conn
            .query_row(
                "SELECT 1 FROM ccr_entries WHERE hash = ?1",
                rusqlite::params![entry.hash],
                |_| Ok(()),
            )
            .is_ok();
        // Clamp before the u64 -> i64 cast so a huge TTL can never wrap
        // negative and make the row look perpetually expired.
        let ttl_i64 = i64::try_from(entry.ttl).unwrap_or(i64::MAX);
        conn.execute(
            "INSERT INTO ccr_entries (hash, entry_json, created_at, ttl) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(hash) DO UPDATE SET entry_json=?2, created_at=?3, ttl=?4",
            rusqlite::params![entry.hash, json, entry.created_at, ttl_i64],
        )?;
        self.enforce_capacity(&conn, &entry.hash, !existed)?;
        Ok(entry.hash)
    }

    /// Convenience: store with defaults, computing the hash from the original.
    pub fn store_original(
        &self,
        original: &str,
        compressed: &str,
        original_tokens: i64,
        compressed_tokens: i64,
        tool_name: Option<&str>,
        strategy: Option<&str>,
    ) -> Result<String, StoreError> {
        let hash = crate::hash::ccr_hash(original);
        self.store_original_inner(OriginalSpec {
            hash: &hash,
            original,
            compressed,
            original_tokens,
            compressed_tokens,
            tool_name,
            strategy,
        })
    }

    /// Store an original under an explicit hash key. This is used by native
    /// compression paths that emit opaque blob references before the full
    /// 24-char content hash is known. The key is normalized to lowercase.
    pub fn store_original_with_hash(
        &self,
        explicit_hash: &str,
        original: &str,
        compressed_preview: Option<&str>,
        tool_name: Option<&str>,
    ) -> Result<String, StoreError> {
        self.store_original_inner(OriginalSpec {
            hash: explicit_hash,
            original,
            compressed: compressed_preview.unwrap_or(""),
            original_tokens: 0,
            compressed_tokens: 0,
            tool_name,
            strategy: None,
        })
    }

    fn store_original_inner(&self, spec: OriginalSpec<'_>) -> Result<String, StoreError> {
        let OriginalSpec {
            hash,
            original,
            compressed,
            original_tokens,
            compressed_tokens,
            tool_name,
            strategy,
        } = spec;
        let hash = hash.to_lowercase();
        let entry = CompressionEntry {
            hash: hash.clone(),
            original_content: original.to_string(),
            compressed_content: compressed.to_string(),
            original_tokens,
            compressed_tokens,
            original_item_count: None,
            compressed_item_count: None,
            tool_name: tool_name.map(|s| s.to_string()),
            tool_call_id: None,
            query_context: None,
            created_at: now_unix(),
            ttl: self.ttl,
            tool_signature_hash: None,
            compression_strategy: strategy.map(|s| s.to_string()),
            retrieval_count: 0,
            search_queries: Vec::new(),
            last_accessed: None,
        };
        self.store(entry)?;
        Ok(hash)
    }

    /// Retrieve by hash. Expired => delete + miss. Records access stats.
    /// Backward-compatible mapping over [Self::retrieve_outcome].
    pub fn retrieve(&self, hash: &str) -> Option<CompressionEntry> {
        match self.retrieve_outcome(hash) {
            RetrieveOutcome::Found(entry) => Some(*entry),
            RetrieveOutcome::Expired | RetrieveOutcome::Miss => None,
        }
    }

    /// Retrieve with a three-way outcome so callers can distinguish an
    /// expired entry from one that was never stored (#258).
    ///
    /// The key is lowercased, then matched exactly. If that misses and the
    /// key is 12..24 ASCII hex chars, a prefix range scan resolves it: the
    /// native SmartCrusher emits 12-char hashes (`ccr_hash12`) while
    /// `store_original` writes 24-char SHA-256 prefixes, so a short key
    /// addresses the 24-char entry it is a prefix of (the most recently
    /// stored match wins).
    pub fn retrieve_outcome(&self, hash: &str) -> RetrieveOutcome {
        let key = hash.trim().to_lowercase();
        let conn = self.conn.lock().unwrap();
        if let Some(row) = fetch_exact(&conn, &key) {
            return outcome_for(&conn, row);
        }
        if is_prefix_searchable_key(&key) {
            if let Some(row) = fetch_by_prefix(&conn, &key) {
                return outcome_for(&conn, row);
            }
        }
        RetrieveOutcome::Miss
    }

    /// The store's effective TTL in seconds (already clamped to
    /// [MIN_TTL_SECONDS, MAX_TTL_SECONDS]).
    pub fn effective_ttl_secs(&self) -> u64 {
        self.ttl
    }

    /// Snapshot of store counters (diagnostics/tests).
    pub fn stats(&self) -> Result<CcrStoreStats, StoreError> {
        Ok(CcrStoreStats {
            entries: self.len()?,
            max_entries: self.max_entries,
            ttl_secs: self.ttl,
        })
    }

    /// Delete all expired rows. This explicit maintenance operation is not
    /// used for rows that merely expired since the last process started;
    /// those must survive long enough for retrieval to report
    /// [RetrieveOutcome::Expired].
    pub fn purge_expired(&self) -> Result<usize, StoreError> {
        let conn = self.conn.lock().unwrap();
        let n = conn.execute(
            "DELETE FROM ccr_entries WHERE created_at + ttl < ?1",
            rusqlite::params![now_unix()],
        )?;
        Ok(n)
    }

    /// Delete rows whose expiry deadline is more than 24 hours in the past.
    fn purge_ancient_expired(&self) -> Result<usize, StoreError> {
        let conn = self.conn.lock().unwrap();
        let cutoff = now_unix() - EXPIRED_RETENTION_GRACE_SECONDS;
        let n = conn.execute(
            "DELETE FROM ccr_entries WHERE created_at + ttl < ?1",
            rusqlite::params![cutoff],
        )?;
        Ok(n)
    }

    /// Evict overflow: expired rows first, then oldest created_at.
    /// Never evicts the hash just stored, and only runs when a genuinely new
    /// key was inserted (re-storing an existing hash does not grow the
    /// table) (#180).
    fn enforce_capacity(
        &self,
        conn: &Connection,
        just_stored: &str,
        is_new_key: bool,
    ) -> Result<(), StoreError> {
        if !is_new_key {
            return Ok(());
        }
        let count: i64 = conn.query_row("SELECT COUNT(*) FROM ccr_entries", [], |r| r.get(0))?;
        if count as usize <= self.max_entries {
            return Ok(());
        }
        let excess = count as usize - self.max_entries;
        conn.execute(
            "DELETE FROM ccr_entries WHERE hash != ?1 AND hash IN (
                SELECT hash FROM ccr_entries WHERE hash != ?1
                ORDER BY
                    CASE WHEN created_at + ttl < ?3 THEN 0 ELSE 1 END,
                    created_at ASC,
                    hash ASC
                LIMIT ?2
            )",
            rusqlite::params![just_stored, excess as i64, now_unix()],
        )?;
        Ok(())
    }

    /// Number of live entries (diagnostics/tests).
    pub fn len(&self) -> Result<usize, StoreError> {
        let conn = self.conn.lock().unwrap();
        let n: i64 = conn.query_row("SELECT COUNT(*) FROM ccr_entries", [], |r| r.get(0))?;
        Ok(n as usize)
    }

    pub fn is_empty(&self) -> Result<bool, StoreError> {
        Ok(self.len()? == 0)
    }
}

fn is_bare_marker(text: &str) -> bool {
    let t = text.trim();
    t.starts_with("<<ccr:") && t.ends_with(">>") && !t[5..t.len() - 2].contains(' ')
        || t.starts_with("<<ccr:")
            && t.ends_with(">>")
            && t.matches(':').count() >= 1
            && t.lines().count() == 1
            && t.len() < 128
}

/// One row of the store: (stored hash, entry JSON, created_at, ttl).
type StoreRow = (String, String, f64, i64);

/// Exact lookup on the (lowercased) key.
fn fetch_exact(conn: &Connection, key: &str) -> Option<StoreRow> {
    conn.query_row(
        "SELECT hash, entry_json, created_at, ttl FROM ccr_entries WHERE hash = ?1",
        rusqlite::params![key],
        |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, f64>(2)?,
                row.get::<_, i64>(3)?,
            ))
        },
    )
    .ok()
}

/// A short key can prefix-match a longer stored hash (12-char SmartCrusher
/// hash -> 24-char stored key). Only ASCII hex keys are eligible so user
/// input never triggers a scan.
fn is_prefix_searchable_key(key: &str) -> bool {
    (12..=24).contains(&key.len()) && key.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Exclusive upper bound for a hex prefix range scan (`abc` -> `abd`).
/// All 'f' => no bound (every longer key with that prefix matches).
fn hex_upper_bound(prefix: &str) -> Option<String> {
    let mut chars = prefix.as_bytes().to_vec();
    for i in (0..chars.len()).rev() {
        match chars[i] {
            b'f' => chars[i] = b'0', // carry to the previous digit
            b'0'..=b'8' => {
                chars[i] += 1;
                return Some(String::from_utf8_lossy(&chars).into_owned());
            }
            b'9' => {
                chars[i] = b'a';
                return Some(String::from_utf8_lossy(&chars).into_owned());
            }
            b'a'..=b'e' => {
                chars[i] += 1;
                return Some(String::from_utf8_lossy(&chars).into_owned());
            }
            _ => return None,
        }
    }
    None
}

/// Prefix range scan (index-friendly: `hash >= ? AND hash < ?`). Picks the
/// most recently stored matching entry.
fn fetch_by_prefix(conn: &Connection, key: &str) -> Option<StoreRow> {
    let upper = hex_upper_bound(key);
    conn.query_row(
        "SELECT hash, entry_json, created_at, ttl FROM ccr_entries
         WHERE hash >= ?1 AND (?2 IS NULL OR hash < ?2)
           AND substr(hash, 1, length(?1)) = ?1
         ORDER BY created_at DESC, hash DESC
         LIMIT 1",
        rusqlite::params![key, upper],
        |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, f64>(2)?,
                row.get::<_, i64>(3)?,
            ))
        },
    )
    .ok()
}

/// Turn a stored row into a retrieval outcome: expired rows are deleted and
/// reported as [RetrieveOutcome::Expired]; live rows get their access
/// stats bumped (best effort).
fn outcome_for(conn: &Connection, row: StoreRow) -> RetrieveOutcome {
    let (stored_hash, json, created_at, ttl) = row;
    if now_unix() - created_at > ttl as f64 {
        let _ = conn.execute(
            "DELETE FROM ccr_entries WHERE hash = ?1",
            rusqlite::params![stored_hash],
        );
        return RetrieveOutcome::Expired;
    }
    // Field-filtered deserialization: unknown keys dropped by serde default.
    let mut entry: CompressionEntry = match serde_json::from_str(&json) {
        Ok(e) => e,
        Err(_) => return RetrieveOutcome::Miss,
    };
    // Update access stats (best effort).
    entry.retrieval_count += 1;
    entry.last_accessed = Some(now_unix());
    if let Ok(updated) = serde_json::to_string(&entry) {
        let _ = conn.execute(
            "UPDATE ccr_entries SET entry_json = ?2 WHERE hash = ?1",
            rusqlite::params![stored_hash, updated],
        );
    }
    RetrieveOutcome::Found(Box::new(entry))
}

#[cfg(unix)]
fn set_private_perms(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let mut perms = std::fs::metadata(path)?.permissions();
    perms.set_mode(0o600);
    std::fs::set_permissions(path, perms)
}

#[cfg(not(unix))]
fn set_private_perms(_path: &Path) -> std::io::Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(hash: &str, original: &str) -> CompressionEntry {
        CompressionEntry {
            hash: hash.to_string(),
            original_content: original.to_string(),
            compressed_content: "<<ccr:placeholder>>".to_string(),
            original_tokens: 100,
            compressed_tokens: 10,
            original_item_count: Some(10),
            compressed_item_count: Some(2),
            tool_name: Some("Bash".into()),
            tool_call_id: None,
            query_context: None,
            created_at: now_unix(),
            ttl: DEFAULT_TTL_SECONDS,
            tool_signature_hash: None,
            compression_strategy: Some("smart_crusher".into()),
            retrieval_count: 0,
            search_queries: vec![],
            last_accessed: None,
        }
    }

    #[test]
    fn store_and_retrieve_roundtrip() {
        let store = CompressionStore::open_memory().unwrap();
        let h = store
            .store_original(
                "original text",
                "compressed",
                10,
                2,
                Some("Bash"),
                Some("log"),
            )
            .unwrap();
        assert_eq!(h.len(), 24);
        let got = store.retrieve(&h).unwrap();
        assert_eq!(got.original_content, "original text");
        assert_eq!(got.retrieval_count, 1);
    }

    #[test]
    fn reopening_persistent_store_reports_recently_expired_as_expired() {
        let dir = std::env::temp_dir().join(format!(
            "headroom-ccr-{}-expired-reopen",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = StoreConfig {
            path: Some(dir.join("ccr.db")),
            ttl: MIN_TTL_SECONDS,
            max_entries: DEFAULT_MAX_ENTRIES,
        };
        {
            let store = CompressionStore::open(&cfg).unwrap();
            let mut e = entry("expiredpersist", "expired persistent payload");
            e.ttl = MIN_TTL_SECONDS;
            e.created_at = now_unix() - (MIN_TTL_SECONDS as f64 + 10.0);
            store.store(e).unwrap();
        }

        // A fresh process opening the same DB must still see the recently
        // expired row, so retrieval can distinguish Expired from Miss.
        let store = CompressionStore::open(&cfg).unwrap();
        assert!(matches!(
            store.retrieve_outcome("expiredpersist"),
            RetrieveOutcome::Expired
        ));
        // Observing Expired consumes the row; a second lookup is a real Miss.
        assert!(matches!(
            store.retrieve_outcome("expiredpersist"),
            RetrieveOutcome::Miss
        ));
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn store_original_with_explicit_12_char_hash_roundtrips() {
        let store = CompressionStore::open_memory().unwrap();
        let original = "opaque leaf blob payload";
        let explicit = crate::hash::ccr_hash12(original);
        assert_eq!(explicit.len(), 12);
        let returned = store
            .store_original_with_hash(
                &explicit.to_uppercase(),
                original,
                Some("opaque preview"),
                Some("SmartCrusher"),
            )
            .unwrap();
        assert_eq!(returned, explicit);
        let outcome = store.retrieve_outcome(&explicit);
        let RetrieveOutcome::Found(got) = outcome else {
            panic!("explicit hash entry must be found");
        };
        assert_eq!(got.hash, explicit);
        assert_eq!(got.original_content, original);
        assert_eq!(got.compressed_content, "opaque preview");
        assert_eq!(got.tool_name.as_deref(), Some("SmartCrusher"));
    }

    #[test]
    fn all_f_prefix_never_matches_nonhex_key() {
        let store = CompressionStore::open_memory().unwrap();
        store
            .store(entry("zzzzzzzzzzzzzzzzzzzzzzzz", "non-hex decoy"))
            .unwrap();
        // z sorts after f, so an unguarded range scan would return this row.
        assert!(matches!(
            store.retrieve_outcome("ffffffffffff"),
            RetrieveOutcome::Miss
        ));
    }

    #[test]
    fn expired_entry_is_miss() {
        let store = CompressionStore::open_memory().unwrap();
        let mut e = entry("abc123", "soon-gone");
        e.created_at = now_unix() - (DEFAULT_TTL_SECONDS as f64 + 10.0);
        store.store(e).unwrap();
        assert!(store.retrieve("abc123").is_none());
    }

    #[test]
    fn bare_marker_refused() {
        let store = CompressionStore::open_memory().unwrap();
        let mut e = entry("marker1", "<<ccr:deadbeef1234>>");
        e.original_content = "<<ccr:deadbeef1234,base64,4.5KB>>".to_string();
        store.store(e).unwrap();
        // Not stored as an original.
        assert!(store.retrieve("marker1").is_none());
    }

    #[test]
    fn capacity_evicts_oldest() {
        let cfg = StoreConfig {
            path: None,
            ttl: DEFAULT_TTL_SECONDS,
            max_entries: 3,
        };
        let store = CompressionStore {
            conn: std::sync::Mutex::new(Connection::open_in_memory().unwrap()),
            ttl: cfg.ttl,
            max_entries: cfg.max_entries,
            path: PathBuf::from(":memory:"),
        };
        store.conn.lock().unwrap().execute_batch(SCHEMA).unwrap();
        for i in 0..5 {
            let mut e = entry(&format!("h{i}"), "content");
            e.created_at = now_unix() + i as f64; // strictly increasing
            store.store(e).unwrap();
        }
        assert_eq!(store.len().unwrap(), 3);
        // Oldest two evicted.
        assert!(store.retrieve("h0").is_none());
        assert!(store.retrieve("h4").is_some());
    }

    #[test]
    fn capacity_evicts_expired_before_live_entries() {
        let store = CompressionStore {
            conn: std::sync::Mutex::new(Connection::open_in_memory().unwrap()),
            ttl: DEFAULT_TTL_SECONDS,
            max_entries: 2,
            path: PathBuf::from(":memory:"),
        };
        store.conn.lock().unwrap().execute_batch(SCHEMA).unwrap();

        let mut live_old = entry("liveold", "live but oldest");
        live_old.created_at = now_unix() - 1000.0;
        store.store(live_old).unwrap();

        let mut expired_newer = entry("expirednew", "expired but newer");
        expired_newer.ttl = MIN_TTL_SECONDS;
        expired_newer.created_at = now_unix() - 100.0;
        store.store(expired_newer).unwrap();

        store.store(entry("newlive", "new live")).unwrap();
        assert_eq!(store.len().unwrap(), 2);
        assert!(store.retrieve("expirednew").is_none());
        assert_eq!(
            store.retrieve("liveold").unwrap().original_content,
            "live but oldest"
        );
        assert_eq!(
            store.retrieve("newlive").unwrap().original_content,
            "new live"
        );
    }

    #[test]
    fn overwrite_in_place() {
        let store = CompressionStore::open_memory().unwrap();
        let mut e1 = entry("same", "v1");
        e1.created_at = now_unix();
        store.store(e1).unwrap();
        let e2 = entry("same", "v2");
        store.store(e2).unwrap();
        assert_eq!(store.len().unwrap(), 1);
        assert_eq!(store.retrieve("same").unwrap().original_content, "v2");
    }

    #[test]
    fn store_normalizes_hash_to_lowercase() {
        let store = CompressionStore::open_memory().unwrap();
        store.store(entry("DEADBEEFCAFE1234", "cased")).unwrap();
        // Lowercased key finds it after write normalization.
        let got = store.retrieve("deadbeefcafe1234").unwrap();
        assert_eq!(got.original_content, "cased");
        assert_eq!(got.hash, "deadbeefcafe1234");
        // Uppercase lookups are normalized too.
        assert!(store.retrieve("DEADBEEFCAFE1234").is_some());
    }

    #[test]
    fn retrieve_by_12_char_prefix_of_24_char_hash() {
        let store = CompressionStore::open_memory().unwrap();
        let h = store
            .store_original("payload for prefix", "<<ccr:x>>", 10, 2, None, None)
            .unwrap();
        assert_eq!(h.len(), 24);
        let short = h[..12].to_string();
        // SmartCrusher's 12-char hash resolves the 24-char stored entry.
        let got = store.retrieve(&short).unwrap();
        assert_eq!(got.original_content, "payload for prefix");
        assert_eq!(got.hash, h);
        // retrieve_outcome finds it too, and bumps stats on the real key.
        assert!(matches!(
            store.retrieve_outcome(&short),
            RetrieveOutcome::Found(_)
        ));
        // Non-hex or too-short keys never trigger the prefix scan.
        assert!(store.retrieve("zzzznotfound!").is_none());
        assert!(store.retrieve("short").is_none());
        // A valid 12-char hex key with no match is a plain miss.
        assert!(store.retrieve("000000000000").is_none());
    }

    #[test]
    fn prefix_match_prefers_most_recent() {
        let store = CompressionStore::open_memory().unwrap();
        let mut older = entry("aaaaaaaaaaaa111111111111", "older payload");
        older.created_at = now_unix() - 100.0;
        store.store(older).unwrap();
        store
            .store(entry("aaaaaaaaaaaa222222222222", "newer payload"))
            .unwrap();
        let got = store.retrieve("aaaaaaaaaaaa").unwrap();
        assert_eq!(got.original_content, "newer payload");
    }

    #[test]
    fn retrieve_outcome_distinguishes_expired_and_miss() {
        let store = CompressionStore::open_memory().unwrap();
        let mut e = entry("expired1", "soon-gone");
        e.created_at = now_unix() - (DEFAULT_TTL_SECONDS as f64 + 10.0);
        store.store(e).unwrap();
        let h = store
            .store_original("live", "<<ccr:x>>", 1, 1, None, None)
            .unwrap();
        assert!(matches!(
            store.retrieve_outcome("expired1"),
            RetrieveOutcome::Expired
        ));
        assert!(matches!(
            store.retrieve_outcome("neverstored"),
            RetrieveOutcome::Miss
        ));
        assert!(matches!(
            store.retrieve_outcome(&h),
            RetrieveOutcome::Found(_)
        ));
        // Backward-compatible retrieve(): both Expired and Miss map to None.
        assert!(store.retrieve("expired1").is_none());
        assert!(store.retrieve("neverstored").is_none());
        assert!(store.retrieve(&h).is_some());
    }

    #[test]
    fn ttl_env_var_honored_and_clamped() {
        // Only this test reads HEADROOM_CCR_TTL_SECONDS via default().
        std::env::set_var("HEADROOM_CCR_TTL_SECONDS", "3600");
        assert_eq!(StoreConfig::default().ttl, 3600);
        std::env::set_var("HEADROOM_CCR_TTL_SECONDS", "10");
        assert_eq!(StoreConfig::default().ttl, MIN_TTL_SECONDS); // clamped up
        std::env::set_var("HEADROOM_CCR_TTL_SECONDS", "999999999");
        assert_eq!(StoreConfig::default().ttl, MAX_TTL_SECONDS); // clamped down
        std::env::set_var("HEADROOM_CCR_TTL_SECONDS", "not-a-number");
        assert_eq!(StoreConfig::default().ttl, DEFAULT_TTL_SECONDS); // invalid -> default
        std::env::remove_var("HEADROOM_CCR_TTL_SECONDS");
        assert_eq!(StoreConfig::default().ttl, DEFAULT_TTL_SECONDS);
    }

    #[test]
    fn effective_ttl_and_stats() {
        let dir = std::env::temp_dir().join(format!("headroom-ccr-{}-ttl", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Below-minimum TTL is clamped on open.
        let cfg = StoreConfig {
            path: Some(dir.join("ccr.db")),
            ttl: 1,
            max_entries: 7,
        };
        let store = CompressionStore::open(&cfg).unwrap();
        assert_eq!(store.effective_ttl_secs(), MIN_TTL_SECONDS);
        store
            .store_original("x", "<<ccr:x>>", 1, 1, None, None)
            .unwrap();
        let stats = store.stats().unwrap();
        assert_eq!(stats.entries, 1);
        assert_eq!(stats.max_entries, 7);
        assert_eq!(stats.ttl_secs, MIN_TTL_SECONDS);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn huge_entry_ttl_never_wraps_negative() {
        let store = CompressionStore::open_memory().unwrap();
        let mut e = entry("bighttl", "big");
        e.ttl = u64::MAX;
        store.store(e).unwrap();
        // Must be stored (not instantly expired) and retrievable.
        assert!(store.retrieve("bighttl").is_some());
        let conn = store.conn.lock().unwrap();
        let ttl: i64 = conn
            .query_row(
                "SELECT ttl FROM ccr_entries WHERE hash = 'bighttl'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert!(ttl > 0, "stored ttl must never wrap negative, got {ttl}");
    }

    #[test]
    fn eviction_never_drops_the_just_stored_hash() {
        let cfg = StoreConfig {
            path: None,
            ttl: DEFAULT_TTL_SECONDS,
            max_entries: 3,
        };
        let store = CompressionStore {
            conn: std::sync::Mutex::new(Connection::open_in_memory().unwrap()),
            ttl: cfg.ttl,
            max_entries: cfg.max_entries,
            path: PathBuf::from(":memory:"),
        };
        store.conn.lock().unwrap().execute_batch(SCHEMA).unwrap();
        let mut a = entry("aaa", "a");
        a.created_at = now_unix() - 50.0;
        store.store(a).unwrap();
        let mut b = entry("bbb", "b");
        b.created_at = now_unix() - 40.0;
        store.store(b).unwrap();
        let mut c = entry("ccc", "c");
        c.created_at = now_unix() - 30.0;
        store.store(c).unwrap();
        assert_eq!(store.len().unwrap(), 3);

        // Re-storing an existing hash at capacity: no eviction at all, and
        // the re-stored (oldest) entry survives (#180).
        let mut a2 = entry("aaa", "a-v2");
        a2.created_at = now_unix() - 100.0;
        store.store(a2).unwrap();
        assert_eq!(store.len().unwrap(), 3);
        assert!(store.retrieve("aaa").is_some());
        assert_eq!(store.retrieve("aaa").unwrap().original_content, "a-v2");

        // New key with the oldest created_at: eviction runs but must skip
        // the just-stored key.
        let mut d = entry("ddd", "d");
        d.created_at = now_unix() - 500.0;
        store.store(d).unwrap();
        assert_eq!(store.len().unwrap(), 3);
        assert!(store.retrieve("ddd").is_some());
        // Oldest of the OTHER entries ("aaa", re-stored at -100) was evicted.
        assert!(store.retrieve("aaa").is_none());
        assert!(store.retrieve("bbb").is_some());
        assert!(store.retrieve("ccc").is_some());
    }
}
