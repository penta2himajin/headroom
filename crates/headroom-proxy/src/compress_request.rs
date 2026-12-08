//! Request-body compression for the Anthropic and OpenAI wire formats.
//!
//! Walks tool-result content, applies the protection gates, dispatches to the
//! matching compressor by content type, stashes dropped originals in the CCR
//! store, and re-serializes. Everything here is fail-open: any error returns
//! the body untouched.

use headroom_core::content::{detect_content_type, ContentType};
use headroom_core::tokens::EstimatingTokenCounter;
use headroom_core::transforms::diff_compressor::DiffCompressor;
use headroom_core::transforms::log_compressor::LogCompressor;
use headroom_core::transforms::search_compressor::SearchCompressor;
use headroom_core::transforms::smart_crusher::SmartCrusher;
use headroom_core::transforms::text_crusher::TextCrusher;
use headroom_store::ccr::{CompressionStore, StoreError};
use serde_json::{json, Value};

/// Tools whose results are never compressed (mirrors the Python
/// DEFAULT_EXCLUDE_TOOLS; lossless-only folding is out of M1 scope).
pub const EXCLUDE_TOOLS: &[&str] = &[
    "read",
    "glob",
    "grep",
    "write",
    "edit",
    "skill",
    "web_search",
    "web_fetch",
    "headroom_retrieve",
    "caveman_retrieve",
    "view",
    "read_file",
];

/// Gates and knobs (defaults mirror the Python CompressConfig /
/// ContentRouterConfig).
#[derive(Debug, Clone)]
pub struct RequestCompressConfig {
    /// Last N messages are never touched.
    pub protect_recent: usize,
    /// Leading messages assumed provider-prompt-cached; never touched.
    pub frozen_message_count: usize,
    /// Min chars of a tool result before compression is considered.
    pub min_chars_for_block_compression: usize,
    /// Min estimated tokens before compression is considered.
    pub min_tokens_to_compress: usize,
    /// Error-ish outputs up to this many chars stay verbatim.
    pub error_protection_max_chars: usize,
    /// TextCrusher target keep-ratio for plain text.
    pub plain_target_ratio: f64,
    /// Tool names whose exact outputs are never compressed.
    pub protect_tool_results: Vec<String>,
    /// Boolean env form: protect every exact-output tool result.
    pub protect_all_tool_results: bool,
    /// Lossless-only mode for gateway compression (no lossy transforms, no CCR markers).
    pub lossless: bool,
}

impl Default for RequestCompressConfig {
    fn default() -> Self {
        Self {
            protect_recent: 4,
            frozen_message_count: 0,
            min_chars_for_block_compression: 500,
            min_tokens_to_compress: 250,
            error_protection_max_chars: 8000,
            plain_target_ratio: 0.5,
            protect_tool_results: protected_tools_from_env().0,
            protect_all_tool_results: protected_tools_from_env().1,
            lossless: false,
        }
    }
}

fn protected_tools_from_env() -> (Vec<String>, bool) {
    let Ok(raw) = std::env::var("HEADROOM_PROTECT_TOOL_RESULTS") else {
        return (Vec::new(), false);
    };
    let trimmed = raw.trim();
    if matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on" | "all"
    ) {
        return (vec!["*".to_string()], true);
    }
    (
        trimmed
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect(),
        false,
    )
}

/// Which wire format the request body speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireFormat {
    Anthropic,
    OpenAi,
}

/// Summary of one compression pass (for stats + the savings ledger).
#[derive(Debug, Clone, Default)]
pub struct CompressionSummary {
    pub tokens_before: i64,
    pub tokens_after: i64,
    pub strategies: Vec<String>,
    pub ccr_hashes: Vec<String>,
}

impl CompressionSummary {
    pub fn tokens_saved(&self) -> i64 {
        (self.tokens_before - self.tokens_after).max(0)
    }
}

/// Outcome of compressing a request body.
pub enum CompressOutcome {
    /// Body unchanged (nothing to do, gated, or fail-open).
    Unchanged { reason: &'static str },
    /// Body rewritten: carries the full replacement body and the summary.
    Compressed {
        body: Value,
        summary: CompressionSummary,
    },
}

/// Errors are internal-only; callers map them to fail-open passthrough.
#[derive(Debug, thiserror::Error)]
pub enum CompressError {
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("store: {0}")]
    Store(#[from] StoreError),
}

/// Compress one request body (either wire format). Fail-open: on error the
/// caller should forward the original bytes.
pub fn compress_request_body(
    body: &Value,
    format: WireFormat,
    config: &RequestCompressConfig,
    store: Option<&CompressionStore>,
) -> Result<CompressOutcome, CompressError> {
    let messages = match body.get("messages") {
        Some(Value::Array(m)) => m.clone(),
        _ => {
            return Ok(CompressOutcome::Unchanged {
                reason: "no messages",
            })
        }
    };
    if messages.is_empty() {
        return Ok(CompressOutcome::Unchanged {
            reason: "empty messages",
        });
    }

    let counter = EstimatingTokenCounter::default();
    let query = extract_user_query(&messages, format);
    let tool_names = collect_tool_names(&messages, format);
    let tool_commands = collect_tool_commands(&messages, format);

    let mut messages = messages;
    let mut summary = CompressionSummary::default();
    let freeze = config.frozen_message_count.min(messages.len());
    let protect_from = messages.len().saturating_sub(config.protect_recent);

    let mut changed = false;
    for message in messages.iter_mut().take(protect_from).skip(freeze) {
        let (role, is_tool_output) = message_shape(message, format);
        // Only tool outputs are compressed on the request path (M1).
        if !is_tool_output {
            let _ = role;
            continue;
        }
        let tool_name = message_tool_name(message, &tool_names, format).unwrap_or_default();
        if EXCLUDE_TOOLS
            .iter()
            .any(|t| t.eq_ignore_ascii_case(&tool_name))
            || config.protect_all_tool_results
            || config
                .protect_tool_results
                .iter()
                .any(|t| t == "*" || t.eq_ignore_ascii_case(&tool_name))
        {
            continue;
        }
        if tool_name.eq_ignore_ascii_case("bash") {
            if let Some(id) = message_tool_id(message, format) {
                if tool_commands
                    .get(id)
                    .map(|cmd| headroom_core::content::is_protected_tool_command(cmd))
                    .unwrap_or(false)
                {
                    continue;
                }
            }
        }
        let before = counter.count_message(message) as i64;
        let compressed = match format {
            WireFormat::Anthropic => {
                compress_anthropic_message(message, &query, config, store, &mut summary)?
            }
            WireFormat::OpenAi => {
                compress_openai_tool_message(message, &query, config, store, &mut summary)?
            }
        };
        if compressed {
            changed = true;
            let after = counter.count_message(message) as i64;
            summary.tokens_before += before;
            summary.tokens_after += after;
        }
    }

    if !changed {
        return Ok(CompressOutcome::Unchanged {
            reason: "no compressible content",
        });
    }
    // Inflation guard: never grow the request (byte-level, stricter than the
    // token estimate alone).
    if summary.tokens_after > summary.tokens_before {
        return Ok(CompressOutcome::Unchanged {
            reason: "inflation guard",
        });
    }
    let mut rewritten = body.clone();
    rewritten["messages"] = Value::Array(messages);
    Ok(CompressOutcome::Compressed {
        body: rewritten,
        summary,
    })
}

/// Anthropic: compress the text inside tool_result content blocks.
fn compress_anthropic_message(
    message: &mut Value,
    query: &str,
    config: &RequestCompressConfig,
    store: Option<&CompressionStore>,
    summary: &mut CompressionSummary,
) -> Result<bool, CompressError> {
    let Some(Value::Array(blocks)) = message.get_mut("content") else {
        return Ok(false);
    };
    let mut changed = false;
    for block in blocks.iter_mut() {
        if block.get("type").and_then(Value::as_str) != Some("tool_result") {
            continue;
        }
        // Error results stay verbatim (protect_error_outputs).
        if block.get("is_error").and_then(Value::as_bool) == Some(true) {
            continue;
        }
        match block.get_mut("content") {
            Some(Value::String(text)) => {
                if compress_text_in_place(text, query, config, store, summary)? {
                    changed = true;
                }
            }
            Some(Value::Array(inner)) => {
                for cell in inner.iter_mut() {
                    if cell.get("type").and_then(Value::as_str) == Some("text") {
                        if let Some(Value::String(text)) = cell.get_mut("text") {
                            if compress_text_in_place(text, query, config, store, summary)? {
                                changed = true;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(changed)
}

/// OpenAI: compress the content string of a role=tool message.
fn compress_openai_tool_message(
    message: &mut Value,
    query: &str,
    config: &RequestCompressConfig,
    store: Option<&CompressionStore>,
    summary: &mut CompressionSummary,
) -> Result<bool, CompressError> {
    match message.get_mut("content") {
        Some(Value::String(text)) => compress_text_in_place(text, query, config, store, summary),
        Some(Value::Array(parts)) => {
            let mut changed = false;
            for part in parts.iter_mut() {
                if part.get("type").and_then(Value::as_str) == Some("text") {
                    if let Some(Value::String(text)) = part.get_mut("text") {
                        if compress_text_in_place(text, query, config, store, summary)? {
                            changed = true;
                        }
                    }
                }
            }
            Ok(changed)
        }
        _ => Ok(false),
    }
}

/// Compress one tool-result text in place. Returns whether it changed.
pub(crate) fn compress_text_in_place(
    text: &mut String,
    query: &str,
    config: &RequestCompressConfig,
    store: Option<&CompressionStore>,
    summary: &mut CompressionSummary,
) -> Result<bool, CompressError> {
    let original = text.clone();
    if original.len() < config.min_chars_for_block_compression {
        return Ok(false);
    }
    let counter = EstimatingTokenCounter::default();
    if counter.count_text(&original) < config.min_tokens_to_compress {
        return Ok(false);
    }
    // Error-looking output stays verbatim up to the protection cap.
    if looks_like_error(&original) && original.len() <= config.error_protection_max_chars {
        return Ok(false);
    }
    // Never recompress content that already carries a CCR marker.
    if headroom_core::ccr::contains_ccr_marker(&original) {
        return Ok(false);
    }
    if config.lossless {
        if detect_content_type(&original) == ContentType::JsonArray {
            if let Some(compacted) = lossless_json_compaction(&original) {
                if compacted.len() < original.len() {
                    summary.strategies.push("smart_crusher:compaction".into());
                    *text = compacted;
                    return Ok(true);
                }
            }
        }
        return Ok(false);
    }

    let compressed = match detect_content_type(&original) {
        ContentType::JsonArray => compress_json_array(&original, query, store, summary)?,
        ContentType::SearchResults => {
            let r = SearchCompressor::default().compress(&original, query, 1.0);
            if let Some(key) = &r.cache_key {
                stash(
                    store,
                    key,
                    &original,
                    &r.compressed,
                    "search_compressor",
                    summary,
                )?;
            }
            summary.strategies.push("search_compressor".into());
            r.compressed
        }
        ContentType::BuildOutput => {
            let r = LogCompressor::default().compress(&original, query, 1.0);
            if let Some(key) = &r.cache_key {
                stash(
                    store,
                    key,
                    &original,
                    &r.compressed,
                    "log_compressor",
                    summary,
                )?;
            }
            summary.strategies.push("log_compressor".into());
            r.compressed
        }
        ContentType::GitDiff => {
            let r = DiffCompressor::default().compress(&original, query);
            if let Some(key) = &r.cache_key {
                stash(
                    store,
                    key,
                    &original,
                    &r.compressed,
                    "diff_compressor",
                    summary,
                )?;
            }
            summary.strategies.push("diff_compressor".into());
            r.compressed
        }
        // M1: conservative — unknown shapes keep their text.
        ContentType::Html
        | ContentType::Tabular
        | ContentType::StructuredConfig
        | ContentType::SourceCode => return Ok(false),
        ContentType::PlainText => {
            // Lossy like Kompress, so follow its contract: stash the original
            // and append the word-count retrieval marker, or pass through when
            // the marked text is not smaller.
            let r = TextCrusher::default().compress(&original, query, None);
            let hash = headroom_core::ccr::ccr_hash(&original);
            let marked = r.compressed.clone()
                + &headroom_core::ccr::kompress_words_marker(
                    original.split_whitespace().count(),
                    r.compressed.split_whitespace().count(),
                    original.matches('\n').count() + 1,
                    &hash,
                );
            if marked.len() >= original.len() {
                return Ok(false);
            }
            stash(
                store,
                &hash,
                &original,
                &r.compressed,
                "text_crusher",
                summary,
            )?;
            summary.strategies.push("text_crusher".into());
            marked
        }
    };

    if compressed.len() >= original.len() {
        return Ok(false); // local inflation guard
    }
    *text = compressed;
    Ok(true)
}

/// JSON arrays: lossless compaction first, then lossy crush + CCR sentinel.
fn compress_json_array(
    original: &str,
    query: &str,
    store: Option<&CompressionStore>,
    summary: &mut CompressionSummary,
) -> Result<String, CompressError> {
    let parsed: Value = match serde_json::from_str(original.trim()) {
        Ok(v) => v,
        Err(_) => return Ok(original.to_string()),
    };
    let Value::Array(items) = &parsed else {
        return Ok(original.to_string());
    };

    // Lossless densification first (no CCR, byte-stable).
    if let Some(densified) = lossless_json_compaction(original) {
        summary.strategies.push("smart_crusher:compaction".into());
        return Ok(densified);
    }

    // Lossy statistical crush with CCR stash.
    let crusher = SmartCrusher::default();
    let result = crusher.crush_array(items, query, 1.0);
    if !result.was_modified {
        return Ok(original.to_string());
    }
    let compressed_json =
        serde_json::to_string(&result.compressed).unwrap_or_else(|_| original.to_string());
    persist_smart_crusher_originals(
        store,
        result.cache_key.as_deref(),
        result.ccr_original.as_deref(),
        original,
        &compressed_json,
        summary,
    );
    summary.strategies.push("smart_crusher".into());
    Ok(compressed_json)
}

fn persist_smart_crusher_originals(
    store: Option<&CompressionStore>,
    cache_key: Option<&str>,
    ccr_original: Option<&str>,
    full_original: &str,
    compressed_preview: &str,
    summary: &mut CompressionSummary,
) {
    if let Some(key) = cache_key {
        remember_ccr_hash(summary, key);
        if let Some(store) = store {
            let _ = store.store_original_with_hash(
                key,
                full_original,
                Some(compressed_preview),
                Some("smart_crusher"),
            );
        }
    }

    let Some(stash_json) = ccr_original else {
        return;
    };
    let Ok(Value::Object(entries)) = serde_json::from_str::<Value>(stash_json) else {
        return;
    };
    for (marker, value) in entries {
        let Some(hash) = headroom_core::ccr::extract_ccr_hash(&marker) else {
            continue;
        };
        let leaf_original = match value {
            Value::String(s) => s,
            other => other.to_string(),
        };
        remember_ccr_hash(summary, &hash);
        if let Some(store) = store {
            let _ = store.store_original_with_hash(
                &hash,
                &leaf_original,
                Some(compressed_preview),
                Some("smart_crusher"),
            );
        }
    }
}

fn remember_ccr_hash(summary: &mut CompressionSummary, hash: &str) {
    if !summary.ccr_hashes.iter().any(|known| known == hash) {
        summary.ccr_hashes.push(hash.to_string());
    }
}

fn lossless_json_compaction(original: &str) -> Option<String> {
    let parsed: Value = serde_json::from_str(original.trim()).ok()?;
    let Value::Array(items) = &parsed else {
        return None;
    };
    let densified = headroom_core::compaction::encode_compacted(items)?;
    if let Ok(wrapped) = serde_json::to_string(&densified) {
        if wrapped.len() < original.len() {
            return Some(wrapped);
        }
    }
    if densified.len() < original.len() {
        return Some(densified);
    }
    None
}

/// Persist a dropped original under its CCR hash (fail-open on store errors).
pub(crate) fn stash(
    store: Option<&CompressionStore>,
    key: &str,
    original: &str,
    compressed: &str,
    strategy: &str,
    summary: &mut CompressionSummary,
) -> Result<(), CompressError> {
    summary.ccr_hashes.push(key.to_string());
    if let Some(store) = store {
        let counter = EstimatingTokenCounter::default();
        let _ = store.store_original(
            original,
            compressed,
            counter.count_text(original) as i64,
            counter.count_text(compressed) as i64,
            None,
            Some(strategy),
        );
    }
    Ok(())
}

fn looks_like_error(text: &str) -> bool {
    let mut end = text.len().min(2000);
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    let head = &text[..end];
    head.to_lowercase().contains("error")
        || head.contains("Traceback")
        || head.contains("FAILED")
        || head.contains("panic:")
}

/// Extract the last user message text as the relevance query.
pub(crate) fn extract_user_query(messages: &[Value], format: WireFormat) -> String {
    for msg in messages.iter().rev() {
        let is_user = match format {
            WireFormat::Anthropic => msg.get("role") == Some(&json!("user")),
            WireFormat::OpenAi => msg.get("role") == Some(&json!("user")),
        };
        if !is_user {
            continue;
        }
        return match msg.get("content") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(blocks)) => blocks
                .iter()
                .filter_map(|b| b.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
    }
    String::new()
}

/// tool_use_id / tool_call_id -> tool name, from assistant messages.
fn collect_tool_names(
    messages: &[Value],
    format: WireFormat,
) -> std::collections::HashMap<String, String> {
    let mut map = std::collections::HashMap::new();
    for msg in messages {
        match format {
            WireFormat::Anthropic => {
                if let Some(Value::Array(blocks)) = msg.get("content") {
                    for b in blocks {
                        if b.get("type") == Some(&json!("tool_use")) {
                            if let (Some(id), Some(name)) = (
                                b.get("id").and_then(Value::as_str),
                                b.get("name").and_then(Value::as_str),
                            ) {
                                map.insert(id.to_string(), name.to_string());
                            }
                        }
                    }
                }
            }
            WireFormat::OpenAi => {
                if let Some(Value::Array(blocks)) = msg.get("content") {
                    for b in blocks {
                        if b.get("type") == Some(&json!("tool_call")) {
                            if let (Some(id), Some(func)) =
                                (b.get("id").and_then(Value::as_str), b.get("function"))
                            {
                                if let Some(name) = func.get("name").and_then(Value::as_str) {
                                    map.insert(id.to_string(), name.to_string());
                                }
                            }
                        }
                    }
                }
                // Real OpenAI wire shape: assistant.tool_calls is a top-level array.
                if let Some(Value::Array(calls)) = msg.get("tool_calls") {
                    for call in calls {
                        if let (Some(id), Some(func)) =
                            (call.get("id").and_then(Value::as_str), call.get("function"))
                        {
                            if let Some(name) = func.get("name").and_then(Value::as_str) {
                                map.insert(id.to_string(), name.to_string());
                            }
                        }
                    }
                }
            }
        }
    }
    map
}

fn collect_tool_commands(
    messages: &[Value],
    format: WireFormat,
) -> std::collections::HashMap<String, String> {
    let mut map = std::collections::HashMap::new();
    for msg in messages {
        match format {
            WireFormat::Anthropic => {
                if let Some(Value::Array(blocks)) = msg.get("content") {
                    for block in blocks {
                        if block.get("type") == Some(&json!("tool_use")) {
                            if let (Some(id), Some(command)) = (
                                block.get("id").and_then(Value::as_str),
                                block
                                    .get("input")
                                    .and_then(|i| i.get("command"))
                                    .and_then(Value::as_str),
                            ) {
                                map.insert(id.to_string(), command.to_string());
                            }
                        }
                    }
                }
            }
            WireFormat::OpenAi => {
                if let Some(Value::Array(calls)) = msg.get("tool_calls") {
                    for call in calls {
                        if let (Some(id), Some(args)) = (
                            call.get("id").and_then(Value::as_str),
                            call.get("function")
                                .and_then(|f| f.get("arguments"))
                                .and_then(Value::as_str),
                        ) {
                            if let Ok(v) = serde_json::from_str::<Value>(args) {
                                if let Some(command) = v.get("command").and_then(Value::as_str) {
                                    map.insert(id.to_string(), command.to_string());
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    map
}

fn message_tool_id(msg: &Value, format: WireFormat) -> Option<&str> {
    match format {
        WireFormat::Anthropic => msg
            .get("content")
            .and_then(Value::as_array)?
            .iter()
            .filter(|b| b.get("type") == Some(&json!("tool_result")))
            .find_map(|b| b.get("tool_use_id").and_then(Value::as_str)),
        WireFormat::OpenAi => msg.get("tool_call_id").and_then(Value::as_str),
    }
}

fn message_shape(msg: &Value, format: WireFormat) -> (String, bool) {
    let role = msg
        .get("role")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    match format {
        WireFormat::Anthropic => {
            let is_tool = msg
                .get("content")
                .and_then(Value::as_array)
                .map(|blocks| {
                    blocks
                        .iter()
                        .any(|b| b.get("type") == Some(&json!("tool_result")))
                })
                .unwrap_or(false);
            (role, is_tool)
        }
        WireFormat::OpenAi => {
            let is_tool = role == "tool";
            (role, is_tool)
        }
    }
}

fn message_tool_name(
    msg: &Value,
    names: &std::collections::HashMap<String, String>,
    format: WireFormat,
) -> Option<String> {
    match format {
        WireFormat::Anthropic => msg
            .get("content")
            .and_then(Value::as_array)?
            .iter()
            .filter(|b| b.get("type") == Some(&json!("tool_result")))
            .find_map(|b| b.get("tool_use_id").and_then(Value::as_str))
            .and_then(|id| names.get(id).cloned()),
        WireFormat::OpenAi => msg
            .get("tool_call_id")
            .and_then(Value::as_str)
            .and_then(|id| names.get(id).cloned()),
    }
}

// Re-export for callers that need the raw hash helper.
pub use headroom_core::ccr::ccr_hash as hash_of;

/// The retrieve tool name (matches the Python headroom).
pub const RETRIEVE_TOOL_NAME: &str = "headroom_retrieve";

fn retrieve_tool_schema() -> Value {
    json!({
        "type": "object",
        "properties": {"hash": {"type": "string"}},
        "required": ["hash"]
    })
}

fn retrieve_tool_description() -> String {
    "Retrieve the original (pre-compression) content by hash from a compression marker. Use when you need the full text behind a 'Retrieve more: hash=...' or '<<ccr:...>>' marker.".to_string()
}

/// Inject the retrieve tool into a request body when the compression pass
/// emitted CCR markers (mirrors the Python CCRToolInjector). Idempotent.
pub fn inject_retrieve_tool(body: &mut Value, format: WireFormat) {
    let tool = match format {
        WireFormat::Anthropic => json!({
            "name": RETRIEVE_TOOL_NAME,
            "description": retrieve_tool_description(),
            "input_schema": retrieve_tool_schema(),
        }),
        WireFormat::OpenAi => json!({
            "type": "function",
            "function": {
                "name": RETRIEVE_TOOL_NAME,
                "description": retrieve_tool_description(),
                "parameters": retrieve_tool_schema(),
            }
        }),
    };
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    let tools = obj
        .entry("tools")
        .or_insert_with(|| Value::Array(Vec::new()));
    let Value::Array(arr) = tools else { return };
    let exists = arr.iter().any(|t| {
        t.get("name") == Some(&json!(RETRIEVE_TOOL_NAME))
            || t.get("function").and_then(|f| f.get("name")) == Some(&json!(RETRIEVE_TOOL_NAME))
    });
    if !exists {
        arr.push(tool);
    }
}

/// Remove provider output-only `fallback` blocks from message arrays (#151).
/// Returns Some(rewritten_body) only when at least one block was removed, so
/// callers can preserve byte-faithful passthrough for ordinary requests.
pub fn strip_fallback_blocks(body: &Value) -> Option<Value> {
    let Some(Value::Array(messages)) = body.get("messages") else {
        return None;
    };
    let mut rewritten_messages = Vec::with_capacity(messages.len());
    let mut changed = false;
    for message in messages {
        let mut message = message.clone();
        if let Some(Value::Array(blocks)) = message.get_mut("content") {
            let before = blocks.len();
            blocks.retain(|block| block.get("type").and_then(Value::as_str) != Some("fallback"));
            if blocks.len() != before {
                changed = true;
                if blocks.is_empty() {
                    blocks.push(json!({"type":"text","text":"[fallback omitted]"}));
                }
            }
        }
        rewritten_messages.push(message);
    }
    if !changed {
        return None;
    }
    let mut rewritten = body.clone();
    rewritten["messages"] = Value::Array(rewritten_messages);
    Some(rewritten)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn anthropic_tool_result(text: &str, idx_from_end: usize, total: usize) -> Value {
        let mut messages = Vec::new();
        messages.push(json!({"role": "user", "content": "please summarize"}));
        messages.push(json!({"role": "assistant", "content": [
            {"type": "tool_use", "id": "tu_1", "name": "Bash", "input": {}}
        ]}));
        let mut tool_msg = json!({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "tu_1", "content": text}
        ]});
        for _ in 0..(total - idx_from_end - 1) {
            messages.push(json!({"role": "assistant", "content": "ok"}));
        }
        messages.push(tool_msg.take());
        json!({"model": "claude-sonnet-4-5", "messages": messages})
    }

    #[test]
    fn small_tool_result_untouched() {
        let body = anthropic_tool_result("short output", 0, 1);
        let out = compress_request_body(
            &body,
            WireFormat::Anthropic,
            &RequestCompressConfig::default(),
            None,
        )
        .unwrap();
        match out {
            CompressOutcome::Unchanged { reason } => {
                assert_eq!(reason, "no compressible content");
            }
            _ => panic!("expected unchanged"),
        }
    }

    #[test]
    fn protected_recent_tail_untouched() {
        // A huge tool result sitting inside the last 4 messages is protected.
        let big = "error: something failed\n".repeat(200);
        let body = anthropic_tool_result(&big, 0, 1);
        let out = compress_request_body(
            &body,
            WireFormat::Anthropic,
            &RequestCompressConfig::default(),
            None,
        )
        .unwrap();
        assert!(matches!(out, CompressOutcome::Unchanged { .. }));
    }

    #[test]
    fn excluded_tool_never_compressed() {
        let big = "line of log output\n".repeat(200);
        let mut body = anthropic_tool_result(&big, 3, 8);
        // Rename the tool to Grep (excluded).
        body["messages"][1]["content"][0]["name"] = json!("Grep");
        let out = compress_request_body(
            &body,
            WireFormat::Anthropic,
            &RequestCompressConfig::default(),
            None,
        )
        .unwrap();
        assert!(matches!(out, CompressOutcome::Unchanged { .. }));
    }

    #[test]
    fn error_output_protected_verbatim() {
        let err = "Traceback (most recent call last):\n  boom\n".repeat(60);
        assert!(err.len() <= 8000);
        let body = anthropic_tool_result(&err, 3, 8);
        let out = compress_request_body(
            &body,
            WireFormat::Anthropic,
            &RequestCompressConfig::default(),
            None,
        )
        .unwrap();
        assert!(matches!(out, CompressOutcome::Unchanged { .. }));
    }

    #[test]
    fn openai_tool_message_shape() {
        let msg = json!({"role": "tool", "tool_call_id": "call_1", "content": "x"});
        let (_, is_tool) = message_shape(&msg, WireFormat::OpenAi);
        assert!(is_tool);
        let mut names = std::collections::HashMap::new();
        names.insert("call_1".to_string(), "Bash".to_string());
        assert_eq!(
            message_tool_name(&msg, &names, WireFormat::OpenAi).as_deref(),
            Some("Bash")
        );
    }

    #[test]
    fn query_extraction() {
        let msgs = vec![
            json!({"role": "user", "content": "first question"}),
            json!({"role": "assistant", "content": "answer"}),
            json!({"role": "user", "content": "find the failing test"}),
        ];
        assert_eq!(
            extract_user_query(&msgs, WireFormat::OpenAi),
            "find the failing test"
        );
    }

    #[test]
    fn fallback_blocks_are_stripped_and_empty_content_backfilled() {
        let body = json!({"messages":[
            {"role":"assistant","content":[{"type":"text","text":"kept"},{"type":"fallback","text":"refusal"}]},
            {"role":"assistant","content":[{"type":"fallback","text":"only"}]}
        ]});
        let out = strip_fallback_blocks(&body).unwrap();
        assert_eq!(out["messages"][0]["content"].as_array().unwrap().len(), 1);
        assert_eq!(
            out["messages"][1]["content"][0]["text"],
            json!("[fallback omitted]")
        );
        assert!(
            strip_fallback_blocks(&json!({"messages":[{"role":"user","content":"x"}]})).is_none()
        );
    }

    #[test]
    fn protected_bash_read_command_is_not_compressed() {
        let big = "warning: ordinary compiler output
"
        .repeat(100);
        let mut body = anthropic_tool_result(&big, 3, 8);
        body["messages"][1]["content"][0]["input"] = json!({"command":"git show HEAD:src/main.rs"});
        let out = compress_request_body(
            &body,
            WireFormat::Anthropic,
            &RequestCompressConfig::default(),
            None,
        )
        .unwrap();
        assert!(matches!(out, CompressOutcome::Unchanged { .. }));
    }

    #[test]
    fn protect_all_tool_results_skips_compression() {
        let big = "warning: ordinary compiler output
"
        .repeat(100);
        let body = anthropic_tool_result(&big, 3, 8);
        let cfg = RequestCompressConfig {
            protect_all_tool_results: true,
            ..Default::default()
        };
        let out = compress_request_body(&body, WireFormat::Anthropic, &cfg, None).unwrap();
        assert!(matches!(out, CompressOutcome::Unchanged { .. }));
    }

    #[test]
    fn openai_top_level_tool_calls_provide_names_and_commands() {
        let messages = vec![
            json!({"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"Bash","arguments":"{\"command\":\"sed -n '1,5p' src.rs\"}"}}]} ),
        ];
        let names = collect_tool_names(&messages, WireFormat::OpenAi);
        let commands = collect_tool_commands(&messages, WireFormat::OpenAi);
        assert_eq!(names.get("call_1").map(String::as_str), Some("Bash"));
        assert!(commands
            .get("call_1")
            .map(|c| headroom_core::content::is_protected_tool_command(c))
            .unwrap_or(false));
    }

    #[test]
    fn lossless_mode_compacts_json_without_ccr() {
        let rows: Vec<Value> = (0..80)
            .map(|i| json!({"id":i,"name":"same shape","value":i*2}))
            .collect();
        let text = serde_json::to_string_pretty(&rows).unwrap();
        let body = anthropic_tool_result(&text, 3, 8);
        let cfg = RequestCompressConfig {
            lossless: true,
            min_tokens_to_compress: 1,
            protect_recent: 0,
            ..Default::default()
        };
        let out = compress_request_body(&body, WireFormat::Anthropic, &cfg, None).unwrap();
        match out {
            CompressOutcome::Compressed { body, summary } => {
                let text = body["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find_map(|m| {
                        m["content"]
                            .as_array()?
                            .iter()
                            .find_map(|b| b["content"].as_str())
                    })
                    .unwrap();
                assert!(!text.contains("<<ccr:"));
                assert!(!text.contains("Retrieve original"));
                assert!(summary.ccr_hashes.is_empty());
            }
            _ => panic!("expected lossless compression"),
        }
    }

    fn compressible_anthropic_tool_body(text: &str) -> Value {
        json!({
            "model": "claude-sonnet-4-5",
            "messages": [
                {"role": "user", "content": "please summarize"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "tu_1", "name": "custom_tool", "input": {}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": text}
                ]},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "next"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "final"}
            ]
        })
    }

    fn compression_test_config() -> RequestCompressConfig {
        RequestCompressConfig {
            min_tokens_to_compress: 1,
            ..Default::default()
        }
    }

    #[test]
    fn multibyte_cjk_at_error_probe_boundary_does_not_panic() {
        let cjk = "あ".repeat(1000);
        assert!(cjk.len() > 2000);
        assert!(!cjk.is_char_boundary(2000));
        assert!(!looks_like_error(&cjk));

        let body = compressible_anthropic_tool_body(&cjk);
        let out = compress_request_body(
            &body,
            WireFormat::Anthropic,
            &compression_test_config(),
            None,
        );
        assert!(out.is_ok());
    }

    fn find_ccr_marker(value: &Value) -> Option<&str> {
        match value {
            Value::String(s) if s.starts_with("<<ccr:") => Some(s),
            Value::Array(items) => items.iter().find_map(find_ccr_marker),
            Value::Object(map) => map.values().find_map(find_ccr_marker),
            _ => None,
        }
    }

    #[test]
    fn smart_crusher_blob_marker_retrieves_exact_original_leaf() {
        let blob = "Abc123+/".repeat(150);
        let rows = vec![
            json!({"id": 0, "msg": "plain object zero"}),
            json!({"id": 1, "msg": "plain object one"}),
            json!({"id": 2, "msg": "plain object two"}),
            json!({"id": 3, "msg": "plain object three"}),
            json!({"id": 4, "payload": blob.clone()}),
            Value::String("plain scalar for mixing".to_string()),
        ];
        let array_text = serde_json::to_string(&rows).unwrap();
        let body = compressible_anthropic_tool_body(&array_text);
        let store = CompressionStore::open_memory().unwrap();
        let out = compress_request_body(
            &body,
            WireFormat::Anthropic,
            &compression_test_config(),
            Some(&store),
        )
        .unwrap();
        let CompressOutcome::Compressed { body, summary } = out else {
            panic!("expected opaque blob compression");
        };
        assert!(!summary.ccr_hashes.is_empty());
        let compressed_text = body["messages"][2]["content"][0]["content"]
            .as_str()
            .unwrap();
        let compressed_json: Value = serde_json::from_str(compressed_text).unwrap();
        let marker =
            find_ccr_marker(&compressed_json).expect("compressed array contains blob marker");
        let hash = headroom_core::ccr::extract_ccr_hash(marker).unwrap();
        match store.retrieve_outcome(&hash) {
            headroom_store::retrieve::RetrieveOutcome::Found(entry) => {
                assert_eq!(entry.original_content, blob);
            }
            other => panic!("blob marker did not resolve: {other:?}"),
        }

        let array_hash = headroom_core::ccr::ccr_hash12(&array_text);
        match store.retrieve_outcome(&array_hash) {
            headroom_store::retrieve::RetrieveOutcome::Found(entry) => {
                assert_eq!(entry.original_content, array_text);
            }
            other => panic!("array cache key did not resolve: {other:?}"),
        }
    }

    #[test]
    fn plain_text_crush_marks_and_stashes_original() {
        let prose: String = (0..40)
            .map(|i| {
                format!(
                    "Paragraph {i} explains how the quarterly roadmap item {i} moves \
                     through design review and rollout planning. "
                )
            })
            .collect();
        assert_eq!(detect_content_type(&prose), ContentType::PlainText);
        let body = compressible_anthropic_tool_body(&prose);
        let store = CompressionStore::open_memory().unwrap();
        let out = compress_request_body(
            &body,
            WireFormat::Anthropic,
            &compression_test_config(),
            Some(&store),
        )
        .unwrap();
        let CompressOutcome::Compressed { body, summary } = out else {
            panic!("expected plain text to be crushed");
        };
        assert_eq!(summary.strategies, vec!["text_crusher".to_string()]);
        let text = body["messages"][2]["content"][0]["content"]
            .as_str()
            .unwrap();
        assert!(text.len() < prose.len());
        assert!(
            text.contains("Retrieve more: hash="),
            "crushed plain text ({} of {} bytes) carries no retrieval marker",
            text.len(),
            prose.len()
        );
        let hash = headroom_core::ccr::extract_ccr_hash(text).unwrap();
        assert_eq!(summary.ccr_hashes, vec![hash.clone()]);
        match store.retrieve_outcome(&hash) {
            headroom_store::retrieve::RetrieveOutcome::Found(entry) => {
                assert_eq!(entry.original_content, prose);
            }
            other => panic!("text marker did not resolve: {other:?}"),
        }
    }
}
