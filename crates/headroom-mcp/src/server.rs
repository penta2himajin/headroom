//! MCP stdio server loop: reads JSON-RPC lines, dispatches the four tools.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{json, Value};

use crate::protocol::{
    tools_for, RpcRequest, RpcResponse, INVALID_REQUEST, METHOD_NOT_FOUND, PARSE_ERROR,
};

/// Dependencies the tools need (store + ledger), injected by the CLI.
pub struct McpContext {
    pub store: Option<headroom_store::ccr::CompressionStore>,
    pub ledger: headroom_store::ledger::SavingsLedger,
    /// Proxy URL for proxy-store fallback (M2: local only for now).
    pub proxy_url: String,
    /// Content-hash cache for headroom_read.
    pub read_cache: ReadCache,
}

/// path -> (content hash) cache for headroom_read (last write wins).
#[derive(Default)]
pub struct ReadCache {
    inner: std::sync::Mutex<std::collections::HashMap<String, String>>,
}

impl ReadCache {
    fn read(&self, path: &str, _hash: &str) -> Option<String> {
        self.inner.lock().unwrap().get(path).cloned()
    }

    fn write(&self, path: &str, hash: &str) {
        self.inner
            .lock()
            .unwrap()
            .insert(path.to_string(), hash.to_string());
    }
}

/// Run the stdio loop until EOF. Each line is one JSON-RPC message.
pub fn serve_stdio(ctx: McpContext) -> anyhow::Result<()> {
    // Orphaned stdio servers must not linger after their parent dies (#2185).
    #[cfg(all(unix, target_os = "linux"))]
    start_parent_death_watchdog();
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        if let Some(response) = handle_raw_json(&ctx, &line) {
            writeln!(stdout, "{response}")?;
            stdout.flush()?;
        }
    }
    Ok(())
}

/// Parent PID from a `/proc/<pid>/stat` line (field 4). The comm field in
/// parentheses can itself contain spaces and parentheses, so parsing
/// resumes after the last `)`.
#[cfg(all(unix, target_os = "linux"))]
fn ppid_from_stat(stat: &str) -> Option<u32> {
    let rest = stat.rsplit_once(')')?.1;
    let mut fields = rest.split_whitespace();
    fields.next()?; // field 3: state
    fields.next()?.parse().ok() // field 4: ppid
}

#[cfg(all(unix, target_os = "linux"))]
fn current_ppid() -> Option<u32> {
    ppid_from_stat(&std::fs::read_to_string("/proc/self/stat").ok()?)
}

/// Watchdog thread: poll the parent PID every 2 seconds and exit once the
/// process is reparented (ppid changed / became 1), i.e. the original
/// parent died (#2185). No new crate dependencies: reads /proc directly.
#[cfg(all(unix, target_os = "linux"))]
fn start_parent_death_watchdog() {
    let Some(initial_ppid) = current_ppid() else {
        return;
    };
    let spawned = std::thread::Builder::new()
        .name("headroom-mcp-ppid-watchdog".to_string())
        .spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_secs(2));
            match current_ppid() {
                Some(ppid) if ppid == initial_ppid => {}
                Some(_) => std::process::exit(0),
                // Transient /proc read failure: keep watching.
                None => {}
            }
        });
    if let Err(e) = spawned {
        eprintln!("headroom-mcp: parent-death watchdog not started ({e})");
    }
}

/// True when `HEADROOM_MCP_STATS` is set to a falsy value (#4954).
fn stats_disabled() -> bool {
    std::env::var("HEADROOM_MCP_STATS")
        .map(|v| matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "off" | "0" | "false" | "no"
        ))
        .unwrap_or(false)
}

/// Dispatch one already-decoded JSON-RPC request. Notifications return None.
pub fn handle_jsonrpc_value(ctx: &McpContext, req: RpcRequest) -> Option<RpcResponse> {
    if req.is_notification() {
        return None;
    }
    Some(dispatch(ctx, &req))
}

/// Handle one raw JSON-RPC payload (single object or batch array). Returns
/// None when the payload contains only notifications.
pub fn handle_raw_json(ctx: &McpContext, body: &str) -> Option<String> {
    let value: Value = match serde_json::from_str(body) {
        Ok(v) => v,
        Err(_) => {
            return Some(response_string(RpcResponse::err(
                Value::Null,
                PARSE_ERROR,
                "invalid JSON-RPC request",
            )));
        }
    };

    if let Value::Array(items) = value {
        if items.is_empty() {
            return Some(response_string(RpcResponse::err(
                Value::Null,
                INVALID_REQUEST,
                "empty JSON-RPC batch",
            )));
        }
        let mut responses = Vec::new();
        for item in items {
            match serde_json::from_value::<RpcRequest>(item) {
                Ok(req) => {
                    if let Some(response) = handle_jsonrpc_value(ctx, req) {
                        responses.push(response);
                    }
                }
                Err(_) => responses.push(RpcResponse::err(
                    Value::Null,
                    INVALID_REQUEST,
                    "invalid JSON-RPC request",
                )),
            }
        }
        if responses.is_empty() {
            None
        } else {
            Some(serde_json::to_string(&responses).expect("RpcResponse serialization is infallible"))
        }
    } else {
        match serde_json::from_value::<RpcRequest>(value) {
            Ok(req) => handle_jsonrpc_value(ctx, req).map(response_string),
            Err(_) => Some(response_string(RpcResponse::err(
                Value::Null,
                INVALID_REQUEST,
                "invalid JSON-RPC request",
            ))),
        }
    }
}

fn response_string(response: RpcResponse) -> String {
    serde_json::to_string(&response).expect("RpcResponse serialization is infallible")
}

fn dispatch(ctx: &McpContext, req: &RpcRequest) -> RpcResponse {
    let id = req.id.clone().unwrap_or(Value::Null);
    match req.method.as_str() {
        "initialize" => RpcResponse::ok(
            id,
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "headroom", "version": headroom_core::VERSION},
            }),
        ),
        "ping" => RpcResponse::ok(id, json!({})),
        "tools/list" => RpcResponse::ok(
            id,
            json!({"tools": tools_for(!stats_disabled())}),
        ),
        "tools/call" => {
            let name = req
                .params
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let args = req.params.get("arguments").cloned().unwrap_or(json!({}));
            let result = call_tool(ctx, &name, &args);
            match result {
                Ok(text) => RpcResponse::ok(
                    id,
                    json!({
                        "content": [{"type": "text", "text": text}],
                        "isError": false,
                    }),
                ),
                Err(e) => {
                    // Tool-error text is itself JSON: build it with
                    // serde_json so messages containing quotes or
                    // punctuation never produce invalid JSON.
                    let text = json!({"error": e.to_string()}).to_string();
                    RpcResponse::ok(
                        id,
                        json!({
                            "content": [{"type": "text", "text": text}],
                            "isError": true,
                        }),
                    )
                }
            }
        }
        other => RpcResponse::err(id, METHOD_NOT_FOUND, format!("unknown method: {other}")),
    }
}

fn call_tool(ctx: &McpContext, name: &str, args: &Value) -> Result<String, anyhow::Error> {
    match name {
        "headroom_compress" => {
            let content = args
                .get("content")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("missing required argument: content"))?;
            Ok(compress_tool(ctx, content))
        }
        "headroom_retrieve" => {
            let hash = args
                .get("hash")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("missing required argument: hash"))?;
            Ok(retrieve_tool(ctx, hash))
        }
        "headroom_stats" => {
            if stats_disabled() {
                Err(anyhow::anyhow!(
                    "headroom_stats is disabled by HEADROOM_MCP_STATS"
                ))
            } else {
                Ok(stats_tool(ctx))
            }
        }
        "headroom_read" => {
            let file_path = args
                .get("file_path")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("missing required argument: file_path"))?;
            let fresh = args.get("fresh").and_then(Value::as_bool).unwrap_or(false);
            Ok(read_tool(ctx, file_path, fresh))
        }
        other => Err(anyhow::anyhow!("Unknown tool: {other}")),
    }
}

fn compress_tool(ctx: &McpContext, content: &str) -> String {
    use headroom_core::content::{detect_content_type, ContentType};
    use headroom_core::tokens::EstimatingTokenCounter;
    use headroom_core::transforms::diff_compressor::DiffCompressor;
    use headroom_core::transforms::log_compressor::LogCompressor;
    use headroom_core::transforms::search_compressor::SearchCompressor;
    use headroom_core::transforms::smart_crusher::SmartCrusher;
    use headroom_core::transforms::text_crusher::TextCrusher;

    let counter = EstimatingTokenCounter::default();
    let tokens_before = counter.count_text(content) as i64;

    let (transforms, compressed) = match detect_content_type(content) {
        ContentType::JsonArray => {
            match serde_json::from_str::<Value>(content.trim()) {
                Ok(Value::Array(items)) => {
                    if let Some(densified) =
                        headroom_core::compaction::encode_compacted(&items)
                    {
                        ("compaction".to_string(), densified)
                    } else {
                        let r = SmartCrusher::default().crush_array(&items, "", 1.0);
                        if let Some(orig) = &r.ccr_original {
                            // Opaque-blob stashes: store each leaf under its
                            // marker hash so `<<ccr:HASH,...>>` pointers in
                            // the compressed output are retrievable.
                            stash_blob_leaves(ctx, orig);
                            if let Some(key) = &r.cache_key {
                                stash(ctx, key, orig, "", "smart_crusher");
                            }
                        }
                        (
                            "smart_crusher".to_string(),
                            serde_json::to_string(&r.compressed)
                                .unwrap_or_else(|_| content.to_string()),
                        )
                    }
                }
                _ => ("none".to_string(), content.to_string()),
            }
        }
        ContentType::SearchResults => {
            let r = SearchCompressor::default().compress(content, "", 1.0);
            if let Some(key) = &r.cache_key {
                stash(ctx, key, content, &r.compressed, "search_compressor");
            }
            ("search_compressor".to_string(), r.compressed)
        }
        ContentType::BuildOutput => {
            let r = LogCompressor::default().compress(content, "", 1.0);
            if let Some(key) = &r.cache_key {
                stash(ctx, key, content, &r.compressed, "log_compressor");
            }
            ("log_compressor".to_string(), r.compressed)
        }
        ContentType::GitDiff => {
            let r = DiffCompressor::default().compress(content, "");
            if let Some(key) = &r.cache_key {
                stash(ctx, key, content, &r.compressed, "diff_compressor");
            }
            ("diff_compressor".to_string(), r.compressed)
        }
        ContentType::PlainText => {
            let r = TextCrusher::default().compress(content, "", None);
            ("text_crusher".to_string(), r.compressed)
        }
        // Conservative: leave structured/unknown formats untouched.
        ContentType::Html
        | ContentType::Tabular
        | ContentType::StructuredConfig
        | ContentType::SourceCode => ("none".to_string(), content.to_string()),
    };

    // Only stash + report when something was actually saved.
    let tokens_after = counter.count_text(&compressed) as i64;
    if tokens_after >= tokens_before || compressed == content {
        return json!({
            "compressed": content,
            "hash": null,
            "original_tokens": tokens_before,
            "compressed_tokens": tokens_before,
            "tokens_saved": 0,
            "savings_percent": 0.0,
            "transforms": [transforms],
            "note": "No compression applied (content not compressible or already small).",
        })
        .to_string();
    }

    let _ = transforms;
    let hash = if let Some(store) = &ctx.store {
        store
            .store_original(content, &compressed, tokens_before, tokens_after, None, Some("mcp"))
            .unwrap_or_else(|_| headroom_core::ccr::ccr_hash(content))
    } else {
        headroom_core::ccr::ccr_hash(content)
    };
    let savings_percent = if tokens_before > 0 {
        (1.0 - tokens_after as f64 / tokens_before as f64) * 100.0
    } else {
        0.0
    };
    // Record the MCP-source savings event.
    let event = headroom_store::ledger::SavingsEvent::new_proxy(
        "claude-sonnet-4-5-20250929",
        "mcp",
        tokens_before,
        tokens_after,
    );
    ctx.ledger.record(&event);

    json!({
        "compressed": compressed,
        "hash": hash,
        "original_tokens": tokens_before,
        "compressed_tokens": tokens_after,
        "tokens_saved": tokens_before - tokens_after,
        "savings_percent": (savings_percent * 10.0).round() / 10.0,
        "transforms": [transforms],
        "note": "Original stored with hash=... Use mcp__headroom__headroom_retrieve to get it back.",
    })
    .to_string()
}

fn stash(ctx: &McpContext, key: &str, original: &str, compressed: &str, strategy: &str) {
    if let Some(store) = &ctx.store {
        let counter = headroom_core::tokens::EstimatingTokenCounter::default();
        let _ = store.store_original(
            original,
            compressed,
            counter.count_text(original) as i64,
            counter.count_text(compressed) as i64,
            None,
            Some(strategy),
        );
        let _ = key;
    }
}

/// SmartCrusher opaque-blob stashes: `ccr_original` is a JSON object mapping
/// `<<ccr:HASH,...>>` marker strings to the original leaf strings. Store
/// each leaf under its exact marker hash so `headroom_retrieve` can resolve
/// the markers left behind in the compressed output. Non-object stashes
/// (e.g. the lossy path's full-original string) are ignored.
fn stash_blob_leaves(ctx: &McpContext, ccr_original: &str) {
    let Some(store) = &ctx.store else {
        return;
    };
    let Ok(Value::Object(map)) = serde_json::from_str::<Value>(ccr_original) else {
        return;
    };
    for (marker, leaf) in &map {
        let Value::String(leaf) = leaf else {
            continue;
        };
        let Some(hash) = headroom_core::ccr::extract_ccr_hash(marker) else {
            continue;
        };
        let _ = store.store_original_with_hash(&hash, leaf, Some(marker), Some("smart_crusher"));
    }
}

/// Max file size headroom_read will load (#4525): keeps a rogue
/// `file_path` from OOM-ing the server with a huge file.
pub const READ_MAX_BYTES: u64 = 10 * 1024 * 1024;

/// One error message for every confinement failure (path escapes the
/// workspace, dangling symlink, nonexistent target): callers learn nothing
/// about the filesystem outside the workspace root.
const CONFINEMENT_ERROR: &str = "file_path must resolve inside the workspace root (set HEADROOM_WORKSPACE_ROOT); absolute paths, traversal and out-of-workspace symlinks are rejected";

/// Expired-entry guidance shared by the local store and proxy retrieval
/// paths (#258): the original aged out of the TTL, so the model should
/// re-run the source command for fresh output.
const EXPIRED_GUIDANCE_MESSAGE: &str = "Original content expired (aged out of the CCR store). Re-run the source command or re-read the file to get fresh output.";

/// Workspace root for headroom_read: `HEADROOM_WORKSPACE_ROOT` if set,
/// else the current working directory.
fn workspace_root() -> PathBuf {
    std::env::var("HEADROOM_WORKSPACE_ROOT")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_default()
}

/// Canonicalize `requested` (relative paths resolve against `root`) and
/// require the result to stay inside the canonical `root` (#4525).
/// Symlinks are resolved by canonicalize, so a link pointing outside the
/// workspace is rejected.
fn confined_path(root: &Path, requested: &str) -> Result<PathBuf, String> {
    let root = root
        .canonicalize()
        .map_err(|_| CONFINEMENT_ERROR.to_string())?;
    let requested_path = Path::new(requested);
    let candidate = if requested_path.is_absolute() {
        requested_path.to_path_buf()
    } else {
        root.join(requested_path)
    };
    let canonical = candidate
        .canonicalize()
        .map_err(|_| CONFINEMENT_ERROR.to_string())?;
    if !canonical.starts_with(&root) {
        return Err(CONFINEMENT_ERROR.to_string());
    }
    Ok(canonical)
}

/// Confinement + size-capped file read for headroom_read.
fn read_file_confined(
    root: &Path,
    requested: &str,
    max_bytes: u64,
) -> Result<(PathBuf, String), String> {
    let path = confined_path(root, requested)?;
    let metadata = std::fs::metadata(&path).map_err(|e| format!("read failed: {e}"))?;
    if metadata.len() > max_bytes {
        return Err(format!(
            "file too large: {} bytes exceeds the {} byte limit",
            metadata.len(),
            max_bytes
        ));
    }
    let content = std::fs::read_to_string(&path).map_err(|e| format!("read failed: {e}"))?;
    Ok((path, content))
}

/// headroom_read: read a file with content-hash caching (Python parity;
/// gated behind HEADROOM_MCP_READ=on) confined to the workspace root
/// (#4525). Unchanged re-reads return a light cache marker; fresh=true
/// bypasses the cache.
fn read_tool(ctx: &McpContext, file_path: &str, fresh: bool) -> String {
    let enabled = std::env::var("HEADROOM_MCP_READ")
        .map(|v| v == "on" || v == "1")
        .unwrap_or(false);
    if !enabled {
        return json!({
            "error": "headroom_read is disabled (set HEADROOM_MCP_READ=on to enable)",
        })
        .to_string();
    }
    let (path, content) = match read_file_confined(&workspace_root(), file_path, READ_MAX_BYTES) {
        Ok(v) => v,
        Err(e) => return json!({"error": e}).to_string(),
    };
    let path_key = path.to_string_lossy().to_string();
    let hash = headroom_core::ccr::ccr_hash(&content);
    if !fresh {
        if let Some(cached) = ctx.read_cache.read(&path_key, &hash) {
            if cached == hash {
                return json!({
                    "file_path": file_path,
                    "cache": "unchanged",
                    "hash": hash,
                    "note": "File unchanged since last read; content cached. Use fresh=true to bypass.",
                })
                .to_string();
            }
        }
    }
    if let Some(store) = &ctx.store {
        let counter = headroom_core::tokens::EstimatingTokenCounter::default();
        let _ = store.store_original(
            &content,
            "",
            counter.count_text(&content) as i64,
            counter.count_text(&content) as i64,
            Some("headroom_read"),
            Some("read"),
        );
    }
    ctx.read_cache.write(&path_key, &hash);
    json!({
        "file_path": file_path,
        "content": content,
        "hash": hash,
    })
    .to_string()
}

fn retrieve_tool(ctx: &McpContext, hash: &str) -> String {
    // Accept every supported spelling: bare 12-24 char hash, `<<ccr:HASH>>`
    // pointers, `Retrieve original/more: hash=HASH` phrases, JSON objects.
    let Some(normalized) = headroom_core::ccr::extract_ccr_hash(hash) else {
        return json!({
            "error": "no valid CCR hash found in the provided hash or marker",
        })
        .to_string();
    };
    if let Some(store) = &ctx.store {
        use headroom_store::retrieve::RetrieveOutcome;
        match store.retrieve_outcome(&normalized) {
            RetrieveOutcome::Found(entry) => {
                return json!({
                    "hash": entry.hash,
                    "source": "local",
                    "original_content": entry.original_content,
                    "original_item_count": entry.original_item_count,
                    "compressed_item_count": entry.compressed_item_count,
                    "retrieval_count": entry.retrieval_count,
                })
                .to_string();
            }
            // Stored once but past its TTL (#258): tell the model to
            // re-run the source command for fresh output.
            RetrieveOutcome::Expired => {
                return json!({
                    "error": EXPIRED_GUIDANCE_MESSAGE,
                    "hash": normalized,
                    "outcome": "expired",
                })
                .to_string();
            }
            RetrieveOutcome::Miss => {}
        }
    }
    // Proxy-store fallback: the local store missed (or is unavailable), so
    // ask the shared proxy store before reporting a miss.
    if !ctx.proxy_url.trim().is_empty() {
        match fetch_original_from_proxy(&ctx.proxy_url, &normalized) {
            Some(ProxyFetch::Found(original)) => {
                return json!({
                    "hash": normalized,
                    "source": "proxy",
                    "original_content": original,
                })
                .to_string();
            }
            Some(ProxyFetch::Expired) => {
                return json!({
                    "error": EXPIRED_GUIDANCE_MESSAGE,
                    "hash": normalized,
                    "outcome": "expired",
                })
                .to_string();
            }
            // Network error, timeout or unrecognised response: fail open.
            None => {}
        }
    }
    json!({
        "error": headroom_store::retrieve::CCR_MISS_MESSAGE,
        "hash": normalized,
        "outcome": "miss",
    })
    .to_string()
}

/// Outcome of the proxy retrieval fallback (`{proxy}/v1/retrieve/{hash}`).
enum ProxyFetch {
    /// The proxy store had the original content.
    Found(String),
    /// The proxy stored it once but it aged out of its TTL (#258).
    Expired,
}

/// HTTP timeout for one proxy retrieval attempt (bounded fail-open GET).
const PROXY_FETCH_HTTP_TIMEOUT: Duration = Duration::from_secs(3);
/// Wall-clock bound waiting for the fetch thread; slightly above the HTTP
/// timeout so a responsive proxy is never cut off by the outer wait.
const PROXY_FETCH_WAIT_TIMEOUT: Duration = Duration::from_secs(4);

/// Bounded synchronous GET `{base}/v1/retrieve/{hash}` against the proxy
/// store, used as the fallback when the local store misses. The fetch runs
/// on a dedicated thread with its own current-thread runtime so it is safe
/// both on the stdio loop (no runtime) and inside the HTTP server's Tokio
/// runtime. Returns `None` on any network error, timeout, spawn failure or
/// unrecognised response — the caller fails open to the miss message.
fn fetch_original_from_proxy(base_url: &str, hash: &str) -> Option<ProxyFetch> {
    let (tx, rx) = std::sync::mpsc::channel();
    let url = format!("{}/v1/retrieve/{hash}", base_url.trim_end_matches('/'));
    let spawned = std::thread::Builder::new()
        .name("headroom-mcp-proxy-fetch".to_string())
        .spawn(move || {
            let fetch = (|| {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .ok()?;
                rt.block_on(async {
                    let client = reqwest::Client::builder()
                        .timeout(PROXY_FETCH_HTTP_TIMEOUT)
                        .build()
                        .ok()?;
                    let mut request = client.get(&url);
                    if let Ok(token) = std::env::var("HEADROOM_PROXY_TOKEN") {
                        let token = token.trim();
                        if !token.is_empty() {
                            request = request.bearer_auth(token);
                        }
                    }
                    let response = request.send().await.ok()?;
                    if response.status() == reqwest::StatusCode::GONE {
                        return Some(ProxyFetch::Expired);
                    }
                    if response.status() != reqwest::StatusCode::OK {
                        return None;
                    }
                    let body = response.text().await.ok()?;
                    parse_proxy_body(&body)
                })
            })();
            let _ = tx.send(fetch);
        });
    if spawned.is_err() {
        return None;
    }
    rx.recv_timeout(PROXY_FETCH_WAIT_TIMEOUT).ok().flatten()
}

/// Interpret a proxy retrieve response body: `{"found": true,
/// "original_content": "..."}` (also accepting the `original` alias or a
/// bare JSON string body) is a hit, `"status": "expired"` is the aged-out
/// case, anything else is a miss. Mirrors the contract of the headroom-proxy
/// `/v1/retrieve/{hash}` endpoint.
fn parse_proxy_body(body: &str) -> Option<ProxyFetch> {
    // Bare JSON string: the body is the original content itself.
    if let Ok(Value::String(original)) = serde_json::from_str::<Value>(body) {
        return Some(ProxyFetch::Found(original));
    }
    let value: Value = serde_json::from_str(body).ok()?;
    if value.get("status").and_then(Value::as_str) == Some("expired") {
        return Some(ProxyFetch::Expired);
    }
    if value.get("found").and_then(Value::as_bool) == Some(false) {
        return None;
    }
    let original = value
        .get("original_content")
        .or_else(|| value.get("original"))
        .and_then(Value::as_str)?;
    Some(ProxyFetch::Found(original.to_string()))
}

fn stats_tool(ctx: &McpContext) -> String {
    let events = ctx.ledger.read_all();
    let agg = headroom_store::ledger::aggregate(&events);
    let lifetime = &agg["lifetime"];
    let today = &agg["windows"]["today"];
    let bucket = |v: &Value, key: &str| v[key].as_i64().unwrap_or(0);
    let pct = |saved: i64, before: i64| {
        if before > 0 {
            saved as f64 / before as f64 * 100.0
        } else {
            0.0
        }
    };
    let lifetime_saved = bucket(lifetime, "tokens_saved");
    let lifetime_before = bucket(lifetime, "tokens_before");
    let session_saved = bucket(today, "tokens_saved");
    let session_before = bucket(today, "tokens_before");
    let mut out = json!({
        // Rolling session (24h window) savings.
        "rolling_session": {
            "window": "last 24 hours",
            "compressions": bucket(today, "calls"),
            "total_input_tokens": session_before,
            "total_tokens_saved": session_saved,
            "savings_percent": pct(session_saved, session_before),
            "estimated_cost_saved_usd": today["cost_usd"].as_f64().unwrap_or(0.0),
        },
        // Lifetime (all-time) savings.
        "lifetime": {
            "compressions": bucket(lifetime, "calls"),
            "total_input_tokens": lifetime_before,
            "total_tokens_saved": lifetime_saved,
            "savings_percent": pct(lifetime_saved, lifetime_before),
            "estimated_cost_saved_usd": lifetime["cost_usd"].as_f64().unwrap_or(0.0),
        },
        "recent_events": [],
    });
    if let Some(store) = &ctx.store {
        if let Ok(stats) = store.stats() {
            out["ccr_store"] = json!({
                "entries": stats.entries,
                "max_entries": stats.max_entries,
                "ttl_secs": stats.ttl_secs,
            });
        }
    }
    out.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{env_guard, EnvVarGuard};
    use headroom_store::ccr::CompressionStore;
    use headroom_store::ledger::{SavingsEvent, SavingsLedger};

    fn test_context_with_store(store: Option<CompressionStore>) -> McpContext {
        McpContext {
            store,
            ledger: SavingsLedger::open(std::env::temp_dir().join(format!(
                "headroom-mcp-server-test-{}.jsonl",
                std::process::id()
            ))),
            proxy_url: String::new(),
            read_cache: Default::default(),
        }
    }

    fn test_context() -> McpContext {
        test_context_with_store(Some(CompressionStore::open_memory().expect("memory store")))
    }

    /// Fresh temp workspace directory for headroom_read confinement tests.
    fn temp_workspace(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "headroom-mcp-ws-{}-{tag}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create workspace dir");
        dir
    }

    fn request(id: i64, method: &str, params: Value) -> RpcRequest {
        RpcRequest {
            jsonrpc: "2.0".into(),
            id: Some(json!(id)),
            method: method.into(),
            params,
        }
    }

    #[test]
    fn dispatch_initialize_and_list() {
        let _env = env_guard();
        let ctx = test_context();
        let resp = dispatch(&ctx, &request(1, "initialize", json!({})));
        assert!(resp.result.is_some());

        let resp = dispatch(&ctx, &request(2, "tools/list", json!({})));
        let tools = resp.result.unwrap()["tools"].as_array().unwrap().clone();
        assert_eq!(tools.len(), 4);
    }

    #[test]
    fn unknown_method_is_error() {
        let _env = env_guard();
        let ctx = test_context();
        let resp = dispatch(&ctx, &request(3, "bogus", json!({})));
        assert_eq!(resp.error.unwrap().code, METHOD_NOT_FOUND);
    }

    #[test]
    fn invalid_json_is_parse_error_32700() {
        let ctx = test_context();
        let out = handle_raw_json(&ctx, "{not json").expect("parse error response");
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["error"]["code"], PARSE_ERROR);
    }

    // ---- HEADROOM_MCP_STATS gating (#4954) ----

    #[test]
    fn stats_disabled_truth_table() {
        let _env = env_guard();
        for value in ["off", "OFF", "Off", "0", "false", "FALSE", "no", "No"] {
            let _guard = EnvVarGuard::set("HEADROOM_MCP_STATS", value);
            assert!(stats_disabled(), "value={value}");
        }
        for value in ["on", "1", "true", "yes", ""] {
            let _guard = EnvVarGuard::set("HEADROOM_MCP_STATS", value);
            assert!(!stats_disabled(), "value={value}");
        }
        assert!(!stats_disabled());
    }

    #[test]
    fn stats_off_hides_and_blocks_headroom_stats() {
        let _env = env_guard();
        let _stats = EnvVarGuard::set("HEADROOM_MCP_STATS", "off");
        let ctx = test_context();

        // Hidden from tools/list.
        let resp = dispatch(&ctx, &request(10, "tools/list", json!({})));
        let tools = resp.result.unwrap()["tools"].as_array().unwrap().clone();
        assert_eq!(tools.len(), 3);
        assert!(tools.iter().all(|t| t["name"] != "headroom_stats"));

        // Rejected on tools/call.
        let resp = dispatch(
            &ctx,
            &request(
                11,
                "tools/call",
                json!({"name": "headroom_stats", "arguments": {}}),
            ),
        );
        let result = resp.result.unwrap();
        assert_eq!(result["isError"], true);
        let text = result["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("disabled by HEADROOM_MCP_STATS"), "got: {text}");
    }

    #[test]
    fn stats_on_still_lists_and_calls_headroom_stats() {
        let _env = env_guard();
        let _stats = EnvVarGuard::set("HEADROOM_MCP_STATS", "on");
        let ctx = test_context();
        let resp = dispatch(&ctx, &request(12, "tools/list", json!({})));
        let tools = resp.result.unwrap()["tools"].as_array().unwrap().clone();
        assert_eq!(tools.len(), 4);

        let resp = dispatch(
            &ctx,
            &request(
                13,
                "tools/call",
                json!({"name": "headroom_stats", "arguments": {}}),
            ),
        );
        let result = resp.result.unwrap();
        assert_eq!(result["isError"], false);
    }

    // ---- headroom_read workspace confinement (#4525) ----

    fn read_env(ws: &Path) -> (EnvVarGuard, EnvVarGuard) {
        let read = EnvVarGuard::set("HEADROOM_MCP_READ", "on");
        let root = EnvVarGuard::set("HEADROOM_WORKSPACE_ROOT", &ws.to_string_lossy());
        (read, root)
    }

    fn parse(out: &str) -> Value {
        serde_json::from_str(out).unwrap_or_else(|e| panic!("non-JSON tool output: {out} ({e})"))
    }

    #[test]
    fn read_tool_inside_workspace_succeeds() {
        let _env = env_guard();
        let ws = temp_workspace("read-ok");
        let _guards = read_env(&ws);
        std::fs::write(ws.join("notes.txt"), "hello workspace").unwrap();
        let ctx = test_context();

        // Relative path resolves against the workspace root.
        let v = parse(&read_tool(&ctx, "notes.txt", false));
        assert_eq!(v["content"], "hello workspace");
        assert_eq!(v["file_path"], "notes.txt");
        assert!(v["hash"].as_str().unwrap().len() >= 12);

        // Absolute path inside the workspace is fine too (fresh=true because
        // the canonical path is already in the cache from the read above).
        let abs = ws.join("notes.txt").to_string_lossy().to_string();
        let v = parse(&read_tool(&ctx, &abs, true));
        assert_eq!(v["content"], "hello workspace");

        // Unchanged re-read hits the cache marker.
        let v = parse(&read_tool(&ctx, "notes.txt", false));
        assert_eq!(v["cache"], "unchanged");

        // fresh=true bypasses the cache.
        let v = parse(&read_tool(&ctx, "notes.txt", true));
        assert_eq!(v["content"], "hello workspace");
        assert!(v.get("cache").is_none());
    }

    #[test]
    fn read_tool_is_disabled_by_default() {
        let _env = env_guard();
        let ws = temp_workspace("read-disabled");
        let _guards = read_env(&ws);
        let _off = EnvVarGuard::set("HEADROOM_MCP_READ", "off");
        let ctx = test_context();
        let v = parse(&read_tool(&ctx, "anything.txt", false));
        assert!(v["error"].as_str().unwrap().contains("disabled"));
    }

    #[test]
    fn read_tool_rejects_escaping_paths() {
        let _env = env_guard();
        let ws = temp_workspace("read-escape");
        std::fs::create_dir_all(ws.join("sub")).unwrap();
        std::fs::write(ws.join("sub/ok.txt"), "inside").unwrap();
        let _guards = read_env(&ws);
        let ctx = test_context();

        // Absolute path outside the workspace.
        let v = parse(&read_tool(&ctx, "/etc/passwd", false));
        assert!(v["error"].as_str().unwrap().contains("workspace"));

        // Traversal out of the workspace.
        for bad in [
            "../../etc/passwd",
            "sub/../../../../etc/passwd",
            "sub/../../../../../etc/passwd",
        ] {
            let v = parse(&read_tool(&ctx, bad, false));
            assert!(
                v["error"].as_str().unwrap().contains("workspace"),
                "path={bad} got {}",
                v["error"]
            );
        }

        // Dangling symlink: same confinement error, no existence leak.
        let v = parse(&read_tool(&ctx, "/etc/headroom-definitely-missing", false));
        assert!(v["error"].as_str().unwrap().contains("workspace"));

        // A file inside the workspace still works while escapes fail.
        let v = parse(&read_tool(&ctx, "sub/ok.txt", false));
        assert_eq!(v["content"], "inside");
    }

    #[cfg(unix)]
    #[test]
    fn read_tool_rejects_symlink_escape() {
        let _env = env_guard();
        let ws = temp_workspace("read-symlink");
        std::fs::write(ws.join("inside.txt"), "inside").unwrap();
        std::os::unix::fs::symlink("/etc/passwd", ws.join("escape.txt")).unwrap();
        // Symlink that stays inside the workspace is allowed.
        std::os::unix::fs::symlink("inside.txt", ws.join("internal.txt")).unwrap();
        let _guards = read_env(&ws);
        let ctx = test_context();

        let v = parse(&read_tool(&ctx, "escape.txt", false));
        assert!(
            v["error"].as_str().unwrap().contains("workspace"),
            "symlink escape must be rejected, got {}",
            v["error"]
        );

        let v = parse(&read_tool(&ctx, "internal.txt", false));
        assert_eq!(v["content"], "inside");
    }

    #[test]
    fn read_tool_caps_file_size() {
        assert_eq!(READ_MAX_BYTES, 10 * 1024 * 1024);
        let _env = env_guard();
        let ws = temp_workspace("read-size");
        std::fs::write(ws.join("big.txt"), "0123456789abcdef").unwrap();
        let _guards = read_env(&ws);

        let (path, content) =
            read_file_confined(&ws, "big.txt", 16).expect("small file fits the cap");
        assert_eq!(content, "0123456789abcdef");
        assert!(path.ends_with("big.txt"));

        let err = read_file_confined(&ws, "big.txt", 15).expect_err("over cap must fail");
        assert!(err.contains("file too large"), "got: {err}");
    }

    #[test]
    fn confined_path_uses_env_root_and_falls_back_to_cwd() {
        let _env = env_guard();
        let ws = temp_workspace("confine-root");
        std::fs::write(ws.join("f.txt"), "x").unwrap();
        let root = ws.canonicalize().unwrap();

        // Explicit env root.
        let p = confined_path(&ws, "f.txt").unwrap();
        assert!(p.starts_with(&root));

        // Missing workspace root -> generic confinement error.
        let err = confined_path(Path::new("/nonexistent-root-xyz"), "f.txt")
            .expect_err("bad root must fail");
        assert!(err.contains("workspace"));
    }

    // ---- headroom_retrieve hash & outcome handling ----

    #[test]
    fn retrieve_tool_handles_prefix_and_marker_forms() {
        let _env = env_guard();
        let ctx = test_context();
        let store = ctx.store.as_ref().unwrap();
        let hash = store
            .store_original("original payload text", "compressed", 100, 10, None, Some("mcp"))
            .unwrap();
        assert_eq!(hash.len(), 24);

        // Bare full hash.
        let v = parse(&retrieve_tool(&ctx, &hash));
        assert_eq!(v["original_content"], "original payload text");
        assert_eq!(v["source"], "local");

        // 12-char prefix.
        let v = parse(&retrieve_tool(&ctx, &hash[..12]));
        assert_eq!(v["original_content"], "original payload text");

        // <<ccr:HASH,...>> pointer with suffix and uppercase hash.
        let marker = format!("<<ccr:{},base64,4.5KB>>", hash.to_uppercase());
        let v = parse(&retrieve_tool(&ctx, &marker));
        assert_eq!(v["original_content"], "original payload text");

        // "Retrieve original: hash=HASH" phrase, uppercase.
        let phrase = format!("Retrieve original: hash={}", hash.to_uppercase());
        let v = parse(&retrieve_tool(&ctx, &phrase));
        assert_eq!(v["original_content"], "original payload text");

        // No valid hash at all.
        let v = parse(&retrieve_tool(&ctx, "not-a-hash"));
        assert!(v["error"].as_str().unwrap().contains("no valid CCR hash"));
    }

    #[test]
    fn retrieve_tool_distinguishes_expired_and_miss() {
        let _env = env_guard();
        let ctx = test_context();
        let store = ctx.store.as_ref().unwrap();

        // Unknown hash -> Miss with the model-facing miss message.
        let v = parse(&retrieve_tool(&ctx, "ffffffffffffffffffffffff"));
        assert_eq!(v["outcome"], "miss");
        let miss_msg = v["error"].as_str().unwrap();
        assert!(miss_msg.contains("not found"), "got: {miss_msg}");

        // Expired row -> distinct outcome and re-run guidance.
        let template = store
            .retrieve(
                &store
                    .store_original("seed", "seed", 1, 1, None, Some("mcp"))
                    .unwrap(),
            )
            .expect("seed entry");
        let expired_hash = "feedface001122aabbccdd99";
        let mut expired = template;
        expired.hash = expired_hash.to_string();
        expired.original_content = "aged out".to_string();
        expired.ttl = 60;
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_secs_f64();
        expired.created_at = now - 70.0;
        store.store(expired).unwrap();

        let v = parse(&retrieve_tool(&ctx, expired_hash));
        assert_eq!(v["outcome"], "expired");
        let expired_msg = v["error"].as_str().unwrap();
        assert!(expired_msg.contains("expired"), "got: {expired_msg}");
        assert!(expired_msg.contains("re-run") || expired_msg.contains("Re-run"));
        assert_ne!(expired_msg, miss_msg);
    }

    #[test]
    fn retrieve_tool_without_store_reports_miss() {
        let _env = env_guard();
        let ctx = test_context_with_store(None);
        let v = parse(&retrieve_tool(&ctx, "aabbccddeeff0011"));
        assert_eq!(v["outcome"], "miss");
        assert!(v["error"].as_str().unwrap().contains("not found"));
    }

    // ---- tool-error responses are valid JSON (Critic P2-4) ----

    #[test]
    fn tool_error_text_is_always_valid_json() {
        let _env = env_guard();
        let ctx = test_context();

        // Unknown tool whose name contains quotes and punctuation: the
        // old `{e:?}` formatting emitted invalid JSON here.
        let resp = dispatch(
            &ctx,
            &request(20, "tools/call", json!({"name": "x\"y'z", "arguments": {}})),
        );
        let result = resp.result.unwrap();
        assert_eq!(result["isError"], true);
        let text = result["content"][0]["text"].as_str().unwrap();
        let parsed: Value = serde_json::from_str(text)
            .unwrap_or_else(|e| panic!("invalid JSON tool error: {text} ({e})"));
        assert!(
            parsed["error"].as_str().unwrap().contains("x\"y'z"),
            "got: {text}"
        );

        // Missing required argument: quotes inside the message must not
        // break the JSON either.
        let resp = dispatch(
            &ctx,
            &request(
                21,
                "tools/call",
                json!({"name": "headroom_compress", "arguments": {}}),
            ),
        );
        let result = resp.result.unwrap();
        assert_eq!(result["isError"], true);
        let text = result["content"][0]["text"].as_str().unwrap();
        let parsed: Value = serde_json::from_str(text)
            .unwrap_or_else(|e| panic!("invalid JSON tool error: {text} ({e})"));
        assert!(
            parsed["error"]
                .as_str()
                .unwrap()
                .contains("missing required argument: content"),
            "got: {text}"
        );
    }

    // ---- SmartCrusher opaque-blob leaf storage (Advocate P1-2) ----

    #[test]
    fn compress_stores_opaque_blob_leaves_for_retrieval() {
        let _env = env_guard();
        let ctx = test_context();
        let blob: String = "Abc123+/".repeat(150); // 1200 base64-looking chars
        let content = json!([
            {"id": 0, "msg": "plain object zero"},
            {"id": 1, "msg": "plain object one"},
            {"id": 2, "msg": "plain object two"},
            {"id": 3, "msg": "plain object three"},
            {"id": 4, "payload": blob},
            "plain scalar for mixing",
        ])
        .to_string();

        let out = call_tool(&ctx, "headroom_compress", &json!({"content": content}))
            .expect("compress succeeds");
        let v = parse(&out);
        assert_eq!(v["transforms"][0], "smart_crusher");
        let compressed = v["compressed"].as_str().expect("compressed text");
        let start = compressed
            .find("<<ccr:")
            .expect("blob marker in compressed output");
        let end = start + compressed[start..].find(">>").expect("marker end") + 2;
        let marker = &compressed[start..end];
        assert!(marker.contains("base64"), "marker: {marker}");

        // The exact original leaf comes back via headroom_retrieve.
        let retrieved = parse(
            &call_tool(&ctx, "headroom_retrieve", &json!({"hash": marker}))
                .expect("retrieve succeeds"),
        );
        assert_eq!(retrieved["original_content"], blob, "retrieved leaf");
        assert_eq!(retrieved["source"], "local");
    }

    // ---- proxy retrieval fallback (Advocate P1-4) ----

    use std::sync::{Arc, Mutex};
    use axum::extract::{Path as AxumPath, State as AxumState};
    use axum::http::{header, HeaderMap, StatusCode};
    use axum::response::{IntoResponse, Response};
    use axum::routing::get;
    use axum::Router;

    /// Hash the mock proxy answers with 200 + content; others get 404/410.
    const PROXY_FOUND_HASH: &str = "111111111111111111111111";
    const PROXY_EXPIRED_HASH: &str = "222222222222222222222222";

    #[derive(Default)]
    struct MockProxyState {
        /// Authorization header per received request ("" when absent).
        auth_headers: Mutex<Vec<String>>,
    }

    async fn mock_proxy_retrieve(
        AxumState(state): AxumState<Arc<MockProxyState>>,
        headers: HeaderMap,
        AxumPath(hash): AxumPath<String>,
    ) -> Response {
        state
            .auth_headers
            .lock()
            .unwrap()
            .push(
                headers
                    .get(header::AUTHORIZATION)
                    .and_then(|v| v.to_str().ok())
                    .map(|s| s.to_string())
                    .unwrap_or_default(),
            );
        let (status, body) = if hash == PROXY_FOUND_HASH {
            (
                StatusCode::OK,
                json!({"found": true, "status": "found", "hash": hash, "original_content": "remote original payload"}),
            )
        } else if hash == PROXY_EXPIRED_HASH {
            (
                StatusCode::GONE,
                json!({"found": false, "status": "expired", "hash": hash, "message": "aged out"}),
            )
        } else {
            (
                StatusCode::NOT_FOUND,
                json!({"found": false, "status": "miss", "hash": hash, "message": "not found"}),
            )
        };
        (status, axum::Json(body)).into_response()
    }

    /// Start a mock proxy serving `/v1/retrieve/{hash}` on 127.0.0.1 in a
    /// dedicated thread with its own runtime. The listener is bound before
    /// the thread starts, so the returned URL accepts connections
    /// immediately. Returns the base URL and the request-audit state.
    fn spawn_mock_proxy() -> (String, Arc<MockProxyState>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind mock proxy");
        let addr = listener.local_addr().expect("mock proxy addr");
        let state = Arc::new(MockProxyState::default());
        let app_state = state.clone();
        std::thread::Builder::new()
            .name("headroom-mcp-mock-proxy".to_string())
            .spawn(move || {
                listener.set_nonblocking(true).expect("nonblocking listener");
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("mock proxy runtime");
                rt.block_on(async move {
                    let listener =
                        tokio::net::TcpListener::from_std(listener).expect("tokio listener");
                    let app = Router::new()
                        .route("/v1/retrieve/{hash}", get(mock_proxy_retrieve))
                        .with_state(app_state);
                    axum::serve(listener, app).await.expect("mock proxy serving");
                });
            })
            .expect("spawn mock proxy thread");
        (format!("http://{addr}"), state)
    }

    fn context_with_proxy(base: &str) -> McpContext {
        McpContext {
            proxy_url: base.to_string(),
            ..test_context()
        }
    }

    #[test]
    fn proxy_fallback_found_expired_and_bearer_token() {
        let _env = env_guard();
        let _token = EnvVarGuard::set("HEADROOM_PROXY_TOKEN", "sekrit-token");
        // Trailing slash exercises the URL normalization.
        let (base, state) = spawn_mock_proxy();
        let ctx = context_with_proxy(&format!("{base}/"));

        // Local miss -> proxy hit (200 with found + original_content).
        let v = parse(&retrieve_tool(&ctx, PROXY_FOUND_HASH));
        assert_eq!(v["source"], "proxy");
        assert_eq!(v["hash"], PROXY_FOUND_HASH);
        assert_eq!(v["original_content"], "remote original payload");

        // Proxy 410 Gone -> expired guidance message.
        let v = parse(&retrieve_tool(&ctx, PROXY_EXPIRED_HASH));
        assert_eq!(v["outcome"], "expired");
        let msg = v["error"].as_str().unwrap();
        assert!(msg.contains("expired"), "got: {msg}");
        assert!(msg.to_lowercase().contains("re-run"), "got: {msg}");

        // Proxy miss (404) -> standard miss message.
        let v = parse(&retrieve_tool(&ctx, "333333333333333333333333"));
        assert_eq!(v["outcome"], "miss");
        assert!(v["error"].as_str().unwrap().contains("not found"));

        // Every request carried the bearer token.
        let auths = state.auth_headers.lock().unwrap().clone();
        assert_eq!(auths.len(), 3, "got: {auths:?}");
        assert!(
            auths.iter().all(|a| a == "Bearer sekrit-token"),
            "got: {auths:?}"
        );
    }

    #[test]
    fn proxy_fallback_without_token_sends_no_auth_header() {
        let _env = env_guard();
        // Pin the var explicitly so ambient env cannot leak into the fetch.
        let _token = EnvVarGuard::set("HEADROOM_PROXY_TOKEN", "");
        let (base, state) = spawn_mock_proxy();
        let ctx = context_with_proxy(&base);
        let v = parse(&retrieve_tool(&ctx, PROXY_FOUND_HASH));
        assert_eq!(v["original_content"], "remote original payload");
        let auths = state.auth_headers.lock().unwrap().clone();
        assert_eq!(auths, vec![String::new()]);
    }

    #[test]
    fn proxy_fallback_fails_open_when_proxy_is_unreachable() {
        let _env = env_guard();
        let _token = EnvVarGuard::set("HEADROOM_PROXY_TOKEN", "tok");
        // Reserve a port and release it: the proxy URL points at a closed port.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("reserve port");
        let port = listener.local_addr().expect("addr").port();
        drop(listener);
        let ctx = context_with_proxy(&format!("http://127.0.0.1:{port}"));
        let started = std::time::Instant::now();
        let v = parse(&retrieve_tool(&ctx, PROXY_FOUND_HASH));
        assert_eq!(v["outcome"], "miss");
        assert!(v["error"].as_str().unwrap().contains("not found"));
        assert!(
            started.elapsed() < PROXY_FETCH_WAIT_TIMEOUT + Duration::from_secs(1),
            "fallback must be bounded, took {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn proxy_fallback_does_not_shadow_local_hits() {
        let _env = env_guard();
        let (base, _state) = spawn_mock_proxy();
        let ctx = context_with_proxy(&base);
        let hash = ctx
            .store
            .as_ref()
            .unwrap()
            .store_original("local original", "c", 10, 5, None, Some("mcp"))
            .unwrap();
        let v = parse(&retrieve_tool(&ctx, &hash));
        assert_eq!(v["source"], "local");
        assert_eq!(v["original_content"], "local original");
    }

    #[test]
    fn parse_proxy_body_accepts_found_expired_and_string_forms() {
        let found =
            parse_proxy_body(r#"{"found": true, "status": "found", "original_content": "abc"}"#);
        assert!(matches!(found, Some(ProxyFetch::Found(ref s)) if s == "abc"));
        let alias = parse_proxy_body(r#"{"found": true, "original": "xyz"}"#);
        assert!(matches!(alias, Some(ProxyFetch::Found(ref s)) if s == "xyz"));
        let bare = parse_proxy_body(r#""plain string body""#);
        assert!(matches!(bare, Some(ProxyFetch::Found(ref s)) if s == "plain string body"));
        assert!(matches!(
            parse_proxy_body(r#"{"status": "expired"}"#),
            Some(ProxyFetch::Expired)
        ));
        assert!(parse_proxy_body(r#"{"found": false, "status": "miss"}"#).is_none());
        assert!(parse_proxy_body("not json at all").is_none());
    }

    // ---- headroom_stats output (#102) ----

    #[test]
    fn stats_tool_labels_session_and_lifetime_and_includes_store_stats() {
        let _env = env_guard();
        let ledger_path = std::env::temp_dir().join(format!(
            "headroom-mcp-stats-test-{}-{}.jsonl",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_file(&ledger_path);
        let ctx = McpContext {
            store: Some(CompressionStore::open_memory().unwrap()),
            ledger: SavingsLedger::open(ledger_path),
            proxy_url: String::new(),
            read_cache: Default::default(),
        };
        ctx.ledger
            .record(&SavingsEvent::new_proxy("claude-sonnet-4-5-20250929", "mcp", 1000, 200));
        ctx.store
            .as_ref()
            .unwrap()
            .store_original("some original", "compressed", 1000, 200, None, Some("mcp"))
            .unwrap();

        let v = parse(&stats_tool(&ctx));
        assert_eq!(v["rolling_session"]["total_tokens_saved"], 800);
        assert_eq!(v["rolling_session"]["total_input_tokens"], 1000);
        assert_eq!(v["rolling_session"]["window"], "last 24 hours");
        assert_eq!(v["lifetime"]["total_tokens_saved"], 800);
        assert_eq!(v["lifetime"]["total_input_tokens"], 1000);
        assert_eq!(v["ccr_store"]["entries"], 1);
        assert!(v["ccr_store"]["max_entries"].as_i64().unwrap() > 0);
        assert!(v["ccr_store"]["ttl_secs"].as_i64().unwrap() > 0);
    }

    #[test]
    fn stats_tool_without_store_omits_ccr_block() {
        let _env = env_guard();
        let ledger_path = std::env::temp_dir().join(format!(
            "headroom-mcp-stats-nostore-{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&ledger_path);
        let ctx = McpContext {
            store: None,
            ledger: SavingsLedger::open(ledger_path),
            proxy_url: String::new(),
            read_cache: Default::default(),
        };
        let v = parse(&stats_tool(&ctx));
        assert!(v.get("ccr_store").is_none());
        assert_eq!(v["lifetime"]["total_tokens_saved"], 0);
    }

    // ---- parent-death watchdog (#2185) ----

    #[cfg(all(unix, target_os = "linux"))]
    #[test]
    fn ppid_from_stat_parses_field_4() {
        // comm with spaces and nested parens must not confuse the parser.
        let stat = "1234 (headroom (mcp) serve) R 5 100 1 1 0 ...";
        assert_eq!(ppid_from_stat(stat), Some(5));
        assert_eq!(ppid_from_stat("1234 (plain) S 42"), Some(42));
        assert_eq!(ppid_from_stat(""), None);
        assert_eq!(ppid_from_stat("1234 (nocomm)"), None);
    }

    #[cfg(all(unix, target_os = "linux"))]
    #[test]
    fn current_ppid_is_readable_on_linux() {
        // The test process has a parent (the test harness) while it runs.
        let ppid = current_ppid().expect("/proc/self/stat must be readable");
        assert!(ppid > 0);
    }
}
