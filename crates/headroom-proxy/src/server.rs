//! Axum-based local optimization proxy (default 127.0.0.1:8787).
//!
//! Intercepts Anthropic `/v1/messages` and OpenAI `/v1/chat/completions` /
//! `/v1/responses`, compresses large tool outputs, stashes originals in the
//! CCR store, records savings, and forwards everything else fail-open.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, FromRequest, Path, Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::{any, get, post};
use axum::{Extension, Router};
use headroom_store::ccr::{CompressionStore, StoreConfig};
use headroom_store::ledger::{aggregate, SavingsEvent, SavingsLedger};
use headroom_store::retrieve::RetrieveOutcome;
use serde_json::{json, Value};
use sha2::Digest;

use crate::budget::{self, Budget, BudgetDecision};
use crate::compress_request::{
    compress_request_body, strip_fallback_blocks, CompressOutcome, CompressionSummary,
    RequestCompressConfig, WireFormat,
};
use crate::metrics::Metrics;
use crate::rate_limit::{RateDecision, RateLimiter};
use crate::session::{session_key, SessionTracker};
use crate::streaming::SseAccumulator;
use crate::upstream::{
    resolve_and_validate_override_url, sanitized_request_headers, AgentRoute, Api, ForwardOptions,
    Upstream, ValidatedUpstreamBaseUrl,
};

pub type CcrStore = CompressionStore;

/// Request body cap for provider, passthrough, and compression routes.
const MAX_BODY_BYTES: usize = 128 * 1024 * 1024;
/// Request body cap for control routes.
const CONTROL_MAX_BODY_BYTES: usize = 2 * 1024 * 1024;

/// Constructor configuration for embedders. The CLI may still construct
/// `ProxyState` directly; keep every `ProxyState` field additive-free for that
/// compatibility.
#[derive(Debug, Clone)]
pub struct ProxyConfig {
    pub compression: RequestCompressConfig,
    pub anthropic_base: String,
    pub openai_base: String,
    pub stateless: bool,
    pub rpm: Option<u32>,
    pub tpm: Option<u32>,
    pub budget: Option<Budget>,
    pub cache_mode: bool,
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            compression: RequestCompressConfig::default(),
            anthropic_base: "https://api.anthropic.com".into(),
            openai_base: "https://api.openai.com".into(),
            stateless: false,
            rpm: None,
            tpm: None,
            budget: None,
            cache_mode: true,
        }
    }
}

/// Proxy-wide shared state.
pub struct ProxyState {
    pub config: RequestCompressConfig,
    pub upstream: Upstream,
    pub store: Option<CompressionStore>,
    pub ledger: SavingsLedger,
    pub started: Instant,
    pub version: &'static str,
    pub requests_total: AtomicU64,
    pub requests_compressed: AtomicU64,
    pub tokens_saved_total: AtomicU64,
    pub errors_total: AtomicU64,
    pub by_client: Mutex<BTreeMap<String, u64>>,
    /// RPM/TPM limiter (None limits => always allow).
    pub rate_limiter: RateLimiter,
    /// Optional USD budget (checked against the ledger; advisory).
    pub budget: Option<Budget>,
    /// Prometheus-style counters.
    pub metrics: Metrics,
    /// Cache-mode session prefix tracker.
    pub sessions: SessionTracker,
    /// Cache mode: freeze provider prompt-cache prefixes (default on).
    pub cache_mode: bool,
}

impl ProxyState {
    pub fn new(cfg: ProxyConfig) -> Self {
        Self::new_with_shared(cfg, None, None)
    }

    /// Construct using shared store/ledger handles when they are uniquely owned.
    /// If a store handle is genuinely shared, the default SQLite store is opened;
    /// SQLite WAL then provides the shared cross-listener/cross-process state.
    /// (The store crate does not expose a cloneable connection handle.)
    pub fn new_with_shared(
        cfg: ProxyConfig,
        store: Option<Arc<CcrStore>>,
        ledger: Option<Arc<SavingsLedger>>,
    ) -> Self {
        let upstream = Upstream::new(cfg.anthropic_base, cfg.openai_base).unwrap_or_else(|_| {
            Upstream::new(
                "https://api.anthropic.com".into(),
                "https://api.openai.com".into(),
            )
            .expect("fallback upstream")
        });
        let store = match store {
            Some(shared) => match Arc::try_unwrap(shared) {
                Ok(store) => Some(store),
                Err(_) if !cfg.stateless => CompressionStore::open(&StoreConfig::default()).ok(),
                Err(_) => None,
            },
            None if !cfg.stateless => CompressionStore::open(&StoreConfig::default()).ok(),
            None => None,
        };
        let ledger = match ledger {
            Some(shared) => match Arc::try_unwrap(shared) {
                Ok(ledger) => ledger,
                Err(shared) => SavingsLedger::open(shared.path().to_path_buf()),
            },
            None => SavingsLedger::open_default(),
        };
        Self {
            config: cfg.compression,
            upstream,
            store,
            ledger,
            started: Instant::now(),
            version: headroom_core::VERSION,
            requests_total: AtomicU64::new(0),
            requests_compressed: AtomicU64::new(0),
            tokens_saved_total: AtomicU64::new(0),
            errors_total: AtomicU64::new(0),
            by_client: Mutex::new(BTreeMap::new()),
            rate_limiter: RateLimiter::new(cfg.rpm, cfg.tpm),
            budget: cfg.budget,
            metrics: Metrics::new(),
            sessions: SessionTracker::new(),
            cache_mode: cfg.cache_mode,
        }
    }
}

pub type SharedState = Arc<ProxyState>;

/// Build the full router.
pub fn build_router(state: SharedState) -> Router {
    build_router_with_body_limits(state, CONTROL_MAX_BODY_BYTES, MAX_BODY_BYTES)
}

/// Build the full router with separate control and forwarding body limits.
pub fn build_router_with_body_limits(
    state: SharedState,
    control_max_body_bytes: usize,
    max_body_bytes: usize,
) -> Router {
    let control_routes = Router::new()
        .route("/livez", get(livez))
        .route("/readyz", get(readyz))
        .route("/health", get(livez))
        .route("/favicon.ico", get(favicon))
        .route("/stats", get(stats))
        .route("/metrics", get(metrics_endpoint))
        .route("/v1/retrieve/stats", get(retrieve_stats))
        .route("/v1/retrieve", post(retrieve_post))
        .route("/v1/retrieve/{hash}", get(retrieve_get))
        .layer(DefaultBodyLimit::max(control_max_body_bytes));

    Router::new()
        .route("/v1/compress", post(compress_endpoint))
        .route("/v1/messages", post(anthropic_handler))
        .route("/anthropic/v1/messages", post(anthropic_handler))
        .route("/v1/chat/completions", post(openai_handler))
        .route("/chat/completions", post(openai_handler))
        .route("/v1/responses", post(responses_handler))
        .route("/xai/v1/responses", post(responses_handler))
        .route("/grok/v1/responses", post(responses_handler))
        .route("/chatgpt/responses", post(responses_handler))
        .route("/v1/codex/responses", post(responses_handler))
        .route("/p/{project}/v1/messages", post(anthropic_project_handler))
        .route(
            "/p/{project}/anthropic/v1/messages",
            post(anthropic_project_handler),
        )
        .route(
            "/p/{project}/v1/chat/completions",
            post(openai_project_handler),
        )
        .route(
            "/p/{project}/chat/completions",
            post(openai_project_handler),
        )
        .route("/p/{project}/v1/responses", post(responses_project_handler))
        .route(
            "/p/{project}/v1/codex/responses",
            post(responses_project_handler),
        )
        .route("/p/{project}/{*rest}", any(project_passthrough))
        .fallback(any(passthrough))
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .layer(Extension(ResponsesLimit(max_body_bytes)))
        .merge(control_routes)
        .layer(middleware::from_fn(security_middleware))
        .with_state(state)
}

async fn favicon() -> StatusCode {
    StatusCode::NO_CONTENT
}

async fn security_middleware(req: Request, next: Next) -> Response {
    let path = req.uri().path();
    if path != "/livez" && path != "/readyz" {
        if let Some(origin) = req.headers().get("origin").and_then(|v| v.to_str().ok()) {
            if !origin_allowed(origin) {
                return error_response(StatusCode::FORBIDDEN, "browser origin forbidden");
            }
        }
        if let Some(token) = configured_proxy_token() {
            if !valid_proxy_token(req.headers(), &token) {
                return error_response(StatusCode::UNAUTHORIZED, "unauthorized");
            }
        }
    }
    next.run(req).await
}

fn configured_proxy_token() -> Option<String> {
    std::env::var("HEADROOM_PROXY_TOKEN")
        .ok()
        .filter(|t| !t.is_empty())
}

fn token_eq(got: &str, expected: &str) -> bool {
    use subtle::ConstantTimeEq;
    let a = sha2::Sha256::digest(got.as_bytes());
    let b = sha2::Sha256::digest(expected.as_bytes());
    a.ct_eq(&b).into()
}

fn valid_proxy_token(headers: &HeaderMap, expected: &str) -> bool {
    if let Some(v) = headers
        .get("x-headroom-token")
        .and_then(|v| v.to_str().ok())
    {
        if token_eq(v, expected) {
            return true;
        }
    }
    let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let mut parts = auth.split_whitespace();
    let Some(scheme) = parts.next() else {
        return false;
    };
    let Some(token) = parts.next() else {
        return false;
    };
    scheme.eq_ignore_ascii_case("bearer") && token_eq(token, expected)
}

fn origin_allowed(origin: &str) -> bool {
    if std::env::var("HEADROOM_ALLOWED_ORIGINS")
        .ok()
        .map(|list| {
            list.split(',')
                .map(str::trim)
                .any(|allowed| !allowed.is_empty() && allowed == origin)
        })
        .unwrap_or(false)
    {
        return true;
    }
    let Ok(url) = url::Url::parse(origin) else {
        return false;
    };
    match url.host() {
        Some(url::Host::Domain(d)) => d.trim_end_matches('.').eq_ignore_ascii_case("localhost"),
        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
        None => false,
    }
}

async fn livez(State(state): State<SharedState>) -> Response {
    json_response(
        StatusCode::OK,
        &json!({
            "service": "headroom-proxy", "status": "healthy", "alive": true,
            "version": state.version, "uptime_seconds": state.started.elapsed().as_secs_f64(),
        }),
    )
}

async fn readyz(State(state): State<SharedState>) -> Response {
    let upstream_ready = check_upstream(&state).await;
    json_response(
        StatusCode::OK,
        &json!({
            "service": "headroom-proxy",
            "status": if upstream_ready { "healthy" } else { "degraded" },
            "ready": true, "version": state.version, "timestamp": now_iso(),
            "uptime_seconds": state.started.elapsed().as_secs_f64(),
            "checks": {"upstream": {"enabled": true, "ready": upstream_ready, "url": state.upstream.anthropic_base()}},
            "rust_core": "native",
        }),
    )
}

async fn check_upstream(state: &SharedState) -> bool {
    let url = format!(
        "{}/api/hello",
        state.upstream.anthropic_base().trim_end_matches('/')
    );
    matches!(reqwest::Client::new().head(&url).timeout(std::time::Duration::from_secs(3)).send().await,
        Ok(resp) if resp.status().is_success() || resp.status() == StatusCode::NOT_FOUND)
}

async fn stats(State(state): State<SharedState>) -> Response {
    let by_client = state.by_client.lock().unwrap().clone();
    let events = state.ledger.read_all();
    let aggregate = aggregate(&events);
    let new_input_tokens = state.metrics.get("headroom_new_input_tokens");
    let saved = state.tokens_saved_total.load(Ordering::Relaxed);
    let new_input_savings_percent = if new_input_tokens > 0 {
        saved as f64 / (new_input_tokens + saved) as f64 * 100.0
    } else {
        0.0
    };
    json_response(
        StatusCode::OK,
        &json!({
            "service": "headroom-proxy", "version": state.version,
            "uptime_seconds": state.started.elapsed().as_secs_f64(),
            "api_requests": state.requests_total.load(Ordering::Relaxed),
            "requests_compressed": state.requests_compressed.load(Ordering::Relaxed),
            "tokens_removed": saved,
            "errors": state.errors_total.load(Ordering::Relaxed),
            "by_client": by_client,
            "savings_ledger": state.ledger.path().display().to_string(),
            "tokens": {
                "saved": saved,
                "new_input_tokens": new_input_tokens,
                "new_input_savings_percent": new_input_savings_percent,
            },
            "savings": {"per_project": aggregate["by_project"].clone()},
            "per_project": aggregate["by_project"].clone(),
        }),
    )
}

async fn retrieve_stats(State(state): State<SharedState>) -> Response {
    let Some(store) = &state.store else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "store disabled (stateless)",
        );
    };
    match store.stats() {
        Ok(stats) => json_response(
            StatusCode::OK,
            &json!({
                "entries": stats.entries, "max_entries": stats.max_entries, "ttl_secs": stats.ttl_secs,
            }),
        ),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "store stats failed"),
    }
}

async fn retrieve_post(State(state): State<SharedState>, body: String) -> Response {
    retrieve_by_hash(&state, &body)
}

async fn retrieve_get(State(state): State<SharedState>, Path(hash): Path<String>) -> Response {
    retrieve_by_hash(&state, &hash)
}

fn retrieve_by_hash(state: &SharedState, input: &str) -> Response {
    let Some(hash) = headroom_core::ccr::extract_ccr_hash(input) else {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({"found": false, "error": "missing or invalid hash"}),
        );
    };
    let Some(store) = &state.store else {
        return json_response(
            StatusCode::NOT_FOUND,
            &json!({"found": false, "status": "miss", "message": "store disabled (stateless)", "hash": hash}),
        );
    };
    match store.retrieve_outcome(&hash) {
        RetrieveOutcome::Found(entry) => json_response(
            StatusCode::OK,
            &json!({
                "found": true, "status": "found", "hash": entry.hash,
                "original_content": entry.original_content,
                "original_tokens": entry.original_tokens,
                "original_item_count": entry.original_item_count,
                "compressed_item_count": entry.compressed_item_count,
                "tool_name": entry.tool_name,
                "retrieval_count": entry.retrieval_count,
            }),
        ),
        RetrieveOutcome::Expired => json_response(
            StatusCode::GONE,
            &json!({
                "found": false, "status": "expired", "hash": hash,
                "message": "Content was stored but expired. Re-read the file or re-run the command."
            }),
        ),
        RetrieveOutcome::Miss => json_response(
            StatusCode::NOT_FOUND,
            &json!({
                "found": false, "status": "miss", "hash": hash,
                "message": "Content not found. Re-read the file or re-run the command."
            }),
        ),
    }
}

async fn metrics_endpoint(State(state): State<SharedState>) -> Response {
    let mut out = Response::new(Body::from(state.metrics.render()));
    out.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4"),
    );
    out
}

async fn compress_endpoint(State(state): State<SharedState>, body: axum::body::Bytes) -> Response {
    let parsed: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => return error_response(StatusCode::BAD_REQUEST, "invalid JSON"),
    };
    if !parsed.get("messages").map(Value::is_array).unwrap_or(false) {
        return error_response(StatusCode::BAD_REQUEST, "messages array required");
    }
    let mode = parsed
        .get("mode")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| "default".to_string());
    if mode != "default" && mode != "lossless" {
        return error_response(StatusCode::BAD_REQUEST, "mode must be default or lossless");
    }
    let format = detect_wire_format(&parsed);
    let parsed = strip_fallback_blocks(&parsed).unwrap_or(parsed);
    let counter = headroom_core::tokens::EstimatingTokenCounter::default();
    let count_messages = |v: &Value| -> i64 {
        v.get("messages")
            .and_then(Value::as_array)
            .map(|ms| ms.iter().map(|m| counter.count_message(m) as i64).sum())
            .unwrap_or(0)
    };
    let before = count_messages(&parsed);
    let mut cfg = state.config.clone();
    cfg.lossless = mode == "lossless";
    let store = if cfg.lossless {
        None
    } else {
        state.store.as_ref()
    };
    match compress_request_body(&parsed, format, &cfg, store) {
        Ok(CompressOutcome::Compressed { body, summary }) => json_response(
            StatusCode::OK,
            &json!({
                "messages": body["messages"].clone(), "tokens_before": before,
                "tokens_after": count_messages(&body), "tokens_saved": (before - count_messages(&body)).max(0),
                "transforms": summary.strategies,
            }),
        ),
        Ok(CompressOutcome::Unchanged { .. }) => json_response(
            StatusCode::OK,
            &json!({
                "messages": parsed["messages"].clone(), "tokens_before": before,
                "tokens_after": before, "tokens_saved": 0, "transforms": [],
            }),
        ),
        Err(_) => error_response(StatusCode::INTERNAL_SERVER_ERROR, "compression failed"),
    }
}

fn detect_wire_format(body: &Value) -> WireFormat {
    let Some(messages) = body.get("messages").and_then(Value::as_array) else {
        return WireFormat::Anthropic;
    };
    for m in messages {
        if m.get("role").and_then(Value::as_str) == Some("tool")
            || m.get("tool_call_id").is_some()
            || m.get("tool_calls").is_some()
        {
            return WireFormat::OpenAi;
        }
        if m.get("content")
            .and_then(Value::as_array)
            .map(|blocks| blocks.iter().any(|b| b.get("type").is_some()))
            .unwrap_or(false)
        {
            return WireFormat::Anthropic;
        }
    }
    if body
        .get("model")
        .and_then(Value::as_str)
        .map(|m| m.to_ascii_lowercase().contains("claude"))
        .unwrap_or(false)
    {
        WireFormat::Anthropic
    } else {
        WireFormat::OpenAi
    }
}

async fn anthropic_handler(
    State(state): State<SharedState>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    handle_provider_request(
        state,
        headers,
        body,
        WireFormat::Anthropic,
        Api::Anthropic,
        "/v1/messages",
        None,
    )
    .await
}
async fn openai_handler(
    State(state): State<SharedState>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    handle_provider_request(
        state,
        headers,
        body,
        WireFormat::OpenAi,
        Api::OpenAi,
        "/v1/chat/completions",
        None,
    )
    .await
}
async fn anthropic_project_handler(
    State(state): State<SharedState>,
    Path(project): Path<String>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    handle_provider_request(
        state,
        headers,
        body,
        WireFormat::Anthropic,
        Api::Anthropic,
        "/v1/messages",
        Some(project),
    )
    .await
}
async fn openai_project_handler(
    State(state): State<SharedState>,
    Path(project): Path<String>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    handle_provider_request(
        state,
        headers,
        body,
        WireFormat::OpenAi,
        Api::OpenAi,
        "/v1/chat/completions",
        Some(project),
    )
    .await
}

#[derive(Clone, Copy)]
struct ResponsesLimit(usize);

async fn responses_handler(
    State(state): State<SharedState>,
    Extension(limit): Extension<ResponsesLimit>,
    uri: axum::http::Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let path = uri.path_and_query().map_or(uri.path(), |pq| pq.as_str());
    handle_responses_request(state, headers, body, None, path, limit).await
}

async fn responses_project_handler(
    State(state): State<SharedState>,
    Extension(limit): Extension<ResponsesLimit>,
    Path(project): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_responses_request(state, headers, body, Some(project), "/v1/responses", limit).await
}

fn decode_zstd(body: Bytes, limit: usize) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut decoder = zstd::Decoder::with_buffer(body.as_ref())?;
    decoder.window_log_max(MAX_BODY_BYTES.ilog2())?;
    let mut decoded = Vec::new();
    decoder
        .take((limit as u64).saturating_add(1))
        .read_to_end(&mut decoded)?;
    Ok(decoded)
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn estimate_messages_tokens(v: &Value) -> i64 {
    let counter = headroom_core::tokens::EstimatingTokenCounter::default();
    v.get("messages")
        .and_then(Value::as_array)
        .map(|ms| ms.iter().map(|m| counter.count_message(m) as i64).sum())
        .unwrap_or_else(|| (v.to_string().len() / 4) as i64)
}

async fn base_override_from_headers(
    headers: &HeaderMap,
) -> Result<Option<ValidatedUpstreamBaseUrl>, Box<Response>> {
    let Some(raw) = headers
        .get("x-headroom-base-url")
        .and_then(|v| v.to_str().ok())
    else {
        return Ok(None);
    };
    resolve_and_validate_override_url(raw)
        .await
        .map(Some)
        .map_err(|e| Box::new(error_response(StatusCode::BAD_REQUEST, &e)))
}

/// Pick the upstream for a request so each provider's credential reaches
/// only that provider. Agent routes and requests carrying ChatGPT
/// credentials have fixed hosts and ignore `X-Headroom-Base-URL`.
async fn resolve_route<'p>(
    state: &ProxyState,
    headers: &HeaderMap,
    api: Api,
    path: &'p str,
) -> Result<(Option<ValidatedUpstreamBaseUrl>, &'p str), Box<Response>> {
    let has = |name: &str| headers.get(name).is_some_and(|v| !v.is_empty());
    let chatgpt = has("chatgpt-account-id");
    let agent = state.upstream.agent_route(path);
    let route = agent.as_ref().map(|(route, ..)| *route);
    // The checks below read the first value; the upstream receives them all.
    let duplicated = [
        "authorization",
        "x-api-key",
        "chatgpt-account-id",
        "x-xai-token-auth",
    ]
    .into_iter()
    .any(|name| headers.get_all(name).iter().count() > 1);
    let refusal = match route {
        _ if duplicated => Some("credential headers must not repeat"),
        _ if has("x-api-key") && (chatgpt || route == Some(AgentRoute::ChatGpt)) => {
            Some("an x-api-key cannot go to ChatGPT")
        }
        _ if has("x-xai-token-auth") && route != Some(AgentRoute::Grok) => {
            Some("x-xai-token-auth is accepted only on /grok")
        }
        _ if headers.contains_key("chatgpt-account-id") && !chatgpt => {
            Some("chatgpt-account-id is empty")
        }
        Some(AgentRoute::Xai | AgentRoute::Grok) if chatgpt => {
            Some("ChatGPT credentials cannot go to xAI")
        }
        Some(AgentRoute::ChatGpt) if has("authorization") && !chatgpt => {
            Some("/chatgpt requires chatgpt-account-id; an API key cannot go to ChatGPT")
        }
        None if chatgpt && api == Api::Anthropic => {
            Some("chatgpt-account-id is not accepted on Anthropic routes")
        }
        _ => None,
    };
    if let Some(message) = refusal {
        return Err(Box::new(error_response(StatusCode::BAD_REQUEST, message)));
    }
    match agent {
        Some((_, base, rest)) => Ok((Some(base), rest)),
        None if chatgpt => {
            let (base, rest) = state.upstream.chatgpt_route(path);
            Ok((Some(base), rest))
        }
        None => Ok((base_override_from_headers(headers).await?, path)),
    }
}

async fn handle_provider_request(
    state: SharedState,
    headers: HeaderMap,
    body: axum::body::Bytes,
    format: WireFormat,
    api: Api,
    path: &str,
    path_project: Option<String>,
) -> Response {
    state.requests_total.fetch_add(1, Ordering::Relaxed);
    state.metrics.inc("headroom_requests_total", &[]);
    let client = client_label(&headers);
    let project = headers
        .get("x-headroom-project")
        .and_then(|v| v.to_str().ok())
        .map(sanitize_project)
        .or(path_project);

    let (base_override, forward_path) = match resolve_route(&state, &headers, api, path).await {
        Ok(route) => route,
        Err(resp) => return *resp,
    };
    let mut parsed: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => {
            return forward_raw(&state, headers, body, api, forward_path, base_override).await
        }
    };
    let fallback_stripped = strip_fallback_blocks(&parsed);
    let mut serialized_transformed = fallback_stripped.is_some();
    if let Some(stripped) = fallback_stripped {
        parsed = stripped;
    }

    let mut routed_model = None;
    if api == Api::Anthropic
        && path == "/v1/messages"
        && parsed.is_object()
        && !headers.contains_key("x-headroom-bypass")
    {
        let router = crate::model_router::ModelRouter::from_env();
        if let Some(decision) = router.evaluate(&parsed) {
            state
                .metrics
                .inc("headroom_model_router_decisions_total", &[]);
            if !router.log_only {
                if let Some(obj) = parsed.as_object_mut() {
                    obj.insert("model".to_string(), json!(decision.target_model));
                    serialized_transformed = true;
                    routed_model = parsed
                        .get("model")
                        .and_then(Value::as_str)
                        .map(str::to_string);
                }
            }
        }
    }
    let model = sanitize_model_id(parsed.get("model").and_then(Value::as_str).unwrap_or(""));
    let est_tokens = estimate_messages_tokens(&parsed);
    if let RateDecision::Limited { retry_after_secs } =
        state.rate_limiter.check_and_record(est_tokens, now_ms())
    {
        state.metrics.inc("headroom_rate_limited_total", &[]);
        eprintln!("rate limit: retry after {retry_after_secs}s");
    }
    if let Some(budget) = &state.budget {
        let events = state.ledger.read_all();
        if let BudgetDecision::Exceeded {
            spent_usd,
            limit_usd,
        } = budget::check(&events, budget, now_ms())
        {
            state.metrics.inc("headroom_budget_exceeded_total", &[]);
            eprintln!("budget exceeded: ${spent_usd:.2} > ${limit_usd:.2} (advisory)");
        }
    }

    let mut config = state.config.clone();
    if state.cache_mode {
        if let Some(Value::Array(messages)) = parsed.get("messages") {
            let key = session_key(&parsed);
            config.frozen_message_count = state
                .sessions
                .resolve_with_messages(&key, messages, now_ms(), 600_000)
                .freeze_message_count;
        }
    }

    let original_or_transformed = if serialized_transformed {
        serde_json::to_vec(&parsed).unwrap_or_else(|_| body.to_vec())
    } else {
        body.to_vec()
    };
    let (forward_body, summary) =
        match compress_request_body(&parsed, format, &config, state.store.as_ref()) {
            Ok(CompressOutcome::Compressed { body, summary }) => {
                state.requests_compressed.fetch_add(1, Ordering::Relaxed);
                state.metrics.inc("headroom_compressed_total", &[]);
                (serde_json::to_vec(&body).unwrap_or_default(), Some(summary))
            }
            Ok(CompressOutcome::Unchanged { .. }) => (original_or_transformed, None),
            Err(_) => {
                state.errors_total.fetch_add(1, Ordering::Relaxed);
                (original_or_transformed, None)
            }
        };
    let hdrs = header_vec(&headers);
    match state
        .upstream
        .forward_with_base(
            api,
            Method::POST,
            forward_path,
            &hdrs,
            bytes::Bytes::from(forward_body),
            ForwardOptions {
                base_override: base_override.as_ref(),
                strip_content_encoding: true,
            },
        )
        .await
    {
        Ok(resp) => {
            build_upstream_response(state, resp, summary, &model, &client, project, routed_model)
        }
        Err(_) => {
            state.errors_total.fetch_add(1, Ordering::Relaxed);
            error_response(StatusCode::BAD_GATEWAY, "upstream unreachable")
        }
    }
}

async fn handle_responses_request(
    state: SharedState,
    headers: HeaderMap,
    body: axum::body::Bytes,
    path_project: Option<String>,
    path: &str,
    ResponsesLimit(limit): ResponsesLimit,
) -> Response {
    state.requests_total.fetch_add(1, Ordering::Relaxed);
    state
        .metrics
        .inc("headroom_requests_total", &[("route", "responses")]);
    let client = client_label(&headers);
    let project = headers
        .get("x-headroom-project")
        .and_then(|v| v.to_str().ok())
        .map(sanitize_project)
        .or(path_project);
    // Agent routes keep their path; `/v1/codex/responses` and the project
    // route forward as `/v1/responses`.
    let path = if state.upstream.agent_route(path).is_some() {
        path
    } else {
        "/v1/responses"
    };
    let (base_override, path) = match resolve_route(&state, &headers, Api::OpenAi, path).await {
        Ok(route) => route,
        Err(resp) => return *resp,
    };
    let mut encodings = headers.get_all("content-encoding").iter();
    let body = match (encodings.next(), encodings.next()) {
        (None, _) => body,
        (Some(v), None) if v.as_bytes().eq_ignore_ascii_case(b"identity") => body,
        (Some(v), None) if v.as_bytes().eq_ignore_ascii_case(b"zstd") => {
            match tokio::task::spawn_blocking(move || decode_zstd(body, limit)).await {
                Ok(Ok(decoded)) if decoded.len() <= limit => Bytes::from(decoded),
                Ok(Ok(_)) => {
                    return error_response(StatusCode::PAYLOAD_TOO_LARGE, "body too large")
                }
                Ok(Err(_)) => return error_response(StatusCode::BAD_REQUEST, "invalid zstd body"),
                Err(_) => {
                    return error_response(StatusCode::INTERNAL_SERVER_ERROR, "decoder failed")
                }
            }
        }
        _ => {
            return error_response(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "unsupported content encoding",
            )
        }
    };
    let mut parsed: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => {
            return forward_raw(&state, headers, body, Api::OpenAi, path, base_override).await
        }
    };
    let mut transformed = false;
    if let Some(stripped) = crate::responses::strip_orphaned_web_search_calls(&parsed) {
        parsed = stripped;
        transformed = true;
    }
    let model = sanitize_model_id(parsed.get("model").and_then(Value::as_str).unwrap_or(""));
    let est_tokens = (serde_json::to_vec(&parsed).map(|v| v.len()).unwrap_or(0) / 4).max(1) as i64;
    let _ = state.rate_limiter.check_and_record(est_tokens, now_ms());
    let original_or_transformed = if transformed {
        serde_json::to_vec(&parsed).unwrap_or_else(|_| body.to_vec())
    } else {
        body.to_vec()
    };
    let (forward_body, summary) = match crate::responses::compress_responses_body(
        &parsed,
        &state.config,
        state.store.as_ref(),
    ) {
        Ok(CompressOutcome::Compressed { body, summary }) => {
            state.requests_compressed.fetch_add(1, Ordering::Relaxed);
            state
                .metrics
                .inc("headroom_compressed_total", &[("route", "responses")]);
            (serde_json::to_vec(&body).unwrap_or_default(), Some(summary))
        }
        Ok(CompressOutcome::Unchanged { .. }) => (original_or_transformed, None),
        Err(_) => {
            state.errors_total.fetch_add(1, Ordering::Relaxed);
            (original_or_transformed, None)
        }
    };
    let hdrs = header_vec(&headers);
    match state
        .upstream
        .forward_with_base(
            Api::OpenAi,
            Method::POST,
            path,
            &hdrs,
            bytes::Bytes::from(forward_body),
            ForwardOptions {
                base_override: base_override.as_ref(),
                strip_content_encoding: true,
            },
        )
        .await
    {
        Ok(resp) => build_upstream_response(state, resp, summary, &model, &client, project, None),
        Err(_) => {
            state.errors_total.fetch_add(1, Ordering::Relaxed);
            error_response(StatusCode::BAD_GATEWAY, "upstream unreachable")
        }
    }
}

fn build_upstream_response(
    state: SharedState,
    resp: reqwest::Response,
    summary: Option<CompressionSummary>,
    model: &str,
    client: &str,
    project: Option<String>,
    routed_model: Option<String>,
) -> Response {
    let status = resp.status();
    let resp_headers = resp.headers().clone();
    let is_sse = resp_headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(|ct| ct.contains("text/event-stream"))
        .unwrap_or(false);
    let mut out = if is_sse {
        let usage_stream = futures_util::stream::unfold(
            (
                resp.bytes_stream(),
                SseAccumulator::new(),
                Arc::clone(&state),
            ),
            |(mut stream, mut acc, state)| async move {
                use futures_util::StreamExt;
                match stream.next().await {
                    Some(Ok(bytes)) => {
                        if let Ok(text) = std::str::from_utf8(&bytes) {
                            acc.feed(text);
                        }
                        Some((Ok(bytes), (stream, acc, state)))
                    }
                    Some(Err(e)) => Some((Err(std::io::Error::other(e)), (stream, acc, state))),
                    None => {
                        let usage = acc.finish();
                        if usage.input_tokens > 0 || usage.output_tokens > 0 {
                            state.metrics.inc("headroom_sse_usage_observed", &[]);
                            let uncached =
                                (usage.input_tokens - usage.cache_read_input_tokens).max(0) as u64;
                            let new_input =
                                uncached + usage.cache_creation_input_tokens.max(0) as u64;
                            state
                                .metrics
                                .add("headroom_new_input_tokens", &[], new_input);
                            state.metrics.add(
                                "headroom_output_tokens",
                                &[],
                                usage.output_tokens.max(0) as u64,
                            );
                        }
                        None
                    }
                }
            },
        );
        Response::new(Body::from_stream(usage_stream))
    } else {
        Response::new(Body::from_stream(resp.bytes_stream()))
    };
    copy_response_headers(&mut out, &resp_headers);
    if let Some(target) = routed_model {
        if let Ok(v) = HeaderValue::from_str(&target) {
            out.headers_mut().insert("x-headroom-routed-model", v);
        }
    }
    *out.status_mut() = status;
    record_savings(&state, &summary, model, client, project.as_deref());
    out
}

fn record_savings(
    state: &SharedState,
    summary: &Option<CompressionSummary>,
    model: &str,
    client: &str,
    project: Option<&str>,
) {
    if let Some(s) = summary {
        state
            .tokens_saved_total
            .fetch_add(s.tokens_saved() as u64, Ordering::Relaxed);
        let mut clients = state.by_client.lock().unwrap();
        *clients.entry(client.to_string()).or_insert(0) += 1;
        let mut event = SavingsEvent::new_proxy(model, client, s.tokens_before, s.tokens_after);
        if let Some(project) = project.filter(|p| !p.is_empty()) {
            event = event.with_project(project);
        }
        state.ledger.record(&event);
    }
}

fn select_api(path: &str) -> Api {
    const OPENAI_PREFIXES: &[&str] = &[
        "/v1/chat",
        "/chat/",
        "/v1/responses",
        "/responses",
        "/v1/codex",
        "/codex",
        "/backend-api",
        "/v1/live",
        "/live",
        "/v1/models",
        "/v1/embeddings",
        "/v1/moderations",
        "/v1/audio",
        "/v1/images",
        "/v1/realtime",
        "/v1/alpha/search",
    ];
    if OPENAI_PREFIXES.iter().any(|p| path.starts_with(p)) {
        Api::OpenAi
    } else {
        Api::Anthropic
    }
}

fn client_label(headers: &HeaderMap) -> String {
    sanitize_label(
        headers
            .get("user-agent")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.split('/').next().unwrap_or(s))
            .unwrap_or("unknown"),
    )
}

pub fn sanitize_model_id(raw: &str) -> String {
    sanitize_label(raw)
}

fn sanitize_project(raw: &str) -> String {
    sanitize_label(raw)
}

fn sanitize_label(raw: &str) -> String {
    let cleaned: String = raw.chars().filter(|c| !c.is_control()).take(128).collect();
    let cleaned = cleaned.trim();
    if cleaned.is_empty() {
        "other".into()
    } else {
        cleaned.chars().take(128).collect()
    }
}

fn header_vec(headers: &HeaderMap) -> Vec<(String, String)> {
    headers
        .iter()
        .map(|(k, v)| (k.as_str().to_string(), v.to_str().unwrap_or("").to_string()))
        .collect()
}

async fn project_passthrough(
    State(state): State<SharedState>,
    Path((_project, rest)): Path<(String, String)>,
    req: Request,
) -> Response {
    let query = req
        .uri()
        .query()
        .map(|q| format!("?{q}"))
        .unwrap_or_default();
    let path = format!("/{rest}{query}");
    passthrough_inner(state, req, path).await
}

async fn passthrough(State(state): State<SharedState>, req: Request) -> Response {
    let path_query = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| req.uri().path().to_string());
    passthrough_inner(state, req, path_query).await
}

async fn passthrough_inner(state: SharedState, req: Request, path_query: String) -> Response {
    let api = select_api(&path_query);
    let method = req.method().clone();
    let (base_override, path) = match resolve_route(&state, req.headers(), api, &path_query).await {
        Ok(route) => route,
        Err(resp) => return *resp,
    };
    let headers = header_vec(req.headers());
    // The extractor applies the route's limit and detects LengthLimitError
    // inside Axum's body error wrappers before selecting the rejection status.
    let body = match Bytes::from_request(req, &state).await {
        Ok(b) => b,
        Err(err) if err.status() == StatusCode::PAYLOAD_TOO_LARGE => {
            return error_response(StatusCode::PAYLOAD_TOO_LARGE, "body too large");
        }
        Err(err) => return error_response(err.status(), "body read failed"),
    };
    match state
        .upstream
        .forward_with_base(
            api,
            method,
            path,
            &headers,
            body,
            ForwardOptions {
                base_override: base_override.as_ref(),
                strip_content_encoding: false,
            },
        )
        .await
    {
        Ok(resp) => {
            let status = resp.status();
            let resp_headers = resp.headers().clone();
            let mut out = Response::new(Body::from_stream(resp.bytes_stream()));
            copy_response_headers(&mut out, &resp_headers);
            *out.status_mut() = status;
            out
        }
        Err(_) => error_response(StatusCode::BAD_GATEWAY, "upstream unreachable"),
    }
}

async fn forward_raw(
    state: &SharedState,
    headers: HeaderMap,
    body: axum::body::Bytes,
    api: Api,
    path: &str,
    base_override: Option<ValidatedUpstreamBaseUrl>,
) -> Response {
    let hdrs = header_vec(&headers);
    match state
        .upstream
        .forward_with_base(
            api,
            Method::POST,
            path,
            &hdrs,
            body,
            ForwardOptions {
                base_override: base_override.as_ref(),
                strip_content_encoding: true,
            },
        )
        .await
    {
        Ok(resp) => {
            let status = resp.status();
            let resp_headers = resp.headers().clone();
            let mut out = Response::new(Body::from_stream(resp.bytes_stream()));
            copy_response_headers(&mut out, &resp_headers);
            *out.status_mut() = status;
            out
        }
        Err(_) => error_response(StatusCode::BAD_GATEWAY, "upstream unreachable"),
    }
}

fn copy_response_headers(out: &mut Response, headers: &HeaderMap) {
    let pairs: Vec<(String, String)> = headers
        .iter()
        .map(|(k, v)| (k.as_str().to_string(), v.to_str().unwrap_or("").to_string()))
        .collect();
    for (name, value) in sanitized_request_headers(&pairs, false) {
        if let (Ok(name), Ok(value)) = (
            HeaderName::from_bytes(name.as_bytes()),
            HeaderValue::from_bytes(value.as_bytes()),
        ) {
            out.headers_mut().insert(name, value);
        }
    }
}

fn json_response(status: StatusCode, body: &Value) -> Response {
    let bytes = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    let mut out = Response::new(Body::from(bytes));
    *out.status_mut() = status;
    out.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    out
}

fn error_response(status: StatusCode, message: &str) -> Response {
    json_response(status, &json!({"error": message}))
}

fn now_iso() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let secs = now.as_secs() as i64;
    let millis = now.subsec_millis();
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400);
    let (h, mi, s) = (tod / 3600, (tod % 3600) / 60, tod % 60);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 - doe / 36524 + doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{millis:03}Z")
}

pub async fn serve(state: SharedState, addr: std::net::SocketAddr) -> std::io::Result<()> {
    run(state, addr).await
}

pub async fn serve_listener(
    state: SharedState,
    listener: tokio::net::TcpListener,
) -> std::io::Result<()> {
    axum::serve(listener, build_router(state)).await
}

pub async fn serve_listener_with_shutdown<F>(
    state: SharedState,
    listener: tokio::net::TcpListener,
    shutdown: F,
) -> std::io::Result<()>
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    axum::serve(listener, build_router(state))
        .with_graceful_shutdown(shutdown)
        .await
}

/// Start the server on `addr`.
pub async fn run(state: SharedState, addr: std::net::SocketAddr) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    serve_listener(state, listener).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_ids_are_sanitized() {
        assert_eq!(sanitize_model_id("claude\nsonnet"), "claudesonnet");
        assert_eq!(sanitize_model_id(""), "other");
        assert_eq!(sanitize_model_id(&"x".repeat(200)).len(), 128);
    }

    #[test]
    fn proxy_token_comparison_accepts_bearer_and_control_header() {
        std::env::set_var("HEADROOM_PROXY_TOKEN", "secret");
        let mut h = HeaderMap::new();
        h.insert("authorization", HeaderValue::from_static("bearer secret"));
        assert!(valid_proxy_token(&h, "secret"));
        let mut h = HeaderMap::new();
        h.insert("x-headroom-token", HeaderValue::from_static("wrong"));
        assert!(!valid_proxy_token(&h, "secret"));
        std::env::remove_var("HEADROOM_PROXY_TOKEN");
    }

    #[test]
    fn browser_origin_rules() {
        assert!(origin_allowed("http://localhost:3000"));
        assert!(origin_allowed("http://127.0.0.1:3000"));
        assert!(origin_allowed("http://[::1]:3000"));
        assert!(!origin_allowed("https://evil.example"));
    }

    #[test]
    fn project_base_url_joining_uses_proxy_helper() {
        assert_eq!(
            crate::upstream::join_base_and_path("https://x/v1", "/v1/messages"),
            "https://x/v1/messages"
        );
    }
}
