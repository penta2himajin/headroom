//! Streamable HTTP transport for the native headroom MCP server.
//!
//! Hardened per upstream #4852: Host/Origin validation (DNS-rebinding
//! defense), optional bearer-token auth (`HEADROOM_MCP_TOKEN`), strict
//! JSON `Content-Type` checking, a 16 MiB default body cap
//! (`HEADROOM_MCP_MAX_BODY_BYTES`, clamped to [1 MiB, 64 MiB]) and a
//! concurrency bound on blocking dispatches.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Value};
use tokio::sync::Semaphore;

use crate::server::{handle_raw_json, McpContext};

pub type SharedMcpContext = Arc<McpContext>;

/// Default request body cap: 16 MiB (lowered from 64 MiB, #4852).
pub const DEFAULT_MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
/// Lower bound for a configured `HEADROOM_MCP_MAX_BODY_BYTES`.
pub const MIN_MAX_BODY_BYTES: usize = 1024 * 1024;
/// Upper bound for a configured `HEADROOM_MCP_MAX_BODY_BYTES`.
pub const MAX_MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
/// Concurrent `spawn_blocking` dispatches allowed at once (#4852): bounds
/// peak memory to `max_body_bytes * MAX_CONCURRENT_DISPATCHES`.
const MAX_CONCURRENT_DISPATCHES: usize = 16;

/// Per-router security configuration (captured from env at build time so
/// tests can pin it and the hot path stays allocation-free).
struct HttpState {
    ctx: SharedMcpContext,
    dispatch_permits: Arc<Semaphore>,
    bearer_token: Option<String>,
    allowed_hosts: Vec<String>,
    allowed_origins: Vec<String>,
}

type SharedHttpState = Arc<HttpState>;

/// Build the stateless Streamable HTTP MCP router.
pub fn build_router(ctx: McpContext) -> Router {
    let state = Arc::new(HttpState {
        ctx: Arc::new(ctx),
        dispatch_permits: Arc::new(Semaphore::new(MAX_CONCURRENT_DISPATCHES)),
        bearer_token: std::env::var("HEADROOM_MCP_TOKEN")
            .ok()
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty()),
        allowed_hosts: env_csv_list("HEADROOM_MCP_ALLOWED_HOSTS")
            .into_iter()
            .filter_map(|h| hostname_of(&h))
            .collect(),
        allowed_origins: env_csv_list("HEADROOM_MCP_ALLOWED_ORIGINS"),
    });
    Router::new()
        .route("/health", get(health))
        .route("/mcp", post(mcp_post).get(mcp_get).delete(mcp_delete))
        .layer(DefaultBodyLimit::max(env_max_body_bytes()))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            request_guard,
        ))
        .with_state(state)
}

/// Bind and serve the Streamable HTTP MCP transport.
pub async fn serve_http(ctx: McpContext, addr: SocketAddr) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    serve_http_listener(ctx, listener).await
}

/// Serve the transport on an already-bound listener (used by tests).
pub async fn serve_http_listener(
    ctx: McpContext,
    listener: tokio::net::TcpListener,
) -> std::io::Result<()> {
    axum::serve(listener, build_router(ctx)).await
}

/// Serve the transport on an already-bound listener with graceful shutdown
/// (used by `headroom-cli` to stop the MCP server cleanly).
pub async fn serve_http_listener_with_shutdown<F>(
    ctx: McpContext,
    listener: tokio::net::TcpListener,
    shutdown: F,
) -> std::io::Result<()>
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    axum::serve(listener, build_router(ctx))
        .with_graceful_shutdown(shutdown)
        .await
}

/// Comma-separated env var -> trimmed, lowercased, non-empty entries.
fn env_csv_list(name: &str) -> Vec<String> {
    std::env::var(name)
        .unwrap_or_default()
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Configured body cap: `HEADROOM_MCP_MAX_BODY_BYTES` clamped into
/// [1 MiB, 64 MiB]; invalid/unset falls back to 16 MiB.
fn env_max_body_bytes() -> usize {
    std::env::var("HEADROOM_MCP_MAX_BODY_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|v| v.clamp(MIN_MAX_BODY_BYTES, MAX_MAX_BODY_BYTES))
        .unwrap_or(DEFAULT_MAX_BODY_BYTES)
}

/// Hostname part of a Host header (or authority) value, lowercased, with
/// any `:port` stripped. IPv6 literals must be bracketed (`[::1]:8080`).
fn hostname_of(value: &str) -> Option<String> {
    let v = value.trim();
    if v.is_empty() {
        return None;
    }
    if let Some(rest) = v.strip_prefix('[') {
        let (name, _) = rest.split_once(']')?;
        return Some(name.to_ascii_lowercase());
    }
    match v.rsplit_once(':') {
        Some((name, port)) if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => {
            Some(name.to_ascii_lowercase())
        }
        _ => Some(v.to_ascii_lowercase()),
    }
}

/// Loopback-only Host policy plus `HEADROOM_MCP_ALLOWED_HOSTS` (#4852):
/// missing/invalid hosts are rejected (DNS-rebinding defense).
fn host_allowed(host: &str, extra: &[String]) -> bool {
    let Some(hostname) = hostname_of(host) else {
        return false;
    };
    matches!(hostname.as_str(), "localhost" | "127.0.0.1" | "::1")
        || extra.iter().any(|h| h == &hostname)
}

/// Origin policy (#4852): requests without an Origin header (native/CLI
/// MCP clients) are allowed; browser origins must be loopback or listed
/// in `HEADROOM_MCP_ALLOWED_ORIGINS`.
fn origin_allowed(origin: &str, extra: &[String]) -> bool {
    let o = origin.trim().to_ascii_lowercase();
    if o.is_empty() {
        return false;
    }
    if extra.iter().any(|e| e == &o) {
        return true;
    }
    let Some((scheme, rest)) = o.split_once("://") else {
        return false;
    };
    if scheme != "http" && scheme != "https" {
        return false;
    }
    let Some(hostname) = hostname_of(rest) else {
        return false;
    };
    matches!(hostname.as_str(), "localhost" | "127.0.0.1" | "::1")
}

/// Constant-time byte comparison so token checks do not leak length or
/// content through timing (#4561).
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b) {
        diff |= x ^ y;
    }
    diff == 0
}

/// `Authorization` header check: case-insensitive `Bearer` scheme (#4561),
/// constant-time token comparison.
fn bearer_matches(auth_header: &str, expected: &str) -> bool {
    let trimmed = auth_header.trim();
    let Some((scheme, token)) = trimmed.split_once(' ') else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("bearer") {
        return false;
    }
    constant_time_eq(token.trim().as_bytes(), expected.as_bytes())
}

/// Request guard: Host/Origin validation for every route, bearer auth on
/// `/mcp` when `HEADROOM_MCP_TOKEN` is set (`/health` stays open).
async fn request_guard(
    State(config): State<SharedHttpState>,
    req: Request,
    next: Next,
) -> Response {
    let headers = req.headers();
    let host = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if !host_allowed(host, &config.allowed_hosts) {
        return forbidden("untrusted Host header");
    }
    if let Some(origin) = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok()) {
        if !origin_allowed(origin, &config.allowed_origins) {
            // Never echo an Access-Control-Allow-Origin for rejected origins.
            return forbidden("untrusted Origin");
        }
    }
    if req.uri().path() == "/mcp" {
        if let Some(expected) = &config.bearer_token {
            let presented = headers
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok());
            let ok = presented
                .map(|auth| bearer_matches(auth, expected))
                .unwrap_or(false);
            if !ok {
                return Response::builder()
                    .status(StatusCode::UNAUTHORIZED)
                    .header(header::WWW_AUTHENTICATE, "Bearer")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"error": "missing or invalid bearer token"}).to_string(),
                    ))
                    .expect("valid 401 response");
            }
        }
    }
    next.run(req).await
}

fn forbidden(message: &str) -> Response {
    json_response(StatusCode::FORBIDDEN, json!({"error": message}))
}

async fn health() -> Response {
    json_response(
        StatusCode::OK,
        json!({"service":"headroom-mcp","status":"healthy"}),
    )
}

async fn mcp_post(
    State(state): State<SharedHttpState>,
    headers: HeaderMap,
    body: String,
) -> Response {
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if !content_type
        .to_ascii_lowercase()
        .starts_with("application/json")
    {
        return json_response(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            json!({"error": "Content-Type must be application/json"}),
        );
    }
    // Bound concurrent dispatches so peak memory stays bounded by
    // max_body_bytes * MAX_CONCURRENT_DISPATCHES (#4852).
    let permit = match state.dispatch_permits.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return json_response(
                StatusCode::TOO_MANY_REQUESTS,
                json!({"error": "too many concurrent MCP dispatches; retry shortly"}),
            )
        }
    };
    let ctx = state.ctx.clone();
    let result = tokio::task::spawn_blocking(move || {
        // Hold the dispatch permit for the duration of the blocking work.
        let _hold = permit;
        handle_raw_json(&ctx, &body)
    })
    .await;
    match result {
        Ok(Some(response_body)) => Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(response_body))
            .expect("valid MCP response"),
        Ok(None) => StatusCode::ACCEPTED.into_response(),
        Err(_) => json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({
                "jsonrpc":"2.0",
                "id":null,
                "error":{"code":-32603,"message":"internal MCP dispatch error"}
            }),
        ),
    }
}

async fn mcp_get() -> Response {
    Response::builder()
        .status(StatusCode::METHOD_NOT_ALLOWED)
        .header(header::ALLOW, "POST, DELETE")
        .body(Body::empty())
        .expect("valid 405 response")
}

async fn mcp_delete() -> Response {
    StatusCode::NO_CONTENT.into_response()
}

fn json_response(status: StatusCode, body: Value) -> Response {
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .expect("valid JSON response")
}

#[cfg(test)]
mod tests {
    // The process-wide env guard is deliberately held across `.await`
    // points: tests run on a current-thread runtime driven by `block_on`,
    // so the guard cannot deadlock and must pin the env for the whole
    // test (routers/handlers read env vars).
    #![allow(clippy::await_holding_lock)]

    use super::*;
    use crate::testutil::{env_guard, EnvVarGuard};
    use headroom_store::ccr::CompressionStore;
    use headroom_store::ledger::SavingsLedger;
    use serde_json::json;

    fn test_context() -> McpContext {
        McpContext {
            store: CompressionStore::open_memory().ok(),
            ledger: SavingsLedger::open(std::env::temp_dir().join(format!(
                "headroom-mcp-http-test-{}.jsonl",
                std::process::id()
            ))),
            proxy_url: "http://127.0.0.1:8787".into(),
            read_cache: Default::default(),
        }
    }

    async fn start_server() -> SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind test listener");
        let addr = listener.local_addr().expect("listener addr");
        tokio::spawn(async move {
            let _ = serve_http_listener(test_context(), listener).await;
        });
        addr
    }

    async fn rpc(client: &reqwest::Client, base: &str, body: Value) -> (StatusCode, Value) {
        let response = client
            .post(format!("{base}/mcp"))
            .json(&body)
            .send()
            .await
            .expect("rpc response");
        let status = response.status();
        let text = response.text().await.expect("rpc body");
        let parsed = serde_json::from_str(&text).unwrap_or(Value::Null);
        (status, parsed)
    }

    #[tokio::test]
    async fn streamable_http_mcp_round_trip() {
        let _env = env_guard();
        let addr = start_server().await;
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();

        let health = client
            .get(format!("{base}/health"))
            .send()
            .await
            .expect("health response");
        assert_eq!(health.status(), StatusCode::OK);
        let health_json: Value = health.json().await.expect("health json");
        assert_eq!(health_json["service"], "headroom-mcp");
        assert_eq!(health_json["status"], "healthy");

        let (status, initialize) = rpc(
            &client,
            &base,
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(initialize["result"]["serverInfo"]["name"], "headroom");

        let (status, tools) = rpc(
            &client,
            &base,
            json!({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            tools["result"]["tools"]
                .as_array()
                .expect("tools array")
                .len(),
            4
        );

        let notification = client
            .post(format!("{base}/mcp"))
            .json(&json!({"jsonrpc":"2.0","method":"notifications/initialized"}))
            .send()
            .await
            .expect("notification response");
        assert_eq!(notification.status(), StatusCode::ACCEPTED);
        assert!(notification
            .text()
            .await
            .expect("notification body")
            .is_empty());

        let padding =
            "compressible repeated JSON payload with enough bytes to cross fifteen kilobytes ";
        let items: Vec<Value> = (0..170)
            .map(|i| json!({"id": i, "kind": "fixture", "message": format!("{padding}{i}")}))
            .collect();
        let original = serde_json::to_string(&Value::Array(items)).expect("fixture json");
        assert!(original.len() > 15 * 1024);

        let (status, compressed_response) = rpc(
            &client,
            &base,
            json!({
                "jsonrpc":"2.0",
                "id":3,
                "method":"tools/call",
                "params":{"name":"headroom_compress","arguments":{"content":original}}
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let compressed_text = compressed_response["result"]["content"][0]["text"]
            .as_str()
            .expect("compress text");
        let compressed: Value = serde_json::from_str(compressed_text).expect("compress json");
        let compressed_payload = compressed["compressed"]
            .as_str()
            .expect("compressed payload");
        assert!(compressed_payload.len() < original.len());
        assert_ne!(compressed_payload, "compaction");
        assert_eq!(compressed["transforms"][0], "compaction");
        let hash = compressed["hash"].as_str().expect("compression hash");
        assert!(!hash.is_empty());

        let (status, retrieved_response) = rpc(
            &client,
            &base,
            json!({
                "jsonrpc":"2.0",
                "id":4,
                "method":"tools/call",
                "params":{"name":"headroom_retrieve","arguments":{"hash":hash}}
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let retrieved_text = retrieved_response["result"]["content"][0]["text"]
            .as_str()
            .expect("retrieve text");
        let retrieved: Value = serde_json::from_str(retrieved_text).expect("retrieve json");
        assert_eq!(
            retrieved["original_content"].as_str(),
            Some(original.as_str())
        );
    }

    #[tokio::test]
    async fn mcp_get_and_delete_methods() {
        let _env = env_guard();
        let addr = start_server().await;
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();
        let get_response = client
            .get(format!("{base}/mcp"))
            .send()
            .await
            .expect("get response");
        assert_eq!(get_response.status(), StatusCode::METHOD_NOT_ALLOWED);
        let delete_response = client
            .delete(format!("{base}/mcp"))
            .send()
            .await
            .expect("delete response");
        assert_eq!(delete_response.status(), StatusCode::NO_CONTENT);
    }

    #[test]
    fn host_policy_accepts_loopback_with_and_without_port() {
        assert!(host_allowed("localhost", &[]));
        assert!(host_allowed("LOCALHOST:8080", &[]));
        assert!(host_allowed("127.0.0.1", &[]));
        assert!(host_allowed("127.0.0.1:3000", &[]));
        assert!(host_allowed("[::1]", &[]));
        assert!(host_allowed("[::1]:8080", &[]));
    }

    #[test]
    fn host_policy_rejects_missing_and_untrusted() {
        assert!(!host_allowed("", &[]));
        assert!(!host_allowed("   ", &[]));
        assert!(!host_allowed("evil.example", &[]));
        assert!(!host_allowed("evil.example:8080", &[]));
        assert!(!host_allowed("127.0.0.2", &[]));
        assert!(!host_allowed("sub.localhost.evil.example", &[]));
        assert!(!host_allowed("[::1", &[])); // malformed bracket literal
    }

    #[test]
    fn host_policy_honors_extra_allowed_hosts_case_insensitively() {
        let extra = vec!["mcp.internal.example".to_string()];
        assert!(host_allowed("MCP.Internal.Example", &extra));
        assert!(host_allowed("mcp.internal.example:9999", &extra));
        assert!(!host_allowed("other.internal.example", &extra));
    }

    #[test]
    fn origin_policy_accepts_loopback_and_extras() {
        assert!(origin_allowed("http://localhost", &[]));
        assert!(origin_allowed("http://localhost:8080", &[]));
        assert!(origin_allowed("https://localhost", &[]));
        assert!(origin_allowed("HTTP://127.0.0.1:3000", &[]));
        assert!(origin_allowed("http://[::1]:8080", &[]));
        let extra = vec!["https://app.internal.example".to_string()];
        assert!(origin_allowed("https://APP.INTERNAL.EXAMPLE", &extra));
    }

    #[test]
    fn origin_policy_rejects_untrusted_and_malformed() {
        assert!(!origin_allowed("", &[]));
        assert!(!origin_allowed("http://evil.example", &[]));
        assert!(!origin_allowed("https://evil.example:8080", &[]));
        assert!(!origin_allowed("file://localhost", &[]));
        assert!(!origin_allowed("null", &[]));
        // Extra origins must match exactly (scheme included), not by host.
        let extra = vec!["https://app.internal.example".to_string()];
        assert!(!origin_allowed("http://app.internal.example", &extra));
    }

    #[test]
    fn bearer_check_is_case_insensitive_and_constant_time() {
        assert!(bearer_matches("Bearer abc", "abc"));
        assert!(bearer_matches("bearer abc", "abc"));
        assert!(bearer_matches("BEARER   abc", "abc"));
        assert!(!bearer_matches("Basic abc", "abc"));
        assert!(!bearer_matches("Bearer wrong", "abc"));
        assert!(!bearer_matches("Bearer abc tail", "abc"));
        assert!(!bearer_matches("Bearer", "abc"));
        assert!(!bearer_matches("", "abc"));
        assert!(constant_time_eq(b"same", b"same"));
        assert!(!constant_time_eq(b"same", b"sane"));
        assert!(!constant_time_eq(b"same", b"samet"));
    }

    #[test]
    fn max_body_bytes_env_is_clamped() {
        let _env = env_guard();
        assert_eq!(env_max_body_bytes(), DEFAULT_MAX_BODY_BYTES);
        let _small = EnvVarGuard::set("HEADROOM_MCP_MAX_BODY_BYTES", "500");
        assert_eq!(env_max_body_bytes(), MIN_MAX_BODY_BYTES);
        let _huge = EnvVarGuard::set("HEADROOM_MCP_MAX_BODY_BYTES", "999999999999");
        assert_eq!(env_max_body_bytes(), MAX_MAX_BODY_BYTES);
        let _mid = EnvVarGuard::set("HEADROOM_MCP_MAX_BODY_BYTES", "8388608");
        assert_eq!(env_max_body_bytes(), 8 * 1024 * 1024);
        let _junk = EnvVarGuard::set("HEADROOM_MCP_MAX_BODY_BYTES", "not-a-number");
        assert_eq!(env_max_body_bytes(), DEFAULT_MAX_BODY_BYTES);
        assert_eq!(DEFAULT_MAX_BODY_BYTES, 16 * 1024 * 1024);
    }

    #[tokio::test]
    async fn loopback_host_and_origin_are_allowed() {
        let _env = env_guard();
        let addr = start_server().await;
        let port = addr.port();
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();
        for (host, origin) in [
            (format!("localhost:{port}"), format!("http://localhost:{port}")),
            (format!("127.0.0.1:{port}"), format!("http://127.0.0.1:{port}")),
            (format!("[::1]:{port}"), "https://localhost".to_string()),
        ] {
            let response = client
                .post(format!("{base}/mcp"))
                .header(reqwest::header::HOST, &host)
                .header(reqwest::header::ORIGIN, &origin)
                .json(&json!({"jsonrpc":"2.0","id":1,"method":"ping","params":{}}))
                .send()
                .await
                .expect("mcp response");
            assert_eq!(response.status(), StatusCode::OK, "host={host} origin={origin}");
        }
    }

    #[tokio::test]
    async fn extra_allowed_hosts_and_origins_are_honored() {
        let _env = env_guard();
        let _hosts = EnvVarGuard::set("HEADROOM_MCP_ALLOWED_HOSTS", "MCP.Internal.Example");
        let _origins =
            EnvVarGuard::set("HEADROOM_MCP_ALLOWED_ORIGINS", "https://app.internal.example");
        let addr = start_server().await;
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();
        let response = client
            .post(format!("{base}/mcp"))
            .header(reqwest::header::HOST, "mcp.internal.example:9410")
            .json(&json!({"jsonrpc":"2.0","id":1,"method":"ping","params":{}}))
            .send()
            .await
            .expect("mcp response");
        assert_eq!(response.status(), StatusCode::OK);

        let response = client
            .post(format!("{base}/mcp"))
            .header(reqwest::header::ORIGIN, "https://app.internal.example")
            .json(&json!({"jsonrpc":"2.0","id":2,"method":"ping","params":{}}))
            .send()
            .await
            .expect("mcp response");
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn untrusted_host_is_rejected_with_403() {
        let _env = env_guard();
        let addr = start_server().await;
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();
        for host in ["evil.example", "evil.example:8080", "localhost.evil.example"] {
            let response = client
                .post(format!("{base}/mcp"))
                .header(reqwest::header::HOST, host)
                .json(&json!({"jsonrpc":"2.0","id":1,"method":"ping","params":{}}))
                .send()
                .await
                .expect("mcp response");
            assert_eq!(response.status(), StatusCode::FORBIDDEN, "host={host}");
        }
    }

    #[tokio::test]
    async fn untrusted_origin_is_rejected_with_403_without_cors_echo() {
        let _env = env_guard();
        let addr = start_server().await;
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();
        let response = client
            .post(format!("{base}/mcp"))
            .header(reqwest::header::ORIGIN, "https://evil.example")
            .json(&json!({"jsonrpc":"2.0","id":1,"method":"ping","params":{}}))
            .send()
            .await
            .expect("mcp response");
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        assert!(
            response
                .headers()
                .get("access-control-allow-origin")
                .is_none(),
            "rejected origins must not be echoed back in CORS headers"
        );
    }

    #[tokio::test]
    async fn bearer_token_is_enforced_on_mcp_only() {
        let _env = env_guard();
        let _token = EnvVarGuard::set("HEADROOM_MCP_TOKEN", "test-token-123");
        let addr = start_server().await;
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();
        let ping = json!({"jsonrpc":"2.0","id":1,"method":"ping","params":{}});

        // Missing token -> 401.
        let response = client
            .post(format!("{base}/mcp"))
            .json(&ping)
            .send()
            .await
            .expect("mcp response");
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

        // Wrong token -> 401.
        let response = client
            .post(format!("{base}/mcp"))
            .header(reqwest::header::AUTHORIZATION, "Bearer wrong-token")
            .json(&ping)
            .send()
            .await
            .expect("mcp response");
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

        // Lowercase scheme with correct token -> 200.
        let response = client
            .post(format!("{base}/mcp"))
            .header(reqwest::header::AUTHORIZATION, "bearer test-token-123")
            .json(&ping)
            .send()
            .await
            .expect("mcp response");
        assert_eq!(response.status(), StatusCode::OK);

        // /health stays unauthenticated.
        let response = client.get(format!("{base}/health")).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn get_mcp_returns_405_with_allow_header() {
        let _env = env_guard();
        let addr = start_server().await;
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();
        let response = client
            .get(format!("{base}/mcp"))
            .send()
            .await
            .expect("get response");
        assert_eq!(response.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(
            response
                .headers()
                .get(header::ALLOW)
                .and_then(|v| v.to_str().ok()),
            Some("POST, DELETE")
        );
    }

    #[tokio::test]
    async fn non_json_content_type_is_rejected_with_415() {
        let _env = env_guard();
        let addr = start_server().await;
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();

        let response = client
            .post(format!("{base}/mcp"))
            .header(reqwest::header::CONTENT_TYPE, "text/plain")
            .body("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}")
            .send()
            .await
            .expect("mcp response");
        assert_eq!(response.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);

        // Charset parameters are fine.
        let response = client
            .post(format!("{base}/mcp"))
            .header(reqwest::header::CONTENT_TYPE, "application/json; charset=utf-8")
            .body("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}")
            .send()
            .await
            .expect("mcp response");
        assert_eq!(response.status(), StatusCode::OK);

        // Missing Content-Type is rejected too.
        let response = client
            .post(format!("{base}/mcp"))
            .body("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}")
            .send()
            .await
            .expect("mcp response");
        assert_eq!(response.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    }

    #[tokio::test]
    async fn invalid_json_body_returns_parse_error_32700() {
        let _env = env_guard();
        let addr = start_server().await;
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();
        let response = client
            .post(format!("{base}/mcp"))
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body("{\"jsonrpc\":\"2.0\",\"id\":1, not json")
            .send()
            .await
            .expect("mcp response");
        assert_eq!(response.status(), StatusCode::OK);
        let body: Value = response.json().await.expect("error json");
        assert_eq!(body["error"]["code"], -32700);
        assert_eq!(body["error"]["message"], "invalid JSON-RPC request");
    }

    #[tokio::test]
    async fn oversize_body_is_rejected_with_413() {
        let _env = env_guard();
        // Clamped to the 1 MiB minimum.
        let _limit = EnvVarGuard::set("HEADROOM_MCP_MAX_BODY_BYTES", "1048576");
        let addr = start_server().await;
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();
        let big = "a".repeat(1024 * 1024 + 4096);
        let response = client
            .post(format!("{base}/mcp"))
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(big)
            .send()
            .await
            .expect("mcp response");
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[tokio::test]
    async fn exhausted_dispatch_permits_return_429() {
        let _env = env_guard();
        let state = Arc::new(HttpState {
            ctx: Arc::new(test_context()),
            dispatch_permits: Arc::new(Semaphore::new(1)),
            bearer_token: None,
            allowed_hosts: Vec::new(),
            allowed_origins: Vec::new(),
        });
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            "application/json".parse().expect("header value"),
        );
        let ok = mcp_post(State(state.clone()), headers.clone(), "{}".to_string()).await;
        assert_eq!(ok.status(), StatusCode::OK);

        // Exhaust the single permit, then confirm the next dispatch is bounded.
        let _held = state.dispatch_permits.clone().try_acquire_owned().unwrap();
        let busy = mcp_post(State(state.clone()), headers, "{}".to_string()).await;
        assert_eq!(busy.status(), StatusCode::TOO_MANY_REQUESTS);
        let bytes = axum::body::to_bytes(busy.into_body(), 1024)
            .await
            .expect("429 body");
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(body["error"].as_str().unwrap().contains("too many concurrent"));
    }

    #[tokio::test]
    async fn listener_with_shutdown_stops_cleanly() {
        let _env = env_guard();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind test listener");
        let addr = listener.local_addr().expect("listener addr");
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            serve_http_listener_with_shutdown(test_context(), listener, async move {
                let _ = rx.await;
            })
            .await
        });
        let client = reqwest::Client::new();
        let response = client
            .get(format!("http://{addr}/health"))
            .send()
            .await
            .expect("health before shutdown");
        assert_eq!(response.status(), StatusCode::OK);
        tx.send(()).expect("signal shutdown");
        handle
            .await
            .expect("join server task")
            .expect("graceful shutdown returns Ok");
    }
}
