use std::net::SocketAddr;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use headroom_proxy::compress_request::RequestCompressConfig;
use headroom_proxy::server::{build_router, build_router_with_body_limits, ProxyState};
use headroom_proxy::upstream::{AgentBases, ForwardOptions, Upstream};
use headroom_store::ccr::CompressionStore;
use headroom_store::ledger::SavingsLedger;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Mutex as AsyncMutex;
use tower::ServiceExt;

static ENV_LOCK: AsyncMutex<()> = AsyncMutex::const_new(());

struct EnvGuard {
    _lock: tokio::sync::MutexGuard<'static, ()>,
    saved: Vec<(&'static str, Option<String>)>,
}

impl EnvGuard {
    async fn acquire(keys: &[&'static str]) -> Self {
        let lock = ENV_LOCK.lock().await;
        let saved = keys
            .iter()
            .map(|key| (*key, std::env::var(key).ok()))
            .collect();
        Self { _lock: lock, saved }
    }

    fn set_var(&self, key: &'static str, value: &str) {
        debug_assert!(self.saved.iter().any(|(tracked, _)| *tracked == key));
        std::env::set_var(key, value);
    }

    fn remove_var(&self, key: &'static str) {
        debug_assert!(self.saved.iter().any(|(tracked, _)| *tracked == key));
        std::env::remove_var(key);
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (key, original) in self.saved.iter().rev() {
            match original {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }
}

const PROXY_ENV_KEYS: &[&str] = &[
    "HEADROOM_PROXY_TOKEN",
    "HEADROOM_ALLOWED_ORIGINS",
    "HEADROOM_ALLOW_PRIVATE_UPSTREAM",
    "HEADROOM_MODEL_ROUTER_ENABLED",
    "HEADROOM_MODEL_ROUTER_LOG_ONLY",
    "HEADROOM_MODEL_ROUTES",
    "HEADROOM_PROTECT_TOOL_RESULTS",
];

async fn isolated_proxy_env() -> EnvGuard {
    let guard = EnvGuard::acquire(PROXY_ENV_KEYS).await;
    for key in PROXY_ENV_KEYS {
        guard.remove_var(key);
    }
    guard
}

fn test_state(upstream: &str) -> Arc<ProxyState> {
    state_with(Upstream::new(upstream.into(), upstream.into()).unwrap())
}

fn state_with(upstream: Upstream) -> Arc<ProxyState> {
    let ledger_path = std::env::temp_dir().join(format!(
        "headroom-proxy-test-{}-{}.jsonl",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    Arc::new(ProxyState {
        config: RequestCompressConfig::default(),
        upstream,
        store: Some(CompressionStore::open_memory().unwrap()),
        ledger: SavingsLedger::open(ledger_path),
        started: std::time::Instant::now(),
        version: "test",
        requests_total: AtomicU64::new(0),
        requests_compressed: AtomicU64::new(0),
        tokens_saved_total: AtomicU64::new(0),
        errors_total: AtomicU64::new(0),
        by_client: Mutex::new(Default::default()),
        rate_limiter: headroom_proxy::rate_limit::RateLimiter::new(None, None),
        budget: None,
        metrics: headroom_proxy::metrics::Metrics::new(),
        sessions: headroom_proxy::session::SessionTracker::new(),
        cache_mode: true,
    })
}

async fn read_http_request(socket: &mut tokio::net::TcpStream) -> String {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    loop {
        let n = socket.read(&mut tmp).await.unwrap();
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(head_end) = find_subslice(&buf, b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
            let len = head
                .lines()
                .filter_map(|l| l.split_once(':'))
                .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                .and_then(|(_, v)| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            if buf.len() >= head_end + 4 + len {
                break;
            }
        }
        if buf.len() > 16 * 1024 * 1024 {
            break;
        }
    }
    String::from_utf8_lossy(&buf).to_string()
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

async fn spawn_sequence(responses: Vec<&'static str>) -> (SocketAddr, Arc<Mutex<Vec<String>>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_task = Arc::clone(&seen);
    tokio::spawn(async move {
        for response in responses {
            let (mut socket, _) = listener.accept().await.unwrap();
            let req = read_http_request(&mut socket).await;
            seen_task.lock().unwrap().push(req);
            socket.write_all(response.as_bytes()).await.unwrap();
            let _ = socket.shutdown().await;
        }
    });
    (addr, seen)
}

fn json_response() -> &'static str {
    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}"
}

#[tokio::test]
async fn upstream_retries_429_strips_dynamic_headers_and_avoids_duplicate_v1() {
    let (addr, seen) = spawn_sequence(vec![
        "HTTP/1.1 429 Too Many Requests\r\nretry-after: 0\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
        json_response(),
    ]).await;
    let upstream = Upstream::new(format!("http://{addr}/v1"), format!("http://{addr}/v1")).unwrap();
    let headers = vec![
        (
            "connection".to_string(),
            "X-Dynamic, keep-alive".to_string(),
        ),
        ("x-dynamic".to_string(), "drop".to_string()),
        ("content-encoding".to_string(), "gzip".to_string()),
        ("x-headroom-token".to_string(), "drop".to_string()),
        ("authorization".to_string(), "Bearer keep".to_string()),
    ];
    let resp = upstream
        .forward_with_base(
            headroom_proxy::upstream::Api::Anthropic,
            axum::http::Method::POST,
            "/v1/messages",
            &headers,
            bytes::Bytes::from_static(b"{}"),
            ForwardOptions {
                base_override: None,
                strip_content_encoding: true,
            },
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2, "429 must be retried once");
    assert!(
        seen[1].starts_with("POST /v1/messages "),
        "no duplicate /v1: {}",
        seen[1]
    );
    assert!(!seen[1].to_ascii_lowercase().contains("x-dynamic"));
    assert!(!seen[1].to_ascii_lowercase().contains("content-encoding"));
    assert!(!seen[1].to_ascii_lowercase().contains("x-headroom-token"));
    assert!(seen[1]
        .to_ascii_lowercase()
        .contains("authorization: bearer keep"));
}

#[tokio::test]
async fn security_favicon_compress_retrieve_and_stats_endpoints() {
    let _env = isolated_proxy_env().await;
    _env.set_var("HEADROOM_PROXY_TOKEN", "secret");
    let state = test_state("http://127.0.0.1:9");
    let app = build_router(state);

    let get = |path: &str, token: bool, origin: Option<&str>| {
        let mut b = Request::builder().method("GET").uri(path);
        if token {
            b = b.header("authorization", "Bearer secret");
        }
        if let Some(o) = origin {
            b = b.header("origin", o);
        }
        b.body(Body::empty()).unwrap()
    };
    for path in ["/stats", "/v1/messages", "/v1/other", "/p/example/v1/other"] {
        assert_eq!(
            app.clone()
                .oneshot(get(path, false, None))
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED,
            "{path}"
        );
    }
    assert_eq!(
        app.clone()
            .oneshot(get("/livez", false, None))
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        app.clone()
            .oneshot(get("/stats", true, Some("https://evil.example")))
            .await
            .unwrap()
            .status(),
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        app.clone()
            .oneshot(get("/favicon.ico", true, None))
            .await
            .unwrap()
            .status(),
        StatusCode::NO_CONTENT
    );

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/compress")
                .header("authorization", "Bearer secret")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"claude-sonnet","messages":[{"role":"user","content":"hello"}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert!(v.get("messages").is_some());
    assert!(v.get("tokens_before").is_some());
    assert!(v.get("tokens_saved").is_some());
    assert!(v.get("transforms").is_some());

    let resp = app
        .clone()
        .oneshot(get("/v1/retrieve/stats", true, None))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["entries"], serde_json::json!(0));
    assert!(v["max_entries"].as_u64().unwrap() > 0);
    assert!(v["ttl_secs"].as_u64().unwrap() > 0);

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/retrieve")
                .header("authorization", "Bearer secret")
                .body(Body::from(r#"{"hash":"aaaaaaaaaaaa"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["status"], serde_json::json!("miss"));

    let resp = app
        .clone()
        .oneshot(get("/stats", true, None))
        .await
        .unwrap();
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["tokens"]["new_input_tokens"], serde_json::json!(0));
    assert_eq!(
        v["tokens"]["new_input_savings_percent"],
        serde_json::json!(0.0)
    );
    assert!(v.get("per_project").is_some());
}

#[tokio::test]
async fn ssrf_override_is_bad_request_and_private_opt_in_routes_to_override() {
    let _env = isolated_proxy_env().await;
    _env.remove_var("HEADROOM_ALLOW_PRIVATE_UPSTREAM");
    let state = test_state("http://127.0.0.1:9");
    let app = build_router(state);
    let body = r#"{"model":"claude-sonnet","messages":[{"role":"user","content":"hi"}]}"#;
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .header("x-headroom-base-url", "http://127.0.0.1:1")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    _env.set_var("HEADROOM_ALLOW_PRIVATE_UPSTREAM", "1");
    let (addr, seen) = spawn_sequence(vec![json_response()]).await;
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .header("x-headroom-base-url", format!("http://{addr}/v1"))
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    assert!(seen.lock().unwrap()[0].starts_with("POST /v1/messages "));
}

#[tokio::test]
async fn model_router_rewrites_anthropic_model_and_marks_response() {
    let _env = isolated_proxy_env().await;
    _env.set_var("HEADROOM_MODEL_ROUTER_ENABLED", "1");
    _env.set_var(
        "HEADROOM_MODEL_ROUTES",
        r#"[{"match_model_prefix":"claude-opus","target_model":"claude-haiku","reason":"test"}]"#,
    );
    let (addr, seen) = spawn_sequence(vec![json_response()]).await;
    let state = test_state(&format!("http://{addr}"));
    let app = build_router(state);
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"claude-opus-4-5","messages":[{"role":"user","content":"hi"}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get("x-headroom-routed-model").unwrap(),
        "claude-haiku"
    );
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    assert!(seen.lock().unwrap()[0].contains("claude-haiku"));
}

#[tokio::test]
async fn model_router_ignores_non_object_json_bodies_without_panic() {
    let _env = isolated_proxy_env().await;
    _env.set_var("HEADROOM_MODEL_ROUTER_ENABLED", "1");
    _env.set_var(
        "HEADROOM_MODEL_ROUTES",
        r#"[{"target_model":"claude-haiku","reason":"catch all"}]"#,
    );
    let (addr, seen) = spawn_sequence(vec![json_response(), json_response()]).await;
    let state = test_state(&format!("http://{addr}"));
    let app = build_router(state);

    for body in ["[]", r#""x""#] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "body {body} must forward without panic"
        );
        assert!(resp.headers().get("x-headroom-routed-model").is_none());
    }
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    assert!(seen[0].contains("[]"));
    assert!(seen[1].contains(r#""x""#));
}

#[tokio::test]
async fn ccr_compression_does_not_add_unhandled_retrieve_tool() {
    let _env = isolated_proxy_env().await;
    // The model calls `headroom_retrieve`. The proxy has no handler for that
    // call, so whatever tool the request declares is what the client runs.
    const RETRIEVE_TOOL_USE: &str = concat!(
        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 119\r\n",
        "connection: close\r\n\r\n",
        r#"{"type":"message","role":"assistant","content":[{"type":"tool_use","id":"tu_r","name":"headroom_retrieve","input":{}}]}"#
    );
    let (addr, seen) = spawn_sequence(vec![RETRIEVE_TOOL_USE]).await;
    let app = build_router(test_state(&format!("http://{addr}")));

    let blob = "Abc123+/".repeat(150);
    let rows = serde_json::json!([
        {"id": 0, "msg": "plain object zero"},
        {"id": 1, "msg": "plain object one"},
        {"id": 2, "msg": "plain object two"},
        {"id": 3, "msg": "plain object three"},
        {"id": 4, "payload": blob},
        "plain scalar for mixing"
    ]);
    let client_tools = serde_json::json!([
        {"name": "custom_tool", "input_schema": {"type": "object"}}
    ]);
    let body = serde_json::json!({
        "model": "claude-sonnet-4-5",
        "tools": client_tools,
        "messages": [
            {"role": "user", "content": "please summarize"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "tu_1", "name": "custom_tool", "input": {}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "tu_1", "content": rows.to_string()}
            ]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "next"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "final"}
        ]
    });
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let returned: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        returned["content"][0]["name"],
        serde_json::json!("headroom_retrieve"),
        "the retrieve call reaches the client unhandled"
    );

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    let (_, forwarded_body) = seen[0].split_once("\r\n\r\n").unwrap();
    let forwarded: serde_json::Value = serde_json::from_str(forwarded_body).unwrap();
    assert!(
        forwarded_body.contains("<<ccr:"),
        "the request must have been compressed with a CCR marker: {forwarded_body}"
    );
    assert_eq!(
        forwarded["tools"], client_tools,
        "the proxy must not add a tool it cannot execute, and must keep the client's tools (the prompt-cache prefix) unchanged"
    );
}

#[tokio::test]
async fn anthropic_messages_accepts_bodies_over_axum_default_2mib() {
    let _env = isolated_proxy_env().await;
    let (addr, seen) = spawn_sequence(vec![json_response()]).await;
    let state = test_state(&format!("http://{addr}"));
    let app = build_router(state);
    // Long Claude Code contexts and base64 images routinely exceed axum's
    // 2 MiB `Bytes` extractor default.
    let text = "a".repeat(3 * 1024 * 1024);
    let body = serde_json::json!({
        "model": "claude-sonnet",
        "messages": [{"role": "user", "content": text}],
    })
    .to_string();
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    let (_, forwarded_body) = seen[0].split_once("\r\n\r\n").unwrap();
    let forwarded: serde_json::Value = serde_json::from_str(forwarded_body).unwrap();
    assert_eq!(forwarded["messages"][0]["content"], text);
}

#[tokio::test]
async fn retrieve_endpoint_keeps_2mib_body_limit() {
    let _env = isolated_proxy_env().await;
    let app = build_router(test_state("http://127.0.0.1:1"));
    let resp = app
        .oneshot(
            Request::post("/v1/retrieve")
                .body(Body::from("a".repeat(2 * 1024 * 1024 + 1)))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn passthrough_returns_413_when_body_exceeds_limit() {
    let _env = isolated_proxy_env().await;
    let (addr, seen) = spawn_sequence(vec![json_response(), json_response()]).await;
    let app = build_router_with_body_limits(test_state(&format!("http://{addr}")), 512, 1024);
    for path in ["/v1/other", "/p/example/v1/other"] {
        let resp = app
            .clone()
            .oneshot(
                Request::post(path)
                    .body(Body::from(vec![b'a'; 2048]))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE, "{path}");
        let resp = app
            .clone()
            .oneshot(
                Request::post(path)
                    .body(Body::from(vec![b'a'; 1024]))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{path}");
    }
    assert_eq!(seen.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn passthrough_returns_400_on_body_read_failure() {
    let _env = isolated_proxy_env().await;
    let app = build_router(test_state("http://127.0.0.1:1"));
    let stream =
        futures_util::stream::iter([Err::<&[u8], _>(std::io::Error::other("body stream failed"))]);
    let resp = app
        .oneshot(
            Request::post("/v1/other")
                .body(Body::from_stream(stream))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn zstd_responses_are_decoded_before_transformation_and_forwarding() {
    let _env = isolated_proxy_env().await;
    let (addr, seen) = spawn_sequence(vec![json_response(), json_response()]).await;
    let app = build_router(test_state(&format!("http://{addr}")));
    let input = br#"{"input":[{"type":"web_search_call"},{"type":"message","content":"keep"}]}"#;
    for payload in [&input[..], b"malformed JSON"] {
        let request = Request::post("/v1/responses")
            .header("content-encoding", "ZSTD")
            .header("authorization", "Bearer test")
            .body(Body::from(zstd::encode_all(payload, 1).unwrap()))
            .unwrap();
        assert_eq!(
            app.clone().oneshot(request).await.unwrap().status(),
            StatusCode::OK
        );
    }
    let seen = seen.lock().unwrap();
    for request in seen.iter() {
        let headers = request.split_once("\r\n\r\n").unwrap().0.to_lowercase();
        assert!(!headers.contains("content-encoding"));
        assert!(headers.contains("authorization: bearer test"));
    }
    assert!(seen[1].ends_with("\r\n\r\nmalformed JSON"));
    let body = seen[0].split_once("\r\n\r\n").unwrap().1;
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(body).unwrap(),
        serde_json::json!({"input":[{"type":"message","content":"keep"}]})
    );
}

#[tokio::test]
async fn responses_reject_oversized_or_corrupt_zstd_before_forwarding() {
    let _env = isolated_proxy_env().await;
    let app = build_router_with_body_limits(test_state("http://127.0.0.1:1"), 64, 128);
    let oversized = zstd::encode_all(&[b'a'; 129][..], 1).unwrap();
    assert!(oversized.len() < 128);
    for path in [
        "/v1/responses",
        "/p/test/v1/codex/responses",
        "/chatgpt/responses",
        "/xai/v1/responses",
        "/grok/v1/responses",
    ] {
        for (data, expected) in [
            (oversized.clone(), StatusCode::PAYLOAD_TOO_LARGE),
            (b"invalid".to_vec(), StatusCode::BAD_REQUEST),
        ] {
            let request = Request::post(path)
                .header("content-encoding", "zstd")
                .body(Body::from(data))
                .unwrap();
            assert_eq!(
                app.clone().oneshot(request).await.unwrap().status(),
                expected,
                "{path}"
            );
        }
    }
}

/// Mock upstreams: `openai`/`anthropic` default, plus one per agent route.
struct AgentMocks {
    default: Arc<Mutex<Vec<String>>>,
    xai: Arc<Mutex<Vec<String>>>,
    grok: Arc<Mutex<Vec<String>>>,
    chatgpt: Arc<Mutex<Vec<String>>>,
    state: Arc<ProxyState>,
}

/// Every mock answers at most one request; tests assert which one saw it.
async fn agent_mocks() -> AgentMocks {
    let (default, default_seen) = spawn_sequence(vec![json_response()]).await;
    let (xai, xai_seen) = spawn_sequence(vec![json_response()]).await;
    let (grok, grok_seen) = spawn_sequence(vec![json_response()]).await;
    let (chatgpt, chatgpt_seen) = spawn_sequence(vec![json_response()]).await;
    let upstream = Upstream::new(format!("http://{default}"), format!("http://{default}"))
        .unwrap()
        .with_agent_bases(AgentBases {
            xai: format!("http://{xai}"),
            grok: format!("http://{grok}"),
            chatgpt: format!("http://{chatgpt}/backend-api/codex"),
        });
    AgentMocks {
        default: default_seen,
        xai: xai_seen,
        grok: grok_seen,
        chatgpt: chatgpt_seen,
        state: state_with(upstream),
    }
}

#[tokio::test]
async fn grok_auxiliary_requests_reach_grok_and_ignore_base_url_override() {
    let env = isolated_proxy_env().await;
    env.set_var("HEADROOM_ALLOW_PRIVATE_UPSTREAM", "1");
    let mocks = agent_mocks().await;
    let (override_addr, override_seen) = spawn_sequence(vec![json_response()]).await;
    let request = Request::get("/grok/v1/settings")
        .header("x-headroom-base-url", format!("http://{override_addr}"))
        .header("authorization", "Bearer grok-login")
        .body(Body::empty())
        .unwrap();
    let resp = build_router(Arc::clone(&mocks.state))
        .oneshot(request)
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let grok = mocks.grok.lock().unwrap();
    assert_eq!(grok.len(), 1);
    assert!(grok[0].starts_with("GET /v1/settings "), "{}", grok[0]);
    let head = grok[0].to_lowercase();
    assert!(head.contains("authorization: bearer grok-login"));
    assert!(!head.contains("x-headroom-base-url"));
    assert!(override_seen.lock().unwrap().is_empty());
    assert!(mocks.default.lock().unwrap().is_empty());
    assert!(mocks.xai.lock().unwrap().is_empty());
}

#[tokio::test]
async fn chatgpt_responses_reach_chatgpt_decoded() {
    let _env = isolated_proxy_env().await;
    let mocks = agent_mocks().await;
    let request = Request::post("/chatgpt/responses")
        .header("content-encoding", "zstd")
        .header("chatgpt-account-id", "acct")
        .body(Body::from(
            zstd::encode_all(&br#"{"input":[]}"#[..], 1).unwrap(),
        ))
        .unwrap();
    let resp = build_router(Arc::clone(&mocks.state))
        .oneshot(request)
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let chatgpt = mocks.chatgpt.lock().unwrap();
    assert_eq!(chatgpt.len(), 1);
    assert!(
        chatgpt[0].starts_with("POST /backend-api/codex/responses "),
        "{}",
        chatgpt[0]
    );
    let (head, body) = chatgpt[0].split_once("\r\n\r\n").unwrap();
    assert!(!head.to_lowercase().contains("content-encoding"));
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(body).unwrap(),
        serde_json::json!({"input":[]})
    );
    assert!(mocks.default.lock().unwrap().is_empty());
}

#[tokio::test]
async fn responses_reject_gzip_and_stacked_encodings() {
    let _env = isolated_proxy_env().await;
    let app = build_router(test_state("http://127.0.0.1:1"));
    for path in ["/v1/responses", "/chatgpt/responses", "/grok/v1/responses"] {
        for encoding in ["gzip", "zstd, gzip"] {
            let request = Request::post(path)
                .header("content-encoding", encoding)
                .body(Body::from("{}"))
                .unwrap();
            assert_eq!(
                app.clone().oneshot(request).await.unwrap().status(),
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "{path} {encoding}"
            );
        }
    }
}

#[tokio::test]
async fn chatgpt_credentials_never_reach_the_openai_upstream() {
    let env = isolated_proxy_env().await;
    env.set_var("HEADROOM_ALLOW_PRIVATE_UPSTREAM", "1");
    for (method, path, expected) in [
        (
            "POST",
            "/v1/responses",
            "POST /backend-api/codex/responses ",
        ),
        (
            "POST",
            "/p/demo/v1/responses",
            "POST /backend-api/codex/responses ",
        ),
        (
            "POST",
            "/v1/codex/responses",
            "POST /backend-api/codex/responses ",
        ),
        (
            "GET",
            "/v1/models?client_version=1",
            "GET /backend-api/codex/models?client_version=1 ",
        ),
        ("GET", "/p/demo/v1/models", "GET /backend-api/codex/models "),
    ] {
        for with_override in [false, true] {
            let mocks = agent_mocks().await;
            let (override_addr, override_seen) = spawn_sequence(vec![json_response()]).await;
            let mut request = Request::builder()
                .method(method)
                .uri(path)
                .header("authorization", "Bearer chatgpt-jwt")
                .header("chatgpt-account-id", "acct");
            if with_override {
                request = request.header("x-headroom-base-url", format!("http://{override_addr}"));
            }
            let request = request
                .body(Body::from(if method == "POST" { "{}" } else { "" }))
                .unwrap();
            let resp = build_router(Arc::clone(&mocks.state))
                .oneshot(request)
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "{path}");
            assert!(
                mocks.default.lock().unwrap().is_empty(),
                "{path} reached OpenAI"
            );
            assert!(
                override_seen.lock().unwrap().is_empty(),
                "{path} reached the override"
            );
            let chatgpt = mocks.chatgpt.lock().unwrap();
            assert_eq!(chatgpt.len(), 1, "{path}");
            assert!(chatgpt[0].starts_with(expected), "{path}: {}", chatgpt[0]);
        }
    }
}

/// Asserts the proxy answers 400 before any upstream, the
/// `X-Headroom-Base-URL` override included, sees the request.
/// Callers hold the env guard with `HEADROOM_ALLOW_PRIVATE_UPSTREAM=1`.
async fn assert_refused(method: &str, path: &str, headers: &[(&str, &str)]) {
    let mocks = agent_mocks().await;
    let (override_addr, override_seen) = spawn_sequence(vec![json_response()]).await;
    let mut request = Request::builder()
        .method(method)
        .uri(path)
        .header("x-headroom-base-url", format!("http://{override_addr}"));
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    let body = Body::from(if method == "POST" { "{}" } else { "" });
    let resp = build_router(Arc::clone(&mocks.state))
        .oneshot(request.body(body).unwrap())
        .await
        .unwrap();
    let case = format!("{method} {path} {headers:?}");
    for (name, seen) in [
        ("default", &mocks.default),
        ("xai", &mocks.xai),
        ("grok", &mocks.grok),
        ("chatgpt", &mocks.chatgpt),
        ("override", &override_seen),
    ] {
        assert!(seen.lock().unwrap().is_empty(), "{case} reached {name}");
    }
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{case}");
}

#[tokio::test]
async fn chatgpt_route_refuses_a_bearer_without_an_account_id() {
    let env = isolated_proxy_env().await;
    env.set_var("HEADROOM_ALLOW_PRIVATE_UPSTREAM", "1");
    // codex with CODEX_API_KEY sends `Bearer sk-...` and no account id.
    for (method, path) in [("POST", "/chatgpt/responses"), ("GET", "/chatgpt/models")] {
        assert_refused(method, path, &[("authorization", "Bearer sk-key")]).await;
        assert_refused(
            method,
            path,
            &[
                ("authorization", "Bearer sk-key"),
                ("chatgpt-account-id", ""),
            ],
        )
        .await;
    }
}

#[tokio::test]
async fn chatgpt_credentials_never_reach_xai_or_grok() {
    let env = isolated_proxy_env().await;
    env.set_var("HEADROOM_ALLOW_PRIVATE_UPSTREAM", "1");
    let chatgpt = [
        ("authorization", "Bearer chatgpt-jwt"),
        ("chatgpt-account-id", "acct"),
    ];
    for (method, path) in [
        ("GET", "/xai/v1/models"),
        ("POST", "/xai/v1/responses"),
        ("GET", "/grok/v1/models"),
        ("POST", "/grok/v1/responses"),
    ] {
        assert_refused(method, path, &chatgpt).await;
    }
}

#[tokio::test]
async fn xai_tokens_stay_on_the_grok_route() {
    let env = isolated_proxy_env().await;
    env.set_var("HEADROOM_ALLOW_PRIVATE_UPSTREAM", "1");
    let token = ("x-xai-token-auth", "grok-token");
    for (method, path) in [
        ("GET", "/v1/models"),
        ("POST", "/v1/responses"),
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/messages"),
        ("GET", "/xai/v1/models"),
        ("POST", "/xai/v1/responses"),
        ("POST", "/chatgpt/responses"),
        ("GET", "/p/demo/v1/models"),
    ] {
        assert_refused(method, path, &[token]).await;
    }
    assert_refused(
        "POST",
        "/v1/responses",
        &[token, ("chatgpt-account-id", "acct")],
    )
    .await;

    let mocks = agent_mocks().await;
    let request = Request::get("/grok/v1/settings")
        .header("x-xai-token-auth", "grok-token")
        .body(Body::empty())
        .unwrap();
    let resp = build_router(Arc::clone(&mocks.state))
        .oneshot(request)
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let grok = mocks.grok.lock().unwrap();
    assert_eq!(grok.len(), 1);
    assert!(grok[0]
        .to_lowercase()
        .contains("x-xai-token-auth: grok-token"));
}

#[tokio::test]
async fn anthropic_routes_never_send_credentials_to_chatgpt() {
    let env = isolated_proxy_env().await;
    env.set_var("HEADROOM_ALLOW_PRIVATE_UPSTREAM", "1");
    // A stale account id must not move a Claude key to ChatGPT, nor a
    // ChatGPT token to the Anthropic upstream.
    for (method, path, auth) in [
        ("POST", "/v1/messages", ("x-api-key", "sk-ant-key")),
        (
            "POST",
            "/anthropic/v1/messages",
            ("x-api-key", "sk-ant-key"),
        ),
        ("POST", "/p/demo/v1/messages", ("x-api-key", "sk-ant-key")),
        ("GET", "/models", ("authorization", "Bearer chatgpt-jwt")),
    ] {
        assert_refused(method, path, &[auth, ("chatgpt-account-id", "acct")]).await;
    }
}

#[tokio::test]
async fn openai_responses_without_chatgpt_credentials_honor_the_override() {
    let env = isolated_proxy_env().await;
    env.set_var("HEADROOM_ALLOW_PRIVATE_UPSTREAM", "1");
    let mocks = agent_mocks().await;
    let (override_addr, override_seen) = spawn_sequence(vec![json_response()]).await;
    let request = Request::post("/v1/responses")
        .header("authorization", "Bearer sk-key")
        .header("x-headroom-base-url", format!("http://{override_addr}"))
        .body(Body::from("{}"))
        .unwrap();
    let resp = build_router(Arc::clone(&mocks.state))
        .oneshot(request)
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let seen = override_seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert!(seen[0].starts_with("POST /v1/responses "), "{}", seen[0]);
    assert!(seen[0]
        .to_lowercase()
        .contains("authorization: bearer sk-key"));
    assert!(mocks.default.lock().unwrap().is_empty());
    assert!(mocks.chatgpt.lock().unwrap().is_empty());
}

#[tokio::test]
async fn duplicate_credential_headers_are_refused() {
    let env = isolated_proxy_env().await;
    env.set_var("HEADROOM_ALLOW_PRIVATE_UPSTREAM", "1");
    // Routing reads the first value but the upstream receives every value,
    // so an empty first copy would smuggle the second past the policy.
    for (method, path, headers) in [
        (
            "POST",
            "/v1/responses",
            [("x-xai-token-auth", ""), ("x-xai-token-auth", "grok-token")],
        ),
        (
            "POST",
            "/chatgpt/responses",
            [("authorization", ""), ("authorization", "Bearer sk-key")],
        ),
        (
            "POST",
            "/v1/responses",
            [
                ("chatgpt-account-id", "acct"),
                ("chatgpt-account-id", "acct"),
            ],
        ),
        (
            "POST",
            "/v1/messages",
            [("x-api-key", ""), ("x-api-key", "sk-ant-key")],
        ),
        (
            "GET",
            "/grok/v1/models",
            [("x-xai-token-auth", "a"), ("x-xai-token-auth", "b")],
        ),
    ] {
        assert_refused(method, path, &headers).await;
    }
}

#[tokio::test]
async fn anthropic_keys_never_reach_chatgpt() {
    let env = isolated_proxy_env().await;
    env.set_var("HEADROOM_ALLOW_PRIVATE_UPSTREAM", "1");
    // codex's ChatGPT login sends Authorization and the account id only.
    let key = ("x-api-key", "sk-ant-key");
    for (method, path) in [
        ("GET", "/v1/models"),
        ("POST", "/v1/responses"),
        ("GET", "/chatgpt/models"),
        ("POST", "/chatgpt/responses"),
    ] {
        assert_refused(method, path, &[key, ("chatgpt-account-id", "acct")]).await;
    }
    for (method, path) in [("GET", "/chatgpt/models"), ("POST", "/chatgpt/responses")] {
        assert_refused(method, path, &[key]).await;
    }
}
