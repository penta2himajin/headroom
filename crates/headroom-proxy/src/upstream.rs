//! Upstream forwarding: one reqwest client, header hygiene, retries, and
//! optional per-request base-url routing.

use std::net::{IpAddr, SocketAddr};

use reqwest::{Client, Method, Response};
use url::Url;

/// Standard hop-by-hop headers never forwarded across the proxy. `host`,
/// `content-length`, and `expect` are also unsafe to copy because the body and
/// authority can change while forwarding.
const HOP_BY_HOP: &[&str] = &[
    "host",
    "connection",
    "content-length",
    "transfer-encoding",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "trailers",
    "upgrade",
    "proxy-connection",
    "expect",
];

const INTERNAL_CONTROL_HEADERS: &[&str] = &[
    "x-headroom-base-url",
    "x-headroom-token",
    "x-headroom-project",
    "x-headroom-bypass",
];

/// A shareable upstream client. rustls only; no automatic decompression so
/// SSE bytes pass through untouched.
#[derive(Clone)]
pub struct Upstream {
    client: Client,
    anthropic_base: String,
    openai_base: String,
    max_retries: u32,
    retry_max_delay_ms: u64,
    agent_bases: AgentBases,
}

/// The provider an agent route prefix names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AgentRoute {
    Xai,
    Grok,
    ChatGpt,
}

/// Fixed destinations of the agent routes (`/xai`, `/grok`, `/chatgpt`).
/// Overridable only so tests can point them at local mocks.
#[derive(Debug, Clone)]
pub struct AgentBases {
    pub xai: String,
    pub grok: String,
    pub chatgpt: String,
}

impl Default for AgentBases {
    fn default() -> Self {
        Self {
            xai: "https://api.x.ai".into(),
            grok: "https://cli-chat-proxy.grok.com".into(),
            chatgpt: "https://chatgpt.com/backend-api/codex".into(),
        }
    }
}

impl Upstream {
    pub fn new(anthropic_base: String, openai_base: String) -> anyhow::Result<Self> {
        let client = Client::builder()
            .pool_idle_timeout(std::time::Duration::from_secs(90))
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        Ok(Self {
            client,
            anthropic_base,
            openai_base,
            max_retries: env_u32("HEADROOM_UPSTREAM_MAX_RETRIES", 2),
            retry_max_delay_ms: env_u64("HEADROOM_RETRY_MAX_DELAY_MS", 5000),
            agent_bases: AgentBases::default(),
        })
    }

    pub fn with_agent_bases(mut self, agent_bases: AgentBases) -> Self {
        self.agent_bases = agent_bases;
        self
    }

    /// Match the agent route prefixes (`/xai`, `/grok`, `/chatgpt`). Every
    /// request under a prefix, auxiliary ones (models, compact, etc.)
    /// included, stays on that provider's host; falling back to the default
    /// API would leak its credentials.
    pub(crate) fn agent_route<'p>(
        &self,
        path: &'p str,
    ) -> Option<(AgentRoute, ValidatedUpstreamBaseUrl, &'p str)> {
        let trimmed = path.strip_prefix('/')?;
        let (prefix, rest) = trimmed.split_at(trimmed.find(['/', '?']).unwrap_or(trimmed.len()));
        let (route, base) = match prefix {
            "xai" => (AgentRoute::Xai, &self.agent_bases.xai),
            "grok" => (AgentRoute::Grok, &self.agent_bases.grok),
            "chatgpt" => (AgentRoute::ChatGpt, &self.agent_bases.chatgpt),
            _ => return None,
        };
        Some((
            route,
            ValidatedUpstreamBaseUrl::new(base.clone(), None),
            rest,
        ))
    }

    /// Send an OpenAI API path carrying ChatGPT credentials to the ChatGPT
    /// backend with `/v1` removed, as `/v1/responses` there is `/responses`.
    pub(crate) fn chatgpt_route<'p>(&self, path: &'p str) -> (ValidatedUpstreamBaseUrl, &'p str) {
        let rest = path
            .strip_prefix("/v1")
            // A client already aimed at the ChatGPT backend path keeps it once.
            .or_else(|| path.strip_prefix("/backend-api/codex"))
            .filter(|rest| rest.is_empty() || rest.starts_with(['/', '?']))
            .unwrap_or(path);
        let base = ValidatedUpstreamBaseUrl::new(self.agent_bases.chatgpt.clone(), None);
        (base, rest)
    }

    pub fn anthropic_base(&self) -> &str {
        &self.anthropic_base
    }

    pub fn openai_base(&self) -> &str {
        &self.openai_base
    }

    /// Forward a request upstream. `path_and_query` keeps the original path
    /// plus query string (e.g. `/v1/messages?beta=true`).
    pub async fn forward(
        &self,
        api: Api,
        method: Method,
        path_and_query: &str,
        headers: &[(String, String)],
        body: bytes::Bytes,
    ) -> anyhow::Result<Response> {
        self.forward_with_base(
            api,
            method,
            path_and_query,
            headers,
            body,
            ForwardOptions::default(),
        )
        .await
    }

    /// Forward with an optional validated per-request base URL. When the
    /// request body was decoded/re-serialized JSON, `strip_content_encoding`
    /// must be true because the inbound content-coding no longer describes the
    /// outbound representation (#1542/#210).
    pub async fn forward_with_base(
        &self,
        api: Api,
        method: Method,
        path_and_query: &str,
        headers: &[(String, String)],
        body: bytes::Bytes,
        options: ForwardOptions<'_>,
    ) -> anyhow::Result<Response> {
        let configured = match api {
            Api::Anthropic => &self.anthropic_base,
            Api::OpenAi => &self.openai_base,
        };
        let mut pinned_client = None;
        let base = match options.base_override {
            Some(validated) => {
                if let Some(pin) = validated.dns_pin() {
                    pinned_client = Some(client_with_dns_pin(pin)?);
                }
                validated.as_str().to_string()
            }
            None => configured.clone(),
        };
        let url = join_base_and_path(&base, path_and_query);
        let headers = sanitized_request_headers(headers, options.strip_content_encoding);
        let client = pinned_client.as_ref().unwrap_or(&self.client);
        let mut transport_retried = false;
        let mut attempt = 0u32;
        loop {
            let mut req = client.request(method.clone(), &url);
            for (name, value) in &headers {
                req = req.header(name, value);
            }
            req = req.body(body.clone());
            match req.send().await {
                Ok(resp) => {
                    let status = resp.status();
                    let retryable_status = status.as_u16() == 429 || status.as_u16() == 529;
                    if retryable_status && attempt < self.max_retries {
                        let retry_after = resp
                            .headers()
                            .get(reqwest::header::RETRY_AFTER)
                            .and_then(|v| v.to_str().ok())
                            .and_then(|v| v.trim().parse::<u64>().ok());
                        let delay_ms = retry_after
                            .map(|secs| secs.saturating_mul(1000))
                            .unwrap_or_else(|| 100u64.saturating_mul(1u64 << attempt.min(5)))
                            .min(self.retry_max_delay_ms);
                        if delay_ms > 0 {
                            tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                        }
                        attempt += 1;
                        continue;
                    }
                    return Ok(resp);
                }
                Err(err) => {
                    // The response has not reached the client yet, so one
                    // transport-level retry is safe from the client's point of
                    // view (#1639/#1112). Keep it independent of the 429/529
                    // budget, but never loop indefinitely.
                    if is_transient_transport_error(&err) && !transport_retried {
                        transport_retried = true;
                        let delay_ms = 100u64.min(self.retry_max_delay_ms);
                        if delay_ms > 0 {
                            tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                        }
                        continue;
                    }
                    return Err(err.into());
                }
            }
        }
    }
}

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

fn is_transient_transport_error(err: &reqwest::Error) -> bool {
    err.is_connect()
        || err.is_timeout()
        || err.is_request()
        || err.is_body()
        || err.to_string().to_ascii_lowercase().contains("incomplete")
}

/// Per-forward options that do not affect request identity.
#[derive(Debug, Clone, Copy, Default)]
pub struct ForwardOptions<'a> {
    pub base_override: Option<&'a ValidatedUpstreamBaseUrl>,
    pub strip_content_encoding: bool,
}

/// Which upstream API a request targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Api {
    Anthropic,
    OpenAi,
}

/// Join an upstream base URL and a request path without double `/v1` (#4917).
pub fn join_base_and_path(base: &str, path_and_query: &str) -> String {
    let base = base.trim_end_matches('/');
    let path = if !path_and_query.starts_with('/') {
        format!("/{path_and_query}")
    } else {
        path_and_query.to_string()
    };
    let adjusted = if base.ends_with("/v1") && path.starts_with("/v1/") {
        path.strip_prefix("/v1").unwrap_or(&path).to_string()
    } else if base.ends_with("/v1") && path == "/v1" {
        "/".to_string()
    } else {
        path
    };
    format!("{base}{adjusted}")
}

fn connection_tokens(headers: &[(String, String)]) -> Vec<String> {
    let mut out = Vec::new();
    for (name, value) in headers {
        if name.eq_ignore_ascii_case("connection") {
            out.extend(
                value
                    .split(',')
                    .map(|token| token.trim().to_ascii_lowercase())
                    .filter(|token| !token.is_empty()),
            );
        }
    }
    out
}

/// Remove standard and `Connection`-nominated hop-by-hop headers, internal
/// control headers, and optionally `content-encoding`.
pub fn sanitized_request_headers(
    headers: &[(String, String)],
    strip_content_encoding: bool,
) -> Vec<(String, String)> {
    let dynamic = connection_tokens(headers);
    headers
        .iter()
        .filter(|(name, _)| {
            !is_hop_by_hop(name, &dynamic)
                && !INTERNAL_CONTROL_HEADERS
                    .iter()
                    .any(|h| name.eq_ignore_ascii_case(h))
                && !(strip_content_encoding && name.eq_ignore_ascii_case("content-encoding"))
        })
        .cloned()
        .collect()
}

pub fn is_hop_by_hop(name: &str, connection_tokens: &[String]) -> bool {
    HOP_BY_HOP.iter().any(|h| name.eq_ignore_ascii_case(h))
        || connection_tokens
            .iter()
            .any(|h| name.eq_ignore_ascii_case(h))
}

#[derive(Debug, Clone)]
pub struct ValidatedUpstreamBaseUrl {
    base_url: String,
    dns_pin: Option<DnsPin>,
}

impl ValidatedUpstreamBaseUrl {
    fn new(base_url: String, dns_pin: Option<DnsPin>) -> Self {
        Self { base_url, dns_pin }
    }

    pub fn as_str(&self) -> &str {
        &self.base_url
    }

    fn dns_pin(&self) -> Option<&DnsPin> {
        self.dns_pin.as_ref()
    }
}

#[derive(Debug, Clone)]
struct DnsPin {
    host: String,
    addrs: Vec<SocketAddr>,
}

fn client_with_dns_pin(pin: &DnsPin) -> anyhow::Result<Client> {
    let mut builder = Client::builder()
        .pool_idle_timeout(std::time::Duration::from_secs(90))
        .redirect(reqwest::redirect::Policy::none())
        .resolve_to_addrs(&pin.host, &pin.addrs);
    let trimmed_host = pin.host.trim_end_matches('.');
    if trimmed_host != pin.host {
        builder = builder.resolve_to_addrs(trimmed_host, &pin.addrs);
    }
    Ok(builder.build()?)
}

pub async fn resolve_and_validate_override_url(
    raw: &str,
) -> Result<ValidatedUpstreamBaseUrl, String> {
    resolve_and_validate_override_url_with(raw, |host, port| async move {
        tokio::net::lookup_host((host, port))
            .await
            .map(|resolved| resolved.collect())
    })
    .await
}

async fn resolve_and_validate_override_url_with<R, F>(
    raw: &str,
    resolve: R,
) -> Result<ValidatedUpstreamBaseUrl, String>
where
    R: FnOnce(String, u16) -> F,
    F: std::future::Future<Output = std::io::Result<Vec<SocketAddr>>>,
{
    let base_url = validate_upstream_base_url(raw)?;
    let url = Url::parse(&base_url).map_err(|e| format!("invalid base URL: {e}"))?;
    if allow_private_upstream() {
        return Ok(ValidatedUpstreamBaseUrl::new(base_url, None));
    }
    let host = match url.host() {
        Some(url::Host::Domain(domain)) => domain.to_string(),
        Some(url::Host::Ipv4(_)) | Some(url::Host::Ipv6(_)) => {
            return Ok(ValidatedUpstreamBaseUrl::new(base_url, None));
        }
        None => return Err("base URL must include a host".into()),
    };
    let port = url
        .port_or_known_default()
        .ok_or_else(|| "base URL must have a resolvable port".to_string())?;
    let addrs = resolve(host.clone(), port)
        .await
        .map_err(|e| format!("base URL host DNS resolution failed: {e}"))?;
    validate_resolved_ips(&addrs)?;
    Ok(ValidatedUpstreamBaseUrl::new(
        base_url,
        Some(DnsPin { host, addrs }),
    ))
}

pub fn validate_resolved_ips(addrs: &[SocketAddr]) -> Result<(), String> {
    if addrs.is_empty() {
        return Err("base URL host DNS resolution returned no addresses".into());
    }
    if let Some(addr) = addrs.iter().find(|addr| ip_forbidden(addr.ip())) {
        return Err(format!(
            "base URL host resolves to forbidden non-public address {}",
            addr.ip()
        ));
    }
    Ok(())
}

fn ip_forbidden(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => ipv4_forbidden(&ip),
        IpAddr::V6(ip) => ipv6_forbidden(&ip),
    }
}

/// Validate an `x-headroom-base-url` override. Private/loopback/link-local
/// IP literals and localhost are rejected unless HEADROOM_ALLOW_PRIVATE_UPSTREAM=1.
pub fn validate_upstream_base_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("empty base URL".into());
    }
    let url = Url::parse(trimmed).map_err(|e| format!("invalid base URL: {e}"))?;
    if url.scheme() != "http" && url.scheme() != "https" {
        return Err("base URL must use http or https".into());
    }
    if url.host_str().is_none() {
        return Err("base URL must include a host".into());
    }
    if allow_private_upstream() {
        return Ok(trimmed.trim_end_matches('/').to_string());
    }
    if is_forbidden_host(&url) {
        return Err(
            "base URL host is loopback, private, link-local, unspecified, or otherwise non-public"
                .into(),
        );
    }
    Ok(trimmed.trim_end_matches('/').to_string())
}

pub fn allow_private_upstream() -> bool {
    std::env::var("HEADROOM_ALLOW_PRIVATE_UPSTREAM")
        .map(|v| v == "1")
        .unwrap_or(false)
}

fn is_forbidden_host(url: &Url) -> bool {
    let Some(host) = url.host() else { return true };
    match host {
        url::Host::Ipv4(ip) => ipv4_forbidden(&ip),
        url::Host::Ipv6(ip) => ipv6_forbidden(&ip),
        url::Host::Domain(domain) => {
            let d = domain.trim_end_matches('.').to_ascii_lowercase();
            d == "localhost" || d.ends_with(".localhost")
        }
    }
}

fn ipv4_forbidden(ip: &std::net::Ipv4Addr) -> bool {
    let o = ip.octets();
    ip.is_unspecified()
        || ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || (o[0] == 100 && (64..=127).contains(&o[1]))
        || ip.is_multicast()
        || o[0] == 0
        || o[0] >= 240
        || (o[0] == 192 && o[1] == 0 && o[2] == 2)
        || (o[0] == 198 && (o[1] == 51 || o[1] == 100 || (18..=19).contains(&o[1])))
        || (o[0] == 203 && o[1] == 0 && o[2] == 113)
}

fn ipv6_forbidden(ip: &std::net::Ipv6Addr) -> bool {
    if ip.is_unspecified() || ip.is_loopback() || ip.is_multicast() {
        return true;
    }
    let seg = ip.segments();
    let unique_local = (seg[0] & 0xfe00) == 0xfc00;
    let link_local = (seg[0] & 0xffc0) == 0xfe80;
    if unique_local || link_local {
        return true;
    }
    if let Some(v4) = ip.to_ipv4_mapped() {
        return ipv4_forbidden(&v4);
    }
    // NAT64 well-known prefix 64:ff9b::/96 and local-use prefix 64:ff9b:1::/48
    // can embed an IPv4 literal in textual IPv6 form (#4179).
    let nat64_well_known = seg[0] == 0x0064 && seg[1] == 0xff9b && seg[2] == 0 && seg[3] == 0;
    let nat64_local = seg[0] == 0x0064 && seg[1] == 0xff9b && seg[2] == 1;
    if nat64_well_known || nat64_local {
        let v4 = std::net::Ipv4Addr::new(
            (seg[6] >> 8) as u8,
            seg[6] as u8,
            (seg[7] >> 8) as u8,
            seg[7] as u8,
        );
        return ipv4_forbidden(&v4);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    static ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    struct AllowPrivateEnvGuard {
        _lock: tokio::sync::MutexGuard<'static, ()>,
        original: Option<String>,
    }

    impl AllowPrivateEnvGuard {
        async fn lock() -> Self {
            let lock = ENV_LOCK.lock().await;
            let original = std::env::var("HEADROOM_ALLOW_PRIVATE_UPSTREAM").ok();
            Self {
                _lock: lock,
                original,
            }
        }
    }

    impl Drop for AllowPrivateEnvGuard {
        fn drop(&mut self) {
            match &self.original {
                Some(value) => std::env::set_var("HEADROOM_ALLOW_PRIVATE_UPSTREAM", value),
                None => std::env::remove_var("HEADROOM_ALLOW_PRIVATE_UPSTREAM"),
            }
        }
    }

    #[test]
    fn hop_by_hop_filter_includes_connection_tokens() {
        let headers = vec![
            ("connection".to_string(), "X-Foo, keep-alive".to_string()),
            ("x-foo".to_string(), "secret".to_string()),
            ("x-api-key".to_string(), "ok".to_string()),
        ];
        let out = sanitized_request_headers(&headers, false);
        assert!(!out.iter().any(|(k, _)| k == "x-foo"));
        assert!(!out.iter().any(|(k, _)| k == "connection"));
        assert!(out.iter().any(|(k, _)| k == "x-api-key"));
    }

    #[test]
    fn internal_headers_and_content_encoding_are_stripped() {
        let headers = vec![
            ("x-headroom-base-url".into(), "http://x".into()),
            ("x-headroom-token".into(), "secret".into()),
            ("content-encoding".into(), "gzip".into()),
            ("authorization".into(), "Bearer key".into()),
        ];
        let out = sanitized_request_headers(&headers, true);
        assert_eq!(
            out,
            vec![("authorization".to_string(), "Bearer key".to_string())]
        );
    }

    #[test]
    fn agent_routes_keep_responses_and_auxiliary_requests_on_their_provider() {
        let upstream = Upstream::new(String::new(), String::new()).unwrap();
        for (path, expected) in [
            ("/chatgpt", "https://chatgpt.com/backend-api/codex/"),
            ("/grok?check=1", "https://cli-chat-proxy.grok.com/?check=1"),
            ("/xai/v1/responses", "https://api.x.ai/v1/responses"),
            ("/xai/v1/api-key", "https://api.x.ai/v1/api-key"),
            (
                "/grok/v1/responses",
                "https://cli-chat-proxy.grok.com/v1/responses",
            ),
            (
                "/chatgpt/responses",
                "https://chatgpt.com/backend-api/codex/responses",
            ),
            (
                "/chatgpt/models?client_version=1",
                "https://chatgpt.com/backend-api/codex/models?client_version=1",
            ),
        ] {
            let (_, base, rest) = upstream.agent_route(path).unwrap();
            assert_eq!(join_base_and_path(base.as_str(), rest), expected);
        }
        for path in ["/v1/responses", "/chatgptx", "/models"] {
            assert!(upstream.agent_route(path).is_none(), "{path}");
        }
        for (path, expected) in [
            (
                "/v1/responses",
                "https://chatgpt.com/backend-api/codex/responses",
            ),
            (
                "/v1/models?x=1",
                "https://chatgpt.com/backend-api/codex/models?x=1",
            ),
            ("/v1", "https://chatgpt.com/backend-api/codex/"),
            (
                "/v1/chat/completions",
                "https://chatgpt.com/backend-api/codex/chat/completions",
            ),
            (
                "/backend-api/codex/responses",
                "https://chatgpt.com/backend-api/codex/responses",
            ),
        ] {
            let (base, rest) = upstream.chatgpt_route(path);
            assert_eq!(join_base_and_path(base.as_str(), rest), expected, "{path}");
        }
    }

    #[test]
    fn joins_without_duplicate_v1() {
        assert_eq!(
            join_base_and_path("http://api.example/v1", "/v1/messages"),
            "http://api.example/v1/messages"
        );
        assert_eq!(
            join_base_and_path("http://api.example/base", "/v1/messages"),
            "http://api.example/base/v1/messages"
        );
        assert_eq!(
            join_base_and_path("http://api.example/v1/", "/v1/messages?x=1"),
            "http://api.example/v1/messages?x=1"
        );
    }

    #[tokio::test]
    async fn ssrf_validation_rejects_private_literals() {
        let _guard = AllowPrivateEnvGuard::lock().await;
        std::env::remove_var("HEADROOM_ALLOW_PRIVATE_UPSTREAM");
        for raw in [
            "http://localhost",
            "http://127.0.0.1",
            "http://10.0.0.1",
            "http://172.16.0.1",
            "http://192.168.1.1",
            "http://169.254.169.254",
            "http://100.64.0.1",
            "http://[::1]",
            "http://[fe80::1]",
            "http://[fc00::1]",
            "http://[::ffff:127.0.0.1]",
            "http://[64:ff9b::7f00:1]",
        ] {
            assert!(
                validate_upstream_base_url(raw).is_err(),
                "{raw} unexpectedly accepted"
            );
        }
        assert!(validate_upstream_base_url("https://api.example.com").is_ok());
        assert!(validate_upstream_base_url("ftp://api.example.com").is_err());
    }

    #[test]
    fn resolved_ip_validation_rejects_forbidden_ips_even_when_mixed() {
        let public = SocketAddr::new(IpAddr::V4(std::net::Ipv4Addr::new(8, 8, 8, 8)), 443);
        let forbidden = [
            IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            IpAddr::V4(std::net::Ipv4Addr::new(10, 0, 0, 8)),
            IpAddr::V4(std::net::Ipv4Addr::new(169, 254, 169, 254)),
            IpAddr::V4(std::net::Ipv4Addr::new(100, 64, 0, 1)),
            IpAddr::V6(std::net::Ipv6Addr::LOCALHOST),
        ];
        for ip in forbidden {
            let addrs = [public, SocketAddr::new(ip, 443)];
            assert!(
                validate_resolved_ips(&addrs).is_err(),
                "{ip} unexpectedly accepted"
            );
        }
        assert!(validate_resolved_ips(&[
            public,
            SocketAddr::new(IpAddr::V4(std::net::Ipv4Addr::new(1, 1, 1, 1)), 443),
        ])
        .is_ok());
        assert!(validate_resolved_ips(&[]).is_err());
    }

    #[tokio::test]
    async fn override_domain_resolving_to_private_ip_is_rejected() {
        let _guard = AllowPrivateEnvGuard::lock().await;
        std::env::remove_var("HEADROOM_ALLOW_PRIVATE_UPSTREAM");
        let result = resolve_and_validate_override_url_with(
            "https://169.254.169.254.nip.io",
            |host, port| async move {
                assert_eq!(host, "169.254.169.254.nip.io");
                assert_eq!(port, 443);
                Ok(vec![SocketAddr::new(
                    IpAddr::V4(std::net::Ipv4Addr::new(169, 254, 169, 254)),
                    port,
                )])
            },
        )
        .await;
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("forbidden non-public"));
    }

    #[tokio::test]
    async fn override_domain_resolution_failure_and_empty_result_are_rejected() {
        let _guard = AllowPrivateEnvGuard::lock().await;
        std::env::remove_var("HEADROOM_ALLOW_PRIVATE_UPSTREAM");
        let failed = resolve_and_validate_override_url_with(
            "https://api.example.com",
            |_host, _port| async { Err(std::io::Error::other("dns failed")) },
        )
        .await;
        assert!(failed.unwrap_err().contains("DNS resolution failed"));

        let empty = resolve_and_validate_override_url_with(
            "https://api.example.com",
            |_host, _port| async { Ok(Vec::new()) },
        )
        .await;
        assert!(empty.unwrap_err().contains("returned no addresses"));
    }

    #[tokio::test]
    async fn override_domain_public_resolution_is_accepted_and_pinned() {
        let _guard = AllowPrivateEnvGuard::lock().await;
        std::env::remove_var("HEADROOM_ALLOW_PRIVATE_UPSTREAM");
        let public = SocketAddr::new(IpAddr::V4(std::net::Ipv4Addr::new(93, 184, 216, 34)), 444);
        let validated = resolve_and_validate_override_url_with(
            "https://api.example.com:444/base",
            move |_host, _port| async move { Ok(vec![public]) },
        )
        .await
        .unwrap();
        assert_eq!(validated.as_str(), "https://api.example.com:444/base");
        let pin = validated.dns_pin().unwrap();
        assert_eq!(pin.host, "api.example.com");
        assert_eq!(pin.addrs, vec![public]);
    }

    #[tokio::test]
    async fn private_override_opt_in_accepts_without_dns_resolution() {
        let _guard = AllowPrivateEnvGuard::lock().await;
        std::env::set_var("HEADROOM_ALLOW_PRIVATE_UPSTREAM", "1");
        let validated =
            resolve_and_validate_override_url_with("http://localhost", |_host, _port| async {
                panic!("private opt-in must not require DNS resolution");
                #[allow(unreachable_code)]
                Ok(Vec::new())
            })
            .await
            .unwrap();
        assert_eq!(validated.as_str(), "http://localhost");
        assert!(validated.dns_pin().is_none());
    }

    #[tokio::test]
    async fn dns_pinned_client_connects_to_pinned_address() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let _ = socket.read(&mut buf).await;
            socket
                .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n")
                .await
                .unwrap();
        });
        let pin = DnsPin {
            host: "pinned.example".to_string(),
            addrs: vec![addr],
        };
        let client = client_with_dns_pin(&pin).unwrap();
        let resp = client
            .get(format!("http://pinned.example:{}/", addr.port()))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
    }
}
