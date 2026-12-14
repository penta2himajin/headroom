//! headroom — Rust port of the headroom-ai CLI (core commands).

use std::net::SocketAddr;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::Result;
use clap::{Parser, Subcommand};
use headroom_proxy::compress_request::RequestCompressConfig;
use headroom_proxy::server::ProxyState;
use headroom_proxy::upstream::Upstream;
use headroom_store::ccr::{CompressionStore, StoreConfig};
use headroom_store::ledger::SavingsLedger;

/// Restore default SIGPIPE handling so `headroom savings | head` exits
/// quietly instead of panicking on a closed pipe (the ripgrep pattern).
#[cfg(unix)]
fn reset_sigpipe() {
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
}

#[cfg(not(unix))]
fn reset_sigpipe() {}

#[derive(Parser)]
#[command(name = "headroom", version = headroom_core::VERSION, about = "Headroom - The Context Optimization Layer for LLM Applications (Rust port)")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the optimization proxy server.
    Proxy {
        /// Bind address.
        #[arg(long, default_value = "127.0.0.1", env = "HEADROOM_HOST")]
        host: String,
        /// Port.
        #[arg(short, long, default_value_t = 8787, env = "HEADROOM_PORT")]
        port: u16,
        /// Optional native Streamable HTTP MCP port.
        #[arg(long, env = "HEADROOM_MCP_PORT")]
        mcp_port: Option<u16>,
        /// Route listener as PORT=OPENAI_URL[|ANTHROPIC_URL] (repeatable).
        #[arg(long = "route", value_name = "PORT=OPENAI_URL[|ANTHROPIC_URL]")]
        routes: Vec<String>,
        /// Anthropic upstream base URL.
        #[arg(long, env = "ANTHROPIC_TARGET_API_URL", default_value = "https://api.anthropic.com")]
        anthropic_api_url: String,
        /// OpenAI upstream base URL.
        #[arg(long, env = "OPENAI_TARGET_API_URL", default_value = "https://api.openai.com")]
        openai_api_url: String,
        /// Disable the CCR store (stateless).
        #[arg(long, env = "HEADROOM_STATELESS")]
        stateless: bool,
        /// Requests per minute limit (advisory).
        #[arg(long, env = "HEADROOM_RPM")]
        rpm: Option<u32>,
        /// Tokens per minute limit (advisory).
        #[arg(long, env = "HEADROOM_TPM")]
        tpm: Option<u32>,
        /// USD spend budget (advisory).
        #[arg(long, env = "HEADROOM_BUDGET")]
        budget: Option<f64>,
        /// Budget period.
        #[arg(long, env = "HEADROOM_BUDGET_PERIOD", default_value = "daily")]
        budget_period: String,
        /// Mode: cache (freeze prefix) or token (compress all history).
        #[arg(long, env = "HEADROOM_MODE", default_value = "cache")]
        mode: String,
        /// No rate limiting (alias for --rpm/--tpm unlimited).
        #[arg(long)]
        no_rate_limit: bool,
        /// Protect tool results from compression (exact outputs pass
        /// through verbatim). Accepts a bare flag or a value: a truthy
        /// value ("true"/"1"/"yes"/"on"/"all"/"*") protects every tool;
        /// a comma-separated tool list ("Bash,gh") protects only those
        /// tools; a falsy value ("false"/"0"/"no"/"off") disables it.
        /// Honors HEADROOM_PROTECT_TOOL_RESULTS.
        #[arg(
            long,
            env = "HEADROOM_PROTECT_TOOL_RESULTS",
            num_args = 0..=1,
            default_missing_value = "true"
        )]
        protect_tool_results: Option<String>,
    },
    /// Check that the proxy and client routing are healthy.
    Doctor {
        /// Port the proxy listens on.
        #[arg(short, long, default_value_t = 8787, env = "HEADROOM_PORT")]
        port: u16,
    },
    /// Show durable compression savings over time.
    Savings {
        /// Emit machine-readable JSON.
        #[arg(long)]
        json: bool,
        /// Reset (delete) the ledger.
        #[arg(long)]
        reset: bool,
    },
    /// Retrieve original content by hash.
    Retrieve {
        /// The CCR hash (12-24 hex) or a full marker.
        hash: String,
    },
    /// Run the MCP stdio server (tools: compress, retrieve, stats, read).
    Mcp {
        /// Accept the Python-style "serve" word for drop-in compatibility.
        #[arg(default_value = "serve")]
        command: String,
        /// Proxy URL for proxy-store fallback.
        #[arg(long, env = "HEADROOM_PROXY_URL")]
        proxy_url: Option<String>,
    },
    /// Manage memories stored in Headroom.
    Memory {
        #[command(subcommand)]
        cmd: headroom_cli::memory_cmd::MemoryCommand,
    },
    /// Analyze proxy performance from logs.
    Perf {
        /// Hours of logs to analyze.
        #[arg(long, default_value_t = 168)]
        hours: u64,
        /// Output format.
        #[arg(long, value_enum, default_value_t = headroom_cli::perf::PerfFormat::Text)]
        format: headroom_cli::perf::PerfFormat,
    },
    /// Show original vs compressed content for recent proxy requests.
    Inspect {
        /// Number of recent requests.
        #[arg(long, default_value_t = 1)]
        last: usize,
        /// Emit JSON.
        #[arg(long)]
        json: bool,
    },
    /// Audit Read-tool traffic for compression opportunities.
    AuditReads {
        /// Transcript directory (default ~/.claude/projects).
        #[arg(long)]
        path: Option<String>,
        /// Emit JSON.
        #[arg(long)]
        json: bool,
    },
    /// Wrap a CLI tool to run through the proxy.
    Wrap {
        /// Tool to wrap (claude, codex, grok, agy, ...).
        tool: String,
        /// Proxy port.
        #[arg(short, long, default_value_t = 8787)]
        port: u16,
        /// Print env instead of exec.
        #[arg(long)]
        print_env: bool,
        /// Enable the Claude 1M-context beta (claude only).
        #[arg(long = "1m")]
        one_m: bool,
        /// Force the Codex ChatGPT route (auto-detected from codex auth.json).
        #[arg(long, conflicts_with = "print_env")]
        chatgpt: bool,
        /// Args passed to the tool.
        args: Vec<String>,
    },
    /// Undo durable Headroom wrapping.
    Unwrap {
        /// Tool to unwrap.
        #[arg(default_value = "claude")]
        tool: String,
    },
    /// Install and manage persistent proxy deployments.
    Install {
        #[command(subcommand)]
        cmd: InstallCommand,
    },
    /// Install durable integrations for supported clients.
    Init {
        /// Client (claude, codex).
        client: String,
        /// Proxy port.
        #[arg(short, long, default_value_t = 8787)]
        port: u16,
    },
    /// Run difftastic (structural diff).
    Diff {
        args: Vec<String>,
    },
    /// Run scc (lines-of-code probe).
    Loc {
        args: Vec<String>,
    },
    /// Run ast-grep (structural search).
    Sg {
        args: Vec<String>,
    },
    /// Update Headroom (source rebuild notice).
    Update,
    /// Inspect runtime feature-rollout policy.
    Rollout,
    /// Show what telemetry collects and how to opt out.
    Telemetry {
        /// Show the payload.
        #[arg(long)]
        show: bool,
    },
    /// Manage the GitHub Copilot OAuth token.
    CopilotAuth {
        #[command(subcommand)]
        cmd: CopilotAuthCommand,
    },
    /// Capture and compare network traffic.
    Capture {
        label: String,
    },
    /// Run compression evaluation fixtures.
    Evals,
    /// Learn from tool call failures (store a lesson).
    Learn {
        /// The lesson text.
        #[arg(long)]
        lesson: Option<String>,
    },
    /// Render a token-savings profile env.
    AgentSavings {
        /// Profile name (agent-90, balanced, coding).
        #[arg(default_value = "agent-90")]
        profile: String,
        /// Output format (shell, json).
        #[arg(long, default_value = "shell")]
        format: String,
    },
    /// Show output-token reduction report.
    OutputSavings,
    /// Open the savings dashboard URL.
    Dashboard {
        /// Proxy port.
        #[arg(short, long, default_value_t = 8787)]
        port: u16,
    },
    /// Deploy a turnkey local proxy and configure clients.
    Deploy {
        /// Proxy port.
        #[arg(short, long, default_value_t = 8787)]
        port: u16,
    },
    /// Recover agent state left in a temporary Headroom home.
    Recover,
    /// Manage bundled CLI tool binaries (ast-grep, difft, scc).
    Tools {
        /// Action: list, doctor, install.
        #[arg(default_value = "list")]
        action: String,
    },
}

#[derive(Subcommand)]
enum InstallCommand {
    /// Write a systemd user unit for the proxy.
    Apply {
        /// Deployment profile name.
        #[arg(long, default_value = "default")]
        profile: String,
        /// Proxy port.
        #[arg(short, long, default_value_t = 8787, env = "HEADROOM_PORT")]
        port: u16,
        /// Bind address written into the unit.
        #[arg(long, default_value = "127.0.0.1", env = "HEADROOM_HOST")]
        host: String,
        /// Extra Environment=KEY=VALUE lines for the unit (repeatable).
        #[arg(long = "env", value_name = "KEY=VALUE")]
        envs: Vec<String>,
    },
    /// Remove the unit file.
    Remove {
        #[arg(long, default_value = "default")]
        profile: String,
    },
    /// Show unit status.
    Status {
        #[arg(long, default_value = "default")]
        profile: String,
    },
}

#[derive(Subcommand)]
enum CopilotAuthCommand {
    /// Store the token.
    Login {
        /// The token (omit to see usage).
        token: Option<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ProxyRoute {
    port: u16,
    openai_api: String,
    anthropic_api: String,
}

fn parse_route_spec(spec: &str, default_anthropic_api: &str) -> Result<ProxyRoute> {
    let invalid = || anyhow::anyhow!("invalid route {spec:?}: expected PORT=OPENAI_URL[|ANTHROPIC_URL]");
    let (port_raw, urls_raw) = spec.split_once('=').ok_or_else(invalid)?;
    if port_raw.is_empty() || urls_raw.is_empty() {
        return Err(invalid());
    }
    let port: u16 = port_raw.parse().map_err(|_| invalid())?;
    if port == 0 {
        return Err(anyhow::anyhow!("invalid route {spec:?}: port must be greater than zero"));
    }
    let mut parts = urls_raw.split('|');
    let openai_api = parts.next().unwrap_or_default();
    if openai_api.trim().is_empty() {
        return Err(anyhow::anyhow!("invalid route {spec:?}: OpenAI URL must be non-empty"));
    }
    validate_api_url(openai_api).map_err(|e| anyhow::anyhow!("invalid route {spec:?}: {e}"))?;
    let anthropic_api = match parts.next() {
        None => default_anthropic_api,
        Some(url) if url.trim().is_empty() => {
            return Err(anyhow::anyhow!("invalid route {spec:?}: Anthropic URL must be non-empty"));
        }
        Some(url) => url,
    };
    validate_api_url(anthropic_api).map_err(|e| anyhow::anyhow!("invalid route {spec:?}: {e}"))?;
    if parts.next().is_some() {
        return Err(anyhow::anyhow!("invalid route {spec:?}: expected at most one '|' separator"));
    }
    Ok(ProxyRoute {
        port,
        openai_api: openai_api.to_string(),
        anthropic_api: anthropic_api.to_string(),
    })
}

/// Require an http(s) URL with a non-empty host (route specs and upstreams).
fn validate_api_url(url: &str) -> Result<()> {
    let url = url.trim();
    let lower = url.to_ascii_lowercase();
    let Some(pos) = lower.find("://") else {
        anyhow::bail!("API URL {url:?} must start with http:// or https://");
    };
    let scheme = &lower[..pos + 3];
    if scheme != "http://" && scheme != "https://" {
        anyhow::bail!("API URL {url:?} must start with http:// or https://");
    }
    let host = url[pos + 3..].split(['/', ':', '?', '#']).next().unwrap_or("");
    if host.trim().is_empty() {
        anyhow::bail!("API URL {url:?} must have a non-empty host");
    }
    Ok(())
}

/// Resolve `--host` + port to a bind address.
///
/// Accepts a bare IPv4/IPv6 address ("127.0.0.1", "::1"), the bracketed
/// IPv6 form ("[::1]"), and resolvable hostnames ("localhost") — so
/// `--host ::1 --port 8787` binds `[::1]:8787` instead of failing.
fn bind_addr(host: &str, port: u16) -> Result<SocketAddr> {
    let host = host.trim();
    if host.is_empty() {
        anyhow::bail!("--host must not be empty");
    }
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return Ok(SocketAddr::new(ip, port));
    }
    if let Ok(addr) = format!("{host}:{port}").parse::<SocketAddr>() {
        return Ok(addr);
    }
    use std::net::ToSocketAddrs;
    if let Ok(mut addrs) = (host, port).to_socket_addrs() {
        if let Some(addr) = addrs.next() {
            return Ok(addr);
        }
    }
    anyhow::bail!("invalid --host {host:?}: expected an IP address, a bracketed [IPv6] literal, or a resolvable hostname")
}

/// Fail fast when two listeners (or a listener and `--mcp-port`) would bind
/// the same port. Runs before anything is bound or spawned.
fn check_listener_port_collisions(listener_ports: &[u16], mcp_port: Option<u16>) -> Result<()> {
    let mut seen = std::collections::BTreeSet::new();
    for &p in listener_ports {
        if !seen.insert(p) {
            anyhow::bail!("port {p} is claimed by more than one listener; use distinct ports");
        }
    }
    if let Some(mp) = mcp_port {
        if seen.contains(&mp) {
            anyhow::bail!(
                "--mcp-port {mp} collides with a proxy listener on the same port; choose a different port"
            );
        }
    }
    Ok(())
}

/// Apply the `--protect-tool-results` / HEADROOM_PROTECT_TOOL_RESULTS
/// specification onto a compression config, using the same selective
/// semantics as the proxy crate's env parsing (compress_request.rs):
/// truthy words protect every tool, a falsy word disables protection,
/// and anything else is a comma-separated list of tool names to protect
/// exactly.
fn apply_protect_tool_results(config: &mut RequestCompressConfig, raw: &str) {
    let trimmed = raw.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "" | "0" | "false" | "no" | "off" => {}
        "1" | "true" | "yes" | "on" | "all" | "*" => {
            config.protect_all_tool_results = true;
            if !config.protect_tool_results.iter().any(|t| t == "*") {
                config.protect_tool_results.push("*".to_string());
            }
        }
        _ => {
            for tool in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if !config.protect_tool_results.iter().any(|t| t.eq_ignore_ascii_case(tool)) {
                    config.protect_tool_results.push(tool.to_string());
                }
            }
        }
    }
}

/// Reject `--rpm 0` / `--tpm 0` (#160): a zero limit is almost always a
/// mistake — `--no-rate-limit` is the way to disable limiting.
fn validate_rate_limit(flag: &str, value: u32) -> Result<()> {
    if value == 0 {
        anyhow::bail!("{flag} 0 is not allowed; pass --no-rate-limit to disable rate limiting");
    }
    Ok(())
}

fn parse_route_specs(specs: &[String], default_anthropic_api: &str) -> Result<Vec<ProxyRoute>> {
    let mut routes = Vec::with_capacity(specs.len());
    let mut seen_ports = std::collections::BTreeSet::new();
    for spec in specs {
        let route = parse_route_spec(spec, default_anthropic_api)?;
        if !seen_ports.insert(route.port) {
            anyhow::bail!("invalid route {spec:?}: duplicate port {}", route.port);
        }
        routes.push(route);
    }
    Ok(routes)
}

struct ProxyOptions {
    host: String,
    port: u16,
    mcp_port: Option<u16>,
    routes: Vec<String>,
    anthropic_api: String,
    openai_api: String,
    stateless: bool,
    rpm: Option<u32>,
    tpm: Option<u32>,
    budget: Option<f64>,
    budget_period: String,
    mode: String,
    no_rate_limit: bool,
    protect_tool_results: Option<String>,
}

#[tokio::main]
async fn main() -> Result<()> {
    reset_sigpipe();
    let cli = Cli::parse();
    match cli.command {
        Commands::Proxy { host, port, mcp_port, routes, anthropic_api_url, openai_api_url, stateless, rpm, tpm, budget, budget_period, mode, no_rate_limit, protect_tool_results } => {
            run_proxy(ProxyOptions {
                host,
                port,
                mcp_port,
                routes,
                anthropic_api: anthropic_api_url,
                openai_api: openai_api_url,
                stateless,
                rpm,
                tpm,
                budget,
                budget_period,
                mode,
                no_rate_limit,
                protect_tool_results,
            }).await
        }
        Commands::Doctor { port } => doctor(port).await,
        Commands::Savings { json, reset } => savings(json, reset),
        Commands::Retrieve { hash } => retrieve(&hash),
        Commands::Mcp { command, proxy_url } => {
            if command != "serve" {
                anyhow::bail!("unknown mcp subcommand: {command} (only 'serve' is supported)");
            }
            run_mcp(proxy_url)
        }
        Commands::Memory { cmd } => headroom_cli::memory_cmd::run(cmd),
        Commands::Perf { hours, format } => headroom_cli::perf::run(hours, format),
        Commands::Inspect { last, json } => headroom_cli::inspect::run(last, json),
        Commands::AuditReads { path, json } => headroom_cli::audit_reads::run(path, json),
        Commands::Wrap { tool, port, print_env, one_m, chatgpt, args } => {
            headroom_cli::wrap::wrap_with_auth(&tool, port, &args, print_env, one_m, chatgpt)
        }
        Commands::Unwrap { tool } => headroom_cli::wrap::unwrap(&tool),
        Commands::Install { cmd } => match cmd {
            InstallCommand::Apply { profile, port, host, envs } => {
                let path = headroom_cli::install::write_unit(port, &host, &profile, &envs)?;
                println!("unit written: {}", path.display());
                println!("reload: systemctl --user daemon-reload");
                println!("start: systemctl --user start headroom-proxy-{profile}");
                Ok(())
            }
            InstallCommand::Remove { profile } => {
                let removed = headroom_cli::install::remove_unit(&profile)?;
                println!("{}", if removed { "unit removed" } else { "no unit found" });
                Ok(())
            }
            InstallCommand::Status { profile } => {
                println!("{}", headroom_cli::install::status(&profile));
                Ok(())
            }
        },
        Commands::Init { client, port } => {
            let note = headroom_cli::install::init_client(&client, port)?;
            println!("{note}");
            Ok(())
        }
        Commands::Diff { args } => std::process::exit(headroom_cli::passthrough::diff(&args)?),
        Commands::Loc { args } => std::process::exit(headroom_cli::passthrough::loc(&args)?),
        Commands::Sg { args } => std::process::exit(headroom_cli::passthrough::sg(&args)?),
        Commands::Update => headroom_cli::misc::update().await,
        Commands::Rollout => headroom_cli::misc::rollout(),
        Commands::Telemetry { show } => headroom_cli::misc::telemetry(show),
        Commands::CopilotAuth { cmd } => match cmd {
            CopilotAuthCommand::Login { token } => headroom_cli::misc::copilot_login(token.as_deref()),
        },
        Commands::Capture { label } => headroom_cli::misc::capture(&label),
        Commands::Evals => headroom_cli::misc::evals(),
        Commands::Learn { lesson } => match lesson {
            Some(l) => headroom_cli::misc::learn(&l),
            None => {
                let db = headroom_store::memory::MemoryDb::open_default()?;
                for m in db.list(10, None, None)? {
                    println!("[{}] {}", m.id, m.content);
                }
                Ok(())
            }
        },
        Commands::AgentSavings { profile, format } => {
            headroom_cli::misc::agent_savings(&profile, &format)
        }
        Commands::OutputSavings => headroom_cli::misc::output_savings(),
        Commands::Dashboard { port } => headroom_cli::misc::dashboard(port),
        Commands::Deploy { port } => headroom_cli::misc::deploy(port),
        Commands::Recover => headroom_cli::misc::recover(),
        Commands::Tools { action } => headroom_cli::misc::tools(&action),
    }
}

async fn run_proxy(options: ProxyOptions) -> Result<()> {
    let ProxyOptions {
        host,
        port,
        mcp_port,
        routes,
        anthropic_api,
        openai_api,
        stateless,
        rpm,
        tpm,
        budget,
        budget_period,
        mode,
        no_rate_limit,
        protect_tool_results,
    } = options;
    if let Some(rpm) = rpm {
        validate_rate_limit("--rpm", rpm)?;
    }
    if let Some(tpm) = tpm {
        validate_rate_limit("--tpm", tpm)?;
    }
    let routed = !routes.is_empty();
    let route_list = if routes.is_empty() {
        vec![ProxyRoute { port, openai_api, anthropic_api }]
    } else {
        parse_route_specs(&routes, &anthropic_api)?
    };
    // Fail fast on duplicate listener ports / --mcp-port collisions before
    // anything is bound or spawned.
    let listener_ports: Vec<u16> = route_list.iter().map(|route| route.port).collect();
    check_listener_port_collisions(&listener_ports, mcp_port)?;
    let (rpm, tpm) = if no_rate_limit { (None, None) } else { (rpm, tpm) };
    let budget = budget.map(|limit_usd| headroom_proxy::budget::Budget {
        limit_usd,
        period: headroom_proxy::budget::BudgetPeriod::parse(&budget_period)
            .unwrap_or(headroom_proxy::budget::BudgetPeriod::Daily),
    });
    let cache_mode = mode != "token";
    let mut compress_config = RequestCompressConfig::default();
    if let Some(raw) = protect_tool_results {
        apply_protect_tool_results(&mut compress_config, &raw);
    }
    let primary_port = route_list.first().map(|route| route.port).unwrap_or(port);

    // Bind every listener up front so port-in-use errors surface before
    // any server task is spawned.
    let mut bound: Vec<(SocketAddr, tokio::net::TcpListener, Arc<ProxyState>)> =
        Vec::with_capacity(route_list.len());
    for route in route_list {
        let upstream = Upstream::new(route.anthropic_api, route.openai_api)?;
        let store = if stateless {
            None
        } else {
            match CompressionStore::open(&StoreConfig::default()) {
                Ok(s) => Some(s),
                Err(e) => {
                    eprintln!("warning: CCR store unavailable ({e}); continuing stateless");
                    None
                }
            }
        };
        let state = Arc::new(ProxyState {
            config: compress_config.clone(),
            upstream,
            store,
            ledger: SavingsLedger::open_default(),
            started: Instant::now(),
            version: headroom_core::VERSION,
            requests_total: AtomicU64::new(0),
            requests_compressed: AtomicU64::new(0),
            tokens_saved_total: AtomicU64::new(0),
            errors_total: AtomicU64::new(0),
            by_client: Mutex::new(std::collections::BTreeMap::new()),
            rate_limiter: headroom_proxy::rate_limit::RateLimiter::new(rpm, tpm),
            budget,
            metrics: headroom_proxy::metrics::Metrics::new(),
            sessions: headroom_proxy::session::SessionTracker::new(),
            cache_mode,
        });
        let addr = bind_addr(&host, route.port)?;
        let listener = tokio::net::TcpListener::bind(addr).await?;
        eprintln!("headroom-proxy v{} listening on http://{addr} (mode: {mode})", headroom_core::VERSION);
        bound.push((addr, listener, state));
    }

    let mut mcp_bound = None;
    if let Some(mcp_port) = mcp_port {
        let store = if stateless {
            None
        } else {
            match CompressionStore::open(&StoreConfig::default()) {
                Ok(s) => Some(s),
                Err(e) => {
                    eprintln!("warning: MCP CCR store unavailable ({e}); continuing stateless");
                    None
                }
            }
        };
        let ctx = headroom_mcp::server::McpContext {
            store,
            ledger: SavingsLedger::open_default(),
            proxy_url: format!("http://{host}:{primary_port}"),
            read_cache: Default::default(),
        };
        let addr = bind_addr(&host, mcp_port)?;
        let listener = tokio::net::TcpListener::bind(addr).await?;
        eprintln!("headroom-mcp v{} listening on http://{addr}/mcp", headroom_core::VERSION);
        mcp_bound = Some((addr, listener, ctx));
    }

    // Startup banner: document which ports are bound. In --route mode the
    // --port value is not bound (each route owns its port).
    let mut banner_ports: Vec<String> = bound.iter().map(|(addr, _, _)| addr.port().to_string()).collect();
    if let Some((addr, _, _)) = &mcp_bound {
        banner_ports.push(format!("{} (mcp)", addr.port()));
    }
    if routed {
        eprintln!(
            "--route active: bound port(s) {} (--port {port} ignored while --route is set)",
            banner_ports.join(", ")
        );
    } else if mcp_port.is_some() {
        eprintln!("bound port(s): {}", banner_ports.join(", "));
    }

    // Graceful shutdown: Ctrl-C (all platforms) and SIGTERM (unix) release
    // every listener together via a watch channel.
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(());
    tokio::spawn(async move {
        wait_for_shutdown_signal().await;
        let _ = shutdown_tx.send(());
    });

    if bound.len() == 1 && mcp_bound.is_none() {
        let (_, listener, state) = bound.pop().expect("one listener");
        return headroom_proxy::server::serve_listener_with_shutdown(
            state,
            listener,
            shutdown_signal(shutdown_rx),
        )
        .await
        .map_err(|e| anyhow::anyhow!("listener failed: {e}"));
    }

    let mut tasks = tokio::task::JoinSet::new();
    for (addr, listener, state) in bound {
        let shutdown = shutdown_signal(shutdown_rx.clone());
        tasks.spawn(async move {
            headroom_proxy::server::serve_listener_with_shutdown(state, listener, shutdown)
                .await
                .map_err(|e| anyhow::anyhow!("listener {addr} failed: {e}"))
        });
    }
    if let Some((addr, listener, ctx)) = mcp_bound {
        let shutdown = shutdown_signal(shutdown_rx);
        tasks.spawn(async move {
            headroom_mcp::http::serve_http_listener_with_shutdown(ctx, listener, shutdown)
                .await
                .map_err(|e| anyhow::anyhow!("MCP listener {addr} failed: {e}"))
        });
    }
    while let Some(result) = tasks.join_next().await {
        match result {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(e),
            Err(e) => return Err(anyhow::anyhow!("proxy listener task failed: {e}")),
        }
    }
    Ok(())
}

/// Block until Ctrl-C or (on unix) SIGTERM arrives.
async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        if let Ok(mut term) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = term.recv() => {}
            }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}

/// Graceful-shutdown future handed to each listener: resolves when the
/// watch channel fires (signal watcher sent, or the sender was dropped).
async fn shutdown_signal(mut rx: tokio::sync::watch::Receiver<()>) {
    let _ = rx.changed().await;
}

async fn doctor(port: u16) -> Result<()> {
    let base = format!("http://127.0.0.1:{port}");
    let client = reqwest::Client::new();
    let mut failures = 0u32;
    let mut warnings = 0u32;

    let live = client
        .get(format!("{base}/livez"))
        .timeout(std::time::Duration::from_secs(3))
        .send()
        .await;
    match live {
        Ok(r) if r.status().is_success() => {
            let v: serde_json::Value = r.json().await.unwrap_or_default();
            let ver = v["version"].as_str().unwrap_or("?");
            println!("| {:<12} | {:<6} | proxy running at {base} (v{ver}) |", "proxy", "pass");
        }
        _ => {
            println!("| {:<12} | {:<6} | proxy not reachable at {base} |", "proxy", "FAIL");
            failures += 1;
        }
    }

    let ready = client
        .get(format!("{base}/readyz"))
        .timeout(std::time::Duration::from_secs(5))
        .send()
        .await;
    match ready {
        Ok(r) if r.status().is_success() => {
            let v: serde_json::Value = r.json().await.unwrap_or_default();
            let is_ready = v["ready"].as_bool().unwrap_or(false);
            if is_ready {
                println!("| {:<12} | {:<6} | /readyz reports ready |", "readiness", "pass");
            } else {
                println!("| {:<12} | {:<6} | /readyz reports not ready |", "readiness", "FAIL");
                failures += 1;
            }
            let upstream_ok = v["checks"]["upstream"]["ready"].as_bool().unwrap_or(false);
            if upstream_ok {
                println!("| {:<12} | {:<6} | upstream reachable |", "upstream", "pass");
            } else {
                println!("| {:<12} | {:<6} | upstream unreachable |", "upstream", "warn");
                warnings += 1;
            }
        }
        _ => {
            println!("| {:<12} | {:<6} | /readyz unreachable |", "readiness", "FAIL");
            failures += 1;
        }
    }

    let routed = std::env::var("ANTHROPIC_BASE_URL")
        .map(|v| env_url_routes_to_port(&v, port))
        .unwrap_or(false)
        || std::env::var("OPENAI_BASE_URL")
            .map(|v| env_url_routes_to_port(&v, port))
            .unwrap_or(false);
    if routed {
        println!("| {:<12} | {:<6} | shell routes through the proxy |", "shell env", "pass");
    } else {
        println!("| {:<12} | {:<6} | ANTHROPIC_BASE_URL / OPENAI_BASE_URL unset |", "shell env", "warn");
        warnings += 1;
        println!("  fix: export ANTHROPIC_BASE_URL={base}");
    }

    println!();
    println!("{failures} failure(s), {warnings} warning(s)");
    std::process::exit(if failures > 0 { 2 } else if warnings > 0 { 1 } else { 0 });
}

/// True if `url` is a loopback URL (127.0.0.1, localhost, [::1], ...) whose
/// port equals `port` — case-insensitive, IPv4 and IPv6.
///
/// Parses the URL's host and port instead of substring-matching so
/// "http://example.com:8787" never counts as routed.
fn env_url_routes_to_port(url: &str, port: u16) -> bool {
    let url = url.trim();
    let Some(scheme_pos) = url.find("://") else { return false };
    let scheme = url[..scheme_pos].to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return false;
    }
    let authority = url[scheme_pos + 3..]
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("");
    // Strip userinfo ("user:pass@host:port").
    let authority = authority.rsplit('@').next().unwrap_or("");
    let (host, port_str) = if let Some(inner) = authority.strip_prefix('[') {
        // [::1]:8787
        match inner.split_once(']') {
            Some((h, suffix)) => (h, suffix.strip_prefix(':')),
            None => return false,
        }
    } else {
        match authority.rsplit_once(':') {
            Some((h, p)) => (h, Some(p)),
            None => (authority, None),
        }
    };
    if !is_loopback_host(host) {
        return false;
    }
    match port_str.map(str::trim).filter(|s| !s.is_empty()) {
        Some(p) => p.parse::<u16>() == Ok(port),
        // No explicit port: the scheme's default must match.
        None => port == if scheme == "https" { 443 } else { 80 },
    }
}

/// Loopback host check: 127.0.0.1, localhost, ::1 (any spelling), case-
/// insensitive.
fn is_loopback_host(host: &str) -> bool {
    let h = host.trim().to_ascii_lowercase();
    h == "localhost"
        || h.parse::<std::net::IpAddr>().map(|ip| ip.is_loopback()).unwrap_or(false)
}

fn savings(json_output: bool, reset: bool) -> Result<()> {
    let ledger = SavingsLedger::open_default();
    if reset {
        ledger.reset()?;
        println!("ledger reset");
        return Ok(());
    }
    let events = ledger.read_all();
    let aggregated = headroom_store::ledger::aggregate(&events);
    if json_output {
        println!("{}", serde_json::to_string_pretty(&aggregated)?);
        return Ok(());
    }
    let windows = &aggregated["windows"];
    let rows = [
        ("Today", "today"),
        ("Last 7 days", "last_7_days"),
        ("Last 30 days", "last_30_days"),
    ];
    for (label, key) in rows {
        let w = &windows[key];
        let saved = w["tokens_saved"].as_i64().unwrap_or(0);
        let before = w["tokens_before"].as_i64().unwrap_or(0);
        let pct = w["savings_percent"].as_f64().unwrap_or(0.0);
        let cost = w["cost_usd"].as_f64().unwrap_or(0.0);
        println!("{label:<12} {pct:.1}%  saved {saved} / {before} tokens  ${cost:.4}");
    }
    if let Some(models) = aggregated["by_model"].as_array() {
        if !models.is_empty() {
            println!();
            println!("Cost avoided per model:");
            for m in models.iter().take(8) {
                let name = m["model"].as_str().unwrap_or("?");
                let cost = m["cost_usd"].as_f64().unwrap_or(0.0);
                println!("  {name:<40} ${cost:.4}");
            }
        }
    }
    if let Some(clients) = aggregated["by_client"].as_array() {
        if !clients.is_empty() {
            println!();
            println!("Savings by client:");
            for c in clients.iter().take(8) {
                let name = c["client"].as_str().unwrap_or("?");
                let calls = c["calls"].as_i64().unwrap_or(0);
                let saved = c["tokens_saved"].as_i64().unwrap_or(0);
                println!("  {name:<20} {calls} calls - {saved} tokens saved");
            }
        }
    }
    Ok(())
}

fn retrieve(hash: &str) -> Result<()> {
    let store = CompressionStore::open(&StoreConfig::default())?;
    let (normalized, outcome) = resolve_retrieve(&store, hash)?;
    match outcome {
        headroom_store::retrieve::RetrieveOutcome::Found(entry) => {
            println!("{}", entry.original_content);
            Ok(())
        }
        headroom_store::retrieve::RetrieveOutcome::Expired => {
            eprintln!(
                "expired: the original for {normalized} was stored but aged out of the CCR store; re-run the tool or re-read the file for fresh output"
            );
            std::process::exit(2);
        }
        headroom_store::retrieve::RetrieveOutcome::Miss => {
            eprintln!("not found (expired or never stored): {normalized}");
            std::process::exit(1);
        }
    }
}

/// Extract the CCR hash from any supported spelling (bare 12-24 hex,
/// `<<ccr:HASH>>`, `Retrieve original: hash=HASH`, `{"hash": ...}` —
/// case-insensitive) and look it up with the three-way outcome so an
/// expired entry is distinguishable from a miss.
fn resolve_retrieve(
    store: &CompressionStore,
    input: &str,
) -> Result<(String, headroom_store::retrieve::RetrieveOutcome)> {
    let hash = headroom_core::ccr::extract_ccr_hash(input).ok_or_else(|| {
        anyhow::anyhow!(
            "no valid CCR hash in {input:?}: expected 12-24 hex chars, a <<ccr:HASH>> marker, or a 'Retrieve original: hash=HASH' phrase"
        )
    })?;
    let outcome = store.retrieve_outcome(&hash);
    Ok((hash, outcome))
}

fn run_mcp(proxy_url: Option<String>) -> Result<()> {
    let store = match CompressionStore::open(&StoreConfig::default()) {
        Ok(s) => Some(s),
        Err(e) => {
            eprintln!("warning: CCR store unavailable ({e})");
            None
        }
    };
    let ctx = headroom_mcp::server::McpContext {
        store,
        ledger: SavingsLedger::open_default(),
        proxy_url: proxy_url.unwrap_or_else(|| "http://127.0.0.1:8787".into()),
        read_cache: Default::default(),
    };
    headroom_mcp::server::serve_stdio(ctx)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEFAULT_ANTHROPIC: &str = "https://api.anthropic.com";

    #[test]
    fn parses_route_with_default_anthropic_url() {
        let route = parse_route_spec("8787=https://api.example.com/provider", DEFAULT_ANTHROPIC)
            .expect("valid route");
        assert_eq!(route.port, 8787);
        assert_eq!(route.openai_api, "https://api.example.com/provider");
        assert_eq!(route.anthropic_api, DEFAULT_ANTHROPIC);
    }

    #[test]
    fn parses_route_with_explicit_anthropic_url() {
        let route = parse_route_spec(
            "8791=http://127.0.0.1:3425|http://127.0.0.1:3425",
            DEFAULT_ANTHROPIC,
        )
        .expect("valid route");
        assert_eq!(route.port, 8791);
        assert_eq!(route.openai_api, "http://127.0.0.1:3425");
        assert_eq!(route.anthropic_api, "http://127.0.0.1:3425");
    }

    #[test]
    fn rejects_invalid_ports() {
        for spec in ["0=https://example.com", "abc=https://example.com", "65536=https://example.com"] {
            assert!(parse_route_spec(spec, DEFAULT_ANTHROPIC).is_err(), "accepted {spec}");
        }
    }

    #[test]
    fn rejects_route_missing_equals() {
        let err = parse_route_spec("8787https://example.com", DEFAULT_ANTHROPIC)
            .expect_err("missing equals must fail");
        assert!(err.to_string().contains("expected PORT=OPENAI_URL"));
    }

    #[test]
    fn rejects_empty_urls_and_extra_separator() {
        for spec in [
            "8787=",
            "8787=|https://api.anthropic.com",
            "8787=https://example.com|",
            "8787=https://example.com|https://api.anthropic.com|extra",
        ] {
            assert!(parse_route_spec(spec, DEFAULT_ANTHROPIC).is_err(), "accepted {spec}");
        }
    }

    #[test]
    fn rejects_duplicate_ports() {
        let specs = vec![
            "8787=https://one.example.com".to_string(),
            "8787=https://two.example.com".to_string(),
        ];
        let err = parse_route_specs(&specs, DEFAULT_ANTHROPIC).expect_err("duplicate port must fail");
        assert!(err.to_string().contains("duplicate port 8787"));
    }

    #[test]
    fn rejects_urls_without_scheme_or_host() {
        for spec in [
            "8787=example.com",
            "8787=http://",
            "8787=http:///path",
            "8787=ftp://example.com",
            "8787=https://example.com|notaurl",
            "8787=https://example.com|http://",
        ] {
            assert!(parse_route_spec(spec, DEFAULT_ANTHROPIC).is_err(), "accepted {spec}");
        }
    }

    #[test]
    fn validate_api_url_accepts_http_and_https() {
        for url in [
            "https://api.anthropic.com",
            "http://127.0.0.1:3425",
            "https://api.example.com/provider",
            "http://[::1]:9000/v1",
            "  https://spaced.example.com  ",
            "HTTPS://UPPER.CASE/example",
        ] {
            assert!(validate_api_url(url).is_ok(), "rejected {url}");
        }
        for url in ["", "example.com", "8787", "http://", "https://", "://example.com", "ftp://example.com"] {
            assert!(validate_api_url(url).is_err(), "accepted {url:?}");
        }
    }

    #[test]
    fn bind_addr_supports_ipv4_ipv6_and_brackets() {
        let v4 = bind_addr("127.0.0.1", 8787).unwrap();
        assert_eq!(v4, "127.0.0.1:8787".parse::<SocketAddr>().unwrap());
        // Bare IPv6 works without brackets (previously failed).
        let v6 = bind_addr("::1", 8787).unwrap();
        assert_eq!(v6, "[::1]:8787".parse::<SocketAddr>().unwrap());
        // Bracketed IPv6 works too.
        let v6b = bind_addr("[::1]", 8787).unwrap();
        assert_eq!(v6b, "[::1]:8787".parse::<SocketAddr>().unwrap());
        // Hostnames resolve.
        let lh = bind_addr("localhost", 8787).unwrap();
        assert_eq!(lh.port(), 8787);
        assert!(lh.ip().is_loopback());
        // Garbage fails with a clear error.
        let err = bind_addr("no such host", 8787).unwrap_err();
        assert!(err.to_string().contains("invalid --host"), "{err}");
        assert!(bind_addr("", 8787).is_err());
    }

    #[test]
    fn listener_port_collisions_fail_fast() {
        // Duplicate listener ports.
        let err = check_listener_port_collisions(&[8787, 8791, 8787], None).unwrap_err();
        assert!(err.to_string().contains("8787"), "{err}");
        // --mcp-port colliding with a route/proxy port.
        let err = check_listener_port_collisions(&[8787, 8791], Some(8791)).unwrap_err();
        assert!(err.to_string().contains("--mcp-port 8791"), "{err}");
        // Distinct ports (incl. mcp) are fine.
        check_listener_port_collisions(&[8787, 8791], Some(8792)).unwrap();
        check_listener_port_collisions(&[8787], None).unwrap();
    }

    #[test]
    fn zero_rate_limits_rejected() {
        assert!(validate_rate_limit("--rpm", 0).is_err());
        assert!(validate_rate_limit("--tpm", 0).is_err());
        let rpm_err = validate_rate_limit("--rpm", 0).unwrap_err();
        assert!(rpm_err.to_string().contains("--no-rate-limit"), "{rpm_err}");
        validate_rate_limit("--rpm", 1).unwrap();
        validate_rate_limit("--tpm", 100).unwrap();
    }

    #[test]
    fn protect_tool_results_selective_list_protects_only_named_tools() {
        let mut config = RequestCompressConfig::default();
        apply_protect_tool_results(&mut config, "Bash,gh");
        assert!(!config.protect_all_tool_results, "selective list must not enable protect-all");
        assert_eq!(config.protect_tool_results, vec!["Bash".to_string(), "gh".to_string()]);
        // Re-appending the same tools must not duplicate entries.
        apply_protect_tool_results(&mut config, "bash, GH");
        assert_eq!(
            config.protect_tool_results.len(), 2,
            "duplicate tool entries: {:?}",
            config.protect_tool_results
        );
    }

    #[test]
    fn protect_tool_results_truthy_values_protect_all() {
        for raw in ["true", "1", "yes", "on", "all", "*"] {
            let mut config = RequestCompressConfig::default();
            apply_protect_tool_results(&mut config, raw);
            assert!(config.protect_all_tool_results, "{raw:?} must enable protect-all");
            assert!(
                config.protect_tool_results.iter().any(|t| t == "*"),
                "{raw:?} must add the \"*\" wildcard"
            );
        }
    }

    #[test]
    fn protect_tool_results_falsy_values_disable() {
        for raw in ["false", "0", "no", "off", ""] {
            let mut config = RequestCompressConfig::default();
            apply_protect_tool_results(&mut config, raw);
            assert!(!config.protect_all_tool_results, "{raw:?} must stay disabled");
            assert!(config.protect_tool_results.is_empty(), "{raw:?} must not add tools");
        }
    }

    #[test]
    fn doctor_loopback_routing_matches_host_and_port() {
        // IPv4 loopback.
        assert!(env_url_routes_to_port("http://127.0.0.1:8787", 8787));
        assert!(!env_url_routes_to_port("http://127.0.0.1:8788", 8787));
        // localhost, case-insensitive.
        assert!(env_url_routes_to_port("http://LOCALHOST:8787", 8787));
        assert!(env_url_routes_to_port("http://localhost:8787/api", 8787));
        // IPv6 loopback, both spellings.
        assert!(env_url_routes_to_port("http://[::1]:8787", 8787));
        assert!(env_url_routes_to_port("http://[0:0:0:0:0:0:0:1]:8787", 8787));
        assert!(!env_url_routes_to_port("http://[::1]:8788", 8787));
        // Substring traps: remote hosts with our port in the path never match.
        assert!(!env_url_routes_to_port("http://example.com:8787", 8787));
        assert!(!env_url_routes_to_port("https://example.com/path:8787", 8787));
        assert!(!env_url_routes_to_port("example.com", 8787));
        assert!(!env_url_routes_to_port("127.0.0.1:8787", 8787));
        // Non-loopback host is never routed even with matching port.
        assert!(!env_url_routes_to_port("http://192.168.1.5:8787", 8787));
        // userinfo is stripped.
        assert!(env_url_routes_to_port("http://user:pass@127.0.0.1:8787", 8787));
        // Default ports match without an explicit :port.
        assert!(env_url_routes_to_port("http://localhost", 80));
        assert!(env_url_routes_to_port("https://localhost", 443));
        assert!(!env_url_routes_to_port("http://localhost", 8787));
        assert!(is_loopback_host("LOCALHOST"));
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("[::1]".trim_matches(['[', ']'])));
        assert!(!is_loopback_host("example.com"));
    }

    #[test]
    fn retrieve_resolves_all_supported_hash_spellings() {
        let store = headroom_store::ccr::CompressionStore::open_memory().unwrap();
        let hash = store
            .store_original("original payload", "compressed", 100, 10, None, None)
            .unwrap();
        assert_eq!(hash.len(), 24);

        let cases = [
            hash.clone(),
            hash.to_uppercase(),
            hash[..12].to_string(),           // 12-char SmartCrusher form
            format!("<<ccr:{hash}>>"),
            format!("<<ccr:{},base64,4.5KB>>", hash),
            format!("Retrieve original: hash={hash}"),
            format!("{{\"hash\":\"{hash}\"}}"),
            format!("<<ccr:{}>>", hash.to_uppercase()),
        ];
        for input in &cases {
            let (normalized, outcome) = resolve_retrieve(&store, input)
                .unwrap_or_else(|e| panic!("failed to resolve {input:?}: {e}"));
            // The extracted hash is the lowercased input hash (12-char
            // SmartCrusher keys stay as given; the store prefix-resolves them).
            let expected = headroom_core::ccr::extract_ccr_hash(input).unwrap();
            assert_eq!(normalized, expected, "input {input:?}");
            match outcome {
                headroom_store::retrieve::RetrieveOutcome::Found(entry) => {
                    assert_eq!(entry.original_content, "original payload");
                }
                other => panic!("expected Found for {input:?}, got {other:?}"),
            }
        }

        // Garbage input is a clear error.
        let err = resolve_retrieve(&store, "not a hash").unwrap_err();
        assert!(err.to_string().contains("no valid CCR hash"), "{err}");
    }

    #[test]
    fn retrieve_distinguishes_expired_and_miss() {
        use headroom_store::ccr::{CompressionEntry, StoreError};
        use headroom_store::retrieve::RetrieveOutcome;

        let store = CompressionStore::open_memory().unwrap();
        // Miss: never stored.
        match resolve_retrieve(&store, "000000000000aaaaaaaaaaaa").unwrap().1 {
            RetrieveOutcome::Miss => {}
            other => panic!("expected Miss, got {other:?}"),
        }
        // Expired: stored long ago with a short TTL.
        let stale = CompressionEntry {
            hash: "abcdefabcdefabcdefabcdef".to_string(),
            original_content: "stale payload".to_string(),
            compressed_content: "stale".to_string(),
            original_tokens: 10,
            compressed_tokens: 1,
            original_item_count: None,
            compressed_item_count: None,
            tool_name: None,
            tool_call_id: None,
            query_context: None,
            created_at: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_secs_f64()
                - 100_000.0,
            ttl: 60,
            tool_signature_hash: None,
            compression_strategy: None,
            retrieval_count: 0,
            search_queries: Vec::new(),
            last_accessed: None,
        };
        let res: Result<String, StoreError> = store.store(stale);
        res.unwrap();
        match resolve_retrieve(&store, "abcdefabcdefabcdefabcdef").unwrap().1 {
            RetrieveOutcome::Expired => {}
            other => panic!("expected Expired, got {other:?}"),
        }
    }
}
