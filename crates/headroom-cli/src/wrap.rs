//! wrap / unwrap — launch a CLI tool through the proxy.

use anyhow::Result;

/// Claude 1M-context beta gate (opt-in via `headroom wrap claude --1m`).
const CLAUDE_1M_BETA: &str = "context-1m-2025-08-07";

/// Build the proxy env overrides for a tool (pure; unit-tested).
///
/// - Known tools get their specific base-URL var; anything else defaults
///   to `ANTHROPIC_BASE_URL` (Claude-compatible clients).
/// - `--1m` adds the Claude 1M-context beta env (claude only).
/// - `HEADROOM_PROJECT` is attributed to the current working directory's
///   name unless already set, so the proxy can group sessions per project.
pub fn wrap_envs(tool: &str, port: u16, one_m: bool) -> Vec<(String, String)> {
    let tool_l = tool.to_lowercase();
    let base = format!("http://127.0.0.1:{port}");
    let mut envs = match tool_l.as_str() {
        "codex" => vec![("OPENAI_BASE_URL".to_string(), format!("{base}/v1"))],
        "grok" => vec![
            ("GROK_XAI_API_BASE_URL".to_string(), format!("{base}/xai/v1")),
            ("GROK_CLI_CHAT_PROXY_BASE_URL".to_string(), format!("{base}/grok/v1")),
        ],
        "agy" => vec![
            ("AGY_LLM_GATEWAY_URL".to_string(), format!("{base}/v1")),
            ("AGY_LLM_GATEWAY_WIRE_PROTOCOL".to_string(), "openai".to_string()),
        ],
        _ => vec![("ANTHROPIC_BASE_URL".to_string(), base)],
    };
    if one_m && tool_l == "claude" {
        envs.push(("ANTHROPIC_BETAS".to_string(), CLAUDE_1M_BETA.to_string()));
    }
    if std::env::var("HEADROOM_PROJECT").is_err() {
        let project = std::env::current_dir()
            .ok()
            .and_then(|d| d.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_default();
        if !project.is_empty() {
            envs.push(("HEADROOM_PROJECT".to_string(), project));
        }
    }
    envs
}

/// Build the wrapped `Command` (env + args applied; pure; unit-tested).
pub fn build_command(
    program: &str,
    args: &[String],
    envs: &[(String, String)],
) -> std::process::Command {
    let mut cmd = std::process::Command::new(program);
    cmd.args(args);
    cmd.envs(envs.iter().cloned());
    cmd
}

/// POSIX single-quote a value for `export KEY='VALUE'` lines: wrap in
/// single quotes and splice any embedded `'` as `'\''` so directory names
/// with spaces or shell metacharacters survive `eval`-style sourcing.
fn shell_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

/// Where codex takes its credential from. Decides the provider's auth and
/// route, so a key or token only ever reaches the upstream that issued it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CodexAuth {
    /// ChatGPT login: the token belongs to chatgpt.com.
    ChatGpt,
    /// An API key codex sends itself, from `CODEX_API_KEY` or auth.json.
    ApiKey,
    /// Only `OPENAI_API_KEY` in the env, which codex reads through `env_key`.
    EnvKey,
    /// No credential yet: codex logs in itself, and the proxy routes a
    /// ChatGPT token by its `chatgpt-account-id` header.
    NoCredential,
}

impl CodexAuth {
    /// `auth_json` is `$CODEX_HOME/auth.json` (`None` when absent);
    /// `env_set(name)` tells whether that env var is non-empty. `--chatgpt`
    /// forces the ChatGPT route unless codex would send an API key, which
    /// must not reach chatgpt.com.
    fn resolve(force_chatgpt: bool, auth_json: Option<&str>, env_set: impl Fn(&str) -> bool) -> Result<Self> {
        // codex 0.177.4 sends CODEX_API_KEY even over a ChatGPT login.
        if env_set("CODEX_API_KEY") {
            anyhow::ensure!(
                !force_chatgpt,
                "--chatgpt: codex sends CODEX_API_KEY, which must not reach ChatGPT; unset it or drop --chatgpt"
            );
            return Ok(Self::ApiKey);
        }
        let stored = match auth_json {
            Some(raw) => Self::from_auth_json(raw, force_chatgpt)?,
            None => None,
        };
        match (force_chatgpt, stored) {
            (true, Some(Self::ApiKey)) => Err(anyhow::anyhow!(
                "--chatgpt: codex is logged in with an API key (auth.json); run `codex login` with ChatGPT or drop --chatgpt"
            )),
            (true, _) => Ok(Self::ChatGpt),
            (false, Some(auth)) => Ok(auth),
            (false, None) if env_set("OPENAI_API_KEY") => Ok(Self::EnvKey),
            (false, None) => Ok(Self::NoCredential),
        }
    }

    /// The login auth.json records (`None`: no credential). Errors name
    /// only positions and modes, never the file's values.
    fn from_auth_json(raw: &str, force_chatgpt: bool) -> Result<Option<Self>> {
        let v: serde_json::Value = serde_json::from_str(raw).map_err(|e| {
            anyhow::anyhow!("cannot parse codex auth.json at line {} column {}", e.line(), e.column())
        })?;
        anyhow::ensure!(v.is_object(), "codex auth.json is not a JSON object");
        let has_key = v["OPENAI_API_KEY"].as_str().is_some_and(|k| !k.trim().is_empty());
        Ok(match v.get("auth_mode") {
            // Files written before auth_mode existed.
            None | Some(serde_json::Value::Null) if has_key => Some(Self::ApiKey),
            None | Some(serde_json::Value::Null) if v["tokens"].is_object() => Some(Self::ChatGpt),
            None | Some(serde_json::Value::Null) => None,
            Some(mode) => match mode.as_str() {
                Some("chatgpt" | "chatgptAuthTokens") => Some(Self::ChatGpt),
                Some("apikey") => Some(Self::ApiKey),
                _ if force_chatgpt => Some(Self::ChatGpt),
                mode => anyhow::bail!(
                    "codex auth.json has auth_mode {}, which headroom cannot route; pass --chatgpt if it is a ChatGPT login",
                    mode.unwrap_or("(not a string)")
                ),
            },
        })
    }
}

/// Read `$<home_var>/<file>` (default `~/<dot_dir>/<file>`) with its path;
/// `None` when absent.
fn read_agent_file(home_var: &str, dot_dir: &str, file: &str) -> Result<Option<(std::path::PathBuf, String)>> {
    let home = std::env::var_os(home_var)
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::Path::new(&h).join(dot_dir)));
    let Some(path) = home.map(|h| h.join(file)) else { return Ok(None) };
    match std::fs::read_to_string(&path) {
        Ok(raw) => Ok(Some((path, raw))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(anyhow::anyhow!("cannot read {}: {e}", path.display())),
    }
}

fn codex_args(port: u16, auth: CodexAuth, args: &[String]) -> Vec<String> {
    let (path, auth) = match auth {
        CodexAuth::ChatGpt => ("chatgpt", "requires_openai_auth=true"),
        CodexAuth::ApiKey | CodexAuth::NoCredential => ("v1", "requires_openai_auth=true"),
        CodexAuth::EnvKey => ("v1", r#"env_key="OPENAI_API_KEY""#),
    };
    let mut overrides = vec![
        "-c".into(),
        r#"model_provider="headroom""#.into(),
        "-c".into(),
        format!(
            r#"model_providers.headroom={{name="Headroom",base_url="http://127.0.0.1:{port}/{path}",wire_api="responses",{auth},supports_websockets=false}}"#
        ),
    ];
    overrides.extend_from_slice(args);
    overrides
}

/// Refuse when grok's config.toml (`path`, holding `config`) sets an
/// endpoint that wins over one of the env overrides in `envs`.
fn check_grok_config(envs: &[(String, String)], path: &std::path::Path, config: &str) -> Result<()> {
    // ponytail: a TOML parser, not a line scan, so dotted keys and inline
    // tables (`endpoints.x = ...`, `endpoints = { x = ... }`) are caught too.
    let table: toml::Table = config.parse().map_err(|e: toml::de::Error| {
        // The error's Display quotes the offending line, which may hold a key.
        let at = e.span().map_or(0, |span| span.start);
        let line = config[..at].matches('\n').count() + 1;
        let column = at - config[..at].rfind('\n').map_or(0, |i| i + 1) + 1;
        anyhow::anyhow!("cannot parse {} at line {line} column {column}", path.display())
    })?;
    let endpoints = table.get("endpoints").and_then(toml::Value::as_table);
    for (key, env) in [
        ("cli_chat_proxy_base_url", "GROK_CLI_CHAT_PROXY_BASE_URL"),
        ("xai_api_base_url", "GROK_XAI_API_BASE_URL"),
    ] {
        anyhow::ensure!(
            !(endpoints.is_some_and(|t| t.contains_key(key)) && envs.iter().any(|(k, _)| k == env)),
            "grok config.toml sets [endpoints] {key}, which overrides {env}; remove it to route grok through headroom"
        );
    }
    Ok(())
}

fn check_gateway(port: u16, existing: Option<&str>) -> Result<()> {
    if let Some(url) = existing {
        let url = url.trim_end_matches('/');
        anyhow::ensure!(
            url.is_empty() || url == "https://api.openai.com/v1"
                || url == format!("http://127.0.0.1:{port}/v1"),
            "refusing to redirect another gateway's key to OpenAI (AGY_LLM_GATEWAY_URL)"
        );
    }
    Ok(())
}

/// Print (or exec) the wrapped environment for a tool.
pub fn wrap(tool: &str, port: u16, args: &[String], print_env: bool, one_m: bool) -> Result<()> {
    wrap_with_auth(tool, port, args, print_env, one_m, false)
}

pub fn wrap_with_auth(
    tool: &str,
    port: u16,
    args: &[String],
    print_env: bool,
    one_m: bool,
    chatgpt: bool,
) -> Result<()> {
    let mut cmd = match prepare(tool, port, args, print_env, one_m, chatgpt)? {
        Launch::Print(lines) => {
            for line in lines {
                println!("{line}");
            }
            return Ok(());
        }
        Launch::Run(cmd) => cmd,
    };
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let err = cmd.exec();
        Err(anyhow::anyhow!("exec {} failed: {err}", cmd.get_program().to_string_lossy()))
    }
    #[cfg(not(unix))]
    {
        let status = cmd.status()?;
        std::process::exit(status.code().unwrap_or(1));
    }
}

/// What `wrap` does: print shell lines (`--print-env`) or run the tool.
enum Launch {
    Print(Vec<String>),
    Run(std::process::Command),
}

/// Everything `wrap_with_auth` decides, without printing or exec'ing.
fn prepare(
    tool: &str,
    port: u16,
    args: &[String],
    print_env: bool,
    one_m: bool,
    chatgpt: bool,
) -> Result<Launch> {
    let is_codex = tool.eq_ignore_ascii_case("codex");
    if chatgpt {
        anyhow::ensure!(is_codex, "--chatgpt requires codex");
        anyhow::ensure!(!print_env, "--chatgpt requires command-line options");
    }
    let env_set = |key: &str| std::env::var(key).is_ok_and(|v| !v.trim().is_empty());
    let codex_auth = if is_codex && !print_env {
        let auth_json = read_agent_file("CODEX_HOME", ".codex", "auth.json")?.map(|(_, raw)| raw);
        Some(CodexAuth::resolve(chatgpt, auth_json.as_deref(), env_set)?)
    } else {
        None
    };
    let mut envs = wrap_envs(tool, port, one_m);
    // Inherited values the child must not see.
    let mut unset = Vec::new();
    if codex_auth == Some(CodexAuth::ChatGpt) {
        unset.push("OPENAI_BASE_URL");
    }
    let overrides;
    let args = match codex_auth {
        Some(auth) => {
            overrides = codex_args(port, auth, args);
            &overrides
        }
        None => args,
    };
    let is_grok = tool.eq_ignore_ascii_case("grok");
    // The xAI base also redirects image, video and voice requests, so only
    // API-key users get it.
    if is_grok && !env_set("XAI_API_KEY") {
        unset.push("GROK_XAI_API_BASE_URL");
    }
    envs.retain(|(key, _)| !unset.contains(&key.as_str()));
    if is_grok {
        if let Some((path, config)) = read_agent_file("GROK_HOME", ".grok", "config.toml")? {
            check_grok_config(&envs, &path, &config)?;
        }
    }
    if tool.eq_ignore_ascii_case("agy") {
        check_gateway(port, std::env::var("AGY_LLM_GATEWAY_URL").ok().as_deref())?;
        if !print_env {
            for key in ["AGY_LLM_GATEWAY_API_KEY", "AGY_LLM_GATEWAY_MODELS"] {
                anyhow::ensure!(
                    std::env::var(key).is_ok_and(|v| !v.trim().is_empty()),
                    "set {key} for the OpenAI gateway before running agy"
                );
            }
        }
    }
    if print_env {
        let exports = envs.iter().map(|(k, v)| format!("export {k}={}", shell_quote(v)));
        return Ok(Launch::Print(exports.chain(unset.iter().map(|k| format!("unset {k}"))).collect()));
    }
    let program = which_or_fail(tool)?;
    let mut cmd = build_command(&program, args, &envs);
    for key in unset {
        cmd.env_remove(key);
    }
    Ok(Launch::Run(cmd))
}

/// Remove proxy env overrides (prints the unset lines).
pub fn unwrap(tool: &str) -> Result<()> {
    if tool.eq_ignore_ascii_case("grok") || tool.eq_ignore_ascii_case("agy") {
        for (key, _) in wrap_envs(tool, 0, false) {
            if key != "HEADROOM_PROJECT" {
                println!("unset {key}");
            }
        }
        return Ok(());
    }
    println!("unset ANTHROPIC_BASE_URL");
    println!("unset OPENAI_BASE_URL");
    println!("unset ANTHROPIC_BETAS");
    Ok(())
}

fn which_or_fail(tool: &str) -> Result<String> {
    let path = std::env::var("PATH").unwrap_or_default();
    match which_in(std::env::split_paths(&path), tool) {
        Some(p) => Ok(p),
        None => Err(anyhow::anyhow!("tool not found in PATH: {tool}")),
    }
}

/// Resolve `tool` to the first executable file among `dirs`.
///
/// On Unix, a matching file without any execute bit (mode & 0o111 == 0) is
/// skipped: a non-executable file earlier in PATH must not shadow the real
/// binary.
fn which_in<I, P>(dirs: I, tool: &str) -> Option<String>
where
    I: IntoIterator<Item = P>,
    P: AsRef<std::path::Path>,
{
    for dir in dirs {
        let candidate = dir.as_ref().join(tool);
        if !candidate.is_file() {
            continue;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let Ok(meta) = std::fs::metadata(&candidate) else {
                continue;
            };
            if meta.permissions().mode() & 0o111 == 0 {
                continue;
            }
        }
        return Some(candidate.display().to_string());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exec_bit(path: &std::path::Path, set: bool) {
        use std::os::unix::fs::PermissionsExt;
        let meta = std::fs::metadata(path).unwrap();
        let mut perms = meta.permissions();
        perms.set_mode(if set { 0o755 } else { 0o644 });
        std::fs::set_permissions(path, perms).unwrap();
    }

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("headroom-wrap-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    const AGENT_VARS: &[&str] = &[
        "CODEX_HOME",
        "GROK_HOME",
        "CODEX_API_KEY",
        "OPENAI_API_KEY",
        "XAI_API_KEY",
        "GROK_XAI_API_BASE_URL",
        "PATH",
    ];

    /// Serializes env access and restores `AGENT_VARS` on drop. Starts with
    /// them cleared, `CODEX_HOME` and `GROK_HOME` at an empty temp dir, and
    /// `PATH` holding fake `codex` and `grok` executables.
    struct AgentEnv {
        _lock: std::sync::MutexGuard<'static, ()>,
        saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
        dir: std::path::PathBuf,
    }

    impl AgentEnv {
        fn new(name: &str) -> Self {
            let lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let saved = AGENT_VARS.iter().map(|k| (*k, std::env::var_os(k))).collect();
            let dir = temp_dir(name);
            for tool in ["codex", "grok"] {
                std::fs::write(dir.join(tool), "#!/bin/sh\n").unwrap();
                exec_bit(&dir.join(tool), true);
            }
            for key in AGENT_VARS {
                std::env::remove_var(key);
            }
            for key in ["CODEX_HOME", "GROK_HOME", "PATH"] {
                std::env::set_var(key, &dir);
            }
            Self { _lock: lock, saved, dir }
        }

        fn write(&self, file: &str, text: &str) {
            std::fs::write(self.dir.join(file), text).unwrap();
        }
    }

    impl Drop for AgentEnv {
        fn drop(&mut self) {
            for (key, value) in &self.saved {
                match value {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
            }
        }
    }

    fn run(tool: &str, chatgpt: bool) -> Result<std::process::Command> {
        match prepare(tool, 9090, &["exec".into()], false, false, chatgpt)? {
            Launch::Run(cmd) => Ok(cmd),
            Launch::Print(_) => unreachable!(),
        }
    }

    fn printed(tool: &str) -> Vec<String> {
        match prepare(tool, 9090, &[], true, false, false).unwrap() {
            Launch::Print(lines) => lines,
            Launch::Run(_) => unreachable!(),
        }
    }

    /// The codex provider override; panics when there is none.
    fn provider(cmd: &std::process::Command) -> String {
        cmd.get_args().nth(3).unwrap().to_string_lossy().into_owned()
    }

    /// `None`: inherited; `Some(None)`: removed; `Some(Some(v))`: set.
    fn child_env(cmd: &std::process::Command, key: &str) -> Option<Option<String>> {
        cmd.get_envs()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| v.map(|v| v.to_string_lossy().into_owned()))
    }

    const V1_CODEX_AUTH: &str = r#"base_url="http://127.0.0.1:9090/v1",wire_api="responses",requires_openai_auth=true"#;
    const CHATGPT: &str = r#"base_url="http://127.0.0.1:9090/chatgpt",wire_api="responses",requires_openai_auth=true"#;
    const CHATGPT_LOGIN: &str = r#"{"auth_mode":"chatgpt","OPENAI_API_KEY":null,"tokens":{"access_token":"jwt"}}"#;

    #[test]
    fn codex_api_key_env_never_takes_the_chatgpt_route() {
        let env = AgentEnv::new("codex-api-key");
        // codex sends CODEX_API_KEY over a ChatGPT login, with no account id.
        env.write("auth.json", CHATGPT_LOGIN);
        std::env::set_var("CODEX_API_KEY", "sk-codex");
        let cmd = run("codex", false).unwrap();
        assert!(provider(&cmd).contains(V1_CODEX_AUTH), "{}", provider(&cmd));
        assert_eq!(
            child_env(&cmd, "OPENAI_BASE_URL"),
            Some(Some("http://127.0.0.1:9090/v1".into()))
        );
        let err = run("codex", true).unwrap_err().to_string();
        assert!(err.contains("CODEX_API_KEY"), "{err}");

        // Without auth.json codex still sends it through requires_openai_auth;
        // env_key would demand OPENAI_API_KEY instead.
        std::fs::remove_file(env.dir.join("auth.json")).unwrap();
        assert!(provider(&run("codex", false).unwrap()).contains(V1_CODEX_AUTH));
    }

    #[test]
    fn codex_without_credentials_keeps_its_own_login() {
        let _env = AgentEnv::new("codex-no-credential");
        let cmd = run("codex", false).unwrap();
        assert!(provider(&cmd).contains(V1_CODEX_AUTH), "{}", provider(&cmd));
        // --chatgpt forces the route when nothing contradicts it.
        assert!(provider(&run("codex", true).unwrap()).contains(CHATGPT));
        // An env-only OPENAI_API_KEY is read through env_key, because
        // requires_openai_auth sends no Authorization without auth.json.
        std::env::set_var("OPENAI_API_KEY", "sk-env");
        let env_key = provider(&run("codex", false).unwrap());
        assert!(env_key.contains(r#"/v1",wire_api="responses",env_key="OPENAI_API_KEY""#), "{env_key}");
    }

    #[test]
    fn codex_auth_json_modes_match_exactly() {
        let env = AgentEnv::new("codex-auth-modes");
        let route = |json: &str, chatgpt: bool| {
            env.write("auth.json", json);
            run("codex", chatgpt).map(|cmd| provider(&cmd))
        };
        for (json, expected) in [
            (CHATGPT_LOGIN, CHATGPT),
            // codex follows auth_mode over a leftover key.
            (r#"{"auth_mode":"chatgpt","OPENAI_API_KEY":"sk-old","tokens":{}}"#, CHATGPT),
            (r#"{"auth_mode":"chatgptAuthTokens"}"#, CHATGPT),
            (r#"{"auth_mode":"apikey","OPENAI_API_KEY":"sk-test"}"#, V1_CODEX_AUTH),
            // Files written before auth_mode existed.
            (r#"{"OPENAI_API_KEY":null,"tokens":{"access_token":"jwt"}}"#, CHATGPT),
            (r#"{"OPENAI_API_KEY":"sk-test","tokens":{"access_token":"jwt"}}"#, V1_CODEX_AUTH),
            (r#"{"tokens":false}"#, V1_CODEX_AUTH),
            (r#"{"OPENAI_API_KEY":null}"#, V1_CODEX_AUTH),
        ] {
            let got = route(json, false).unwrap();
            assert!(got.contains(expected), "{json}: {got}");
        }
        for mode in ["agentIdentity", "personalAccessToken", "bedrockApiKey", "chatgpt-invalid"] {
            let json = format!(r#"{{"auth_mode":"{mode}","OPENAI_API_KEY":"sk-test"}}"#);
            let err = route(&json, false).unwrap_err().to_string();
            assert!(err.contains(mode) && err.contains("--chatgpt"), "{err}");
            assert!(route(&json, true).unwrap().contains(CHATGPT), "{mode}");
        }
        assert!(route(r#"{"auth_mode":"apikey","OPENAI_API_KEY":"sk-test"}"#, true).is_err());
        assert!(route("[]", false).is_err());
        let err = route(r#"{"OPENAI_API_KEY":"sk-SECRET-VALUE"#, false).unwrap_err().to_string();
        assert!(!err.contains("sk-SECRET-VALUE"), "{err}");
    }

    #[test]
    fn grok_login_drops_an_inherited_xai_base() {
        let _env = AgentEnv::new("grok-login");
        std::env::set_var("GROK_XAI_API_BASE_URL", "https://elsewhere.example/v1");
        let cmd = run("grok", false).unwrap();
        assert_eq!(child_env(&cmd, "GROK_XAI_API_BASE_URL"), Some(None));
        assert_eq!(
            child_env(&cmd, "GROK_CLI_CHAT_PROXY_BASE_URL"),
            Some(Some("http://127.0.0.1:9090/grok/v1".into()))
        );
        let lines = printed("grok");
        assert!(lines.contains(&"unset GROK_XAI_API_BASE_URL".to_string()), "{lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("export GROK_XAI_API_BASE_URL")));

        std::env::set_var("XAI_API_KEY", "xai-key");
        assert_eq!(
            child_env(&run("grok", false).unwrap(), "GROK_XAI_API_BASE_URL"),
            Some(Some("http://127.0.0.1:9090/xai/v1".into()))
        );
        assert!(printed("grok").contains(&"export GROK_XAI_API_BASE_URL='http://127.0.0.1:9090/xai/v1'".to_string()));
    }

    #[test]
    fn grok_config_errors_name_the_position_not_the_text() {
        let env = AgentEnv::new("grok-config-error");
        env.write("config.toml", "[auth]\napi_key = \"xai-SECRET-VALUE\n");
        let err = run("grok", false).unwrap_err().to_string();
        assert!(!err.contains("SECRET"), "{err}");
        assert!(err.contains(&env.dir.join("config.toml").display().to_string()), "{err}");
        assert!(err.contains("line 2"), "{err}");
    }

    #[test]
    fn unwrap_prints_unset() {
        unwrap("claude").unwrap();
    }

    #[test]
    fn shell_quote_wraps_values_in_single_quotes() {
        assert_eq!(shell_quote("simple"), "'simple'");
        assert_eq!(shell_quote("with space"), "'with space'");
        assert_eq!(shell_quote("a'b"), "'a'\\''b'");
        assert_eq!(shell_quote("it's a $HOME (test)"), "'it'\\''s a $HOME (test)'");
        assert_eq!(shell_quote(""), "''");
        // The exported line form is valid POSIX shell for every value.
        assert_eq!(
            format!("export HEADROOM_PROJECT={}", shell_quote("my project")),
            "export HEADROOM_PROJECT='my project'"
        );
        assert_eq!(
            format!("export HEADROOM_PROJECT={}", shell_quote("a'b")),
            "export HEADROOM_PROJECT='a'\\''b'"
        );
        for value in ["simple", "with space", "a'b", "$HOME; rm -rf /"] {
            let quoted = shell_quote(value);
            assert!(quoted.starts_with('\'') && quoted.ends_with('\''), "{value:?} -> {quoted}");
            // Round-trip sanity: the quoted form never embeds a bare quote
            // that would close the string early except via the '\'' splice.
            assert!(!quoted.starts_with("''"), "{value:?} -> {quoted}");
        }
    }

    #[test]
    fn env_generation_known_tools() {
        let claude = wrap_envs("claude", 8787, false);
        assert_eq!(
            claude[0],
            ("ANTHROPIC_BASE_URL".to_string(), "http://127.0.0.1:8787".to_string())
        );
        let codex = wrap_envs("codex", 8788, false);
        assert_eq!(
            codex[0],
            ("OPENAI_BASE_URL".to_string(), "http://127.0.0.1:8788/v1".to_string())
        );
        // Unknown tools fall back to the Anthropic base URL.
        let other = wrap_envs("some-unknown-tool", 1234, false);
        assert_eq!(
            other[0],
            ("ANTHROPIC_BASE_URL".to_string(), "http://127.0.0.1:1234".to_string())
        );
    }

    #[test]
    fn grok_refuses_config_endpoints_that_override_the_env() {
        let check = |config: &str, has_key: bool| {
            let mut envs = wrap_envs("grok", 9090, false);
            if !has_key {
                envs.retain(|(key, _)| key != "GROK_XAI_API_BASE_URL");
            }
            check_grok_config(&envs, std::path::Path::new("config.toml"), config)
        };
        for config in [
            "[endpoints]\ncli_chat_proxy_base_url = \"https://x\"\n",
            "endpoints.cli_chat_proxy_base_url = \"https://x\"\n",
            "endpoints = { cli_chat_proxy_base_url = \"https://x\" }\n",
            "[ endpoints ] # custom\ncli_chat_proxy_base_url = \"https://x\"\n",
        ] {
            assert!(check(config, false).is_err(), "{config}");
        }
        let xai = "[endpoints]\nxai_api_base_url = \"https://x\"\n";
        assert!(check(xai, true).is_err());
        assert!(check(xai, false).is_ok());
        assert!(check("# [endpoints]\n# cli_chat_proxy_base_url = \"https://x\"\n", false).is_ok());
        assert!(check("[ui]\ntheme = \"dark\"\n", true).is_ok());
        assert!(check("not = = toml", false).is_err());
    }

    #[test]
    fn agy_selects_openai_without_exporting_credentials() {
        let envs = wrap_envs("agy", 9090, false);
        assert!(envs.contains(&("AGY_LLM_GATEWAY_URL".into(), "http://127.0.0.1:9090/v1".into())));
        assert!(envs.contains(&("AGY_LLM_GATEWAY_WIRE_PROTOCOL".into(), "openai".into())));
        assert!(!envs.iter().any(|(key, _)| key.contains("KEY")));
        assert!(check_gateway(9090, Some("https://other.example/v1")).is_err());
        assert!(check_gateway(9090, Some("https://api.openai.com/v1/")).is_ok());
        assert!(check_gateway(9090, Some("http://127.0.0.1:9090/v1")).is_ok());
    }

    #[test]
    fn chatgpt_uses_http_provider_and_preserves_user_arguments() {
        let args = codex_args(9090, CodexAuth::ChatGpt, &["exec".into(), "hello".into()]);
        assert_eq!(&args[..3], &["-c", r#"model_provider="headroom""#, "-c"]);
        assert!(args[3].contains("http://127.0.0.1:9090/chatgpt"));
        assert!(args[3].contains("requires_openai_auth=true"));
        assert!(args[3].contains("supports_websockets=false"));
        assert_eq!(&args[4..], &["exec", "hello"]);
        assert!(wrap_with_auth("grok", 9090, &[], false, false, true).is_err());
        assert!(wrap_with_auth("codex", 9090, &[], true, false, true).is_err());
    }

    #[test]
    fn env_generation_respects_case_and_ports() {
        let envs = wrap_envs("CLAUDE", 99, false);
        assert!(envs.iter().any(|(k, v)| k == "ANTHROPIC_BASE_URL" && v == "http://127.0.0.1:99"));
    }

    #[test]
    fn env_generation_one_m_only_for_claude() {
        let claude = wrap_envs("claude", 8787, true);
        assert!(claude.iter().any(|(k, v)| k == "ANTHROPIC_BETAS" && v == CLAUDE_1M_BETA));
        let codex = wrap_envs("codex", 8787, true);
        assert!(!codex.iter().any(|(k, _)| k == "ANTHROPIC_BETAS"));
        let off = wrap_envs("claude", 8787, false);
        assert!(!off.iter().any(|(k, _)| k == "ANTHROPIC_BETAS"));
    }

    #[test]
    fn build_command_applies_envs_and_args() {
        let envs = vec![
            ("ANTHROPIC_BASE_URL".to_string(), "http://127.0.0.1:8787".to_string()),
            ("HEADROOM_PROJECT".to_string(), "headroom".to_string()),
        ];
        let cmd = build_command("/bin/echo", &["--flag".to_string(), "x".to_string()], &envs);
        assert_eq!(cmd.get_program(), "/bin/echo");
        let got_args: Vec<String> =
            cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(got_args, vec!["--flag", "x"]);
        let got_envs: Vec<(String, Option<String>)> = cmd
            .get_envs()
            .map(|(k, v)| (k.to_string_lossy().into_owned(), v.map(|v| v.to_string_lossy().into_owned())))
            .collect();
        for (k, v) in &envs {
            assert!(
                got_envs.iter().any(|(gk, gv)| gk == k && gv.as_deref() == Some(v.as_str())),
                "missing env {k}={v} in {got_envs:?}"
            );
        }
        assert_eq!(got_envs.len(), envs.len());
    }

    #[test]
    fn which_skips_non_executable_files_on_unix() {
        let dir = temp_dir("which");
        let plain = dir.join("headroom-which-test-tool");
        let executable = dir.join("headroom-which-test-tool.sh");
        std::fs::write(&plain, "#!/bin/sh\n").unwrap();
        std::fs::write(&executable, "#!/bin/sh\n").unwrap();
        exec_bit(&plain, false);
        exec_bit(&executable, true);

        // A non-executable match in the first dir is skipped.
        assert_eq!(which_in([&dir], "headroom-which-test-tool"), None);
        assert_eq!(
            which_in([&dir], "headroom-which-test-tool.sh"),
            Some(executable.display().to_string())
        );

        // First executable wins across dirs.
        let dir2 = temp_dir("which2");
        let executable2 = dir2.join("headroom-which-test-tool");
        std::fs::write(&executable2, "#!/bin/sh\n").unwrap();
        exec_bit(&executable2, true);
        assert_eq!(
            which_in([&dir, &dir2], "headroom-which-test-tool"),
            Some(executable2.display().to_string())
        );
    }

    #[test]
    fn which_finds_first_executable() {
        let dir = temp_dir("which_first");
        let exe = dir.join("headroom-which-first-tool");
        std::fs::write(&exe, "#!/bin/sh\n").unwrap();
        exec_bit(&exe, true);
        assert_eq!(
            which_in([&dir], "headroom-which-first-tool"),
            Some(exe.display().to_string())
        );
        assert_eq!(which_in([&dir], "definitely-not-a-tool-xyz"), None);
    }
}
