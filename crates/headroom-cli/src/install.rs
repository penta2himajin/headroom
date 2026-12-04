//! install / deploy / init — durable integration file generation.
//!
//! Writes systemd user units, hook configs, and MCP registrations. This
//! module only WRITES files; starting/stopping services is left to the user
//! (the exact systemctl commands are printed at the end).

use anyhow::Result;

/// Resolve the Claude settings directory.
///
/// Honors `CLAUDE_CONFIG_DIR` when set (falling back to `~/.claude`) so
/// users with relocated Claude config roots keep working.
fn claude_config_dir() -> Result<std::path::PathBuf> {
    if let Ok(dir) = std::env::var("CLAUDE_CONFIG_DIR") {
        if !dir.trim().is_empty() {
            return Ok(std::path::PathBuf::from(dir));
        }
    }
    let home = std::env::var("HOME")?;
    Ok(std::path::Path::new(&home).join(".claude"))
}

/// The path of the Claude settings file (unit-tested).
fn claude_settings_path() -> Result<std::path::PathBuf> {
    Ok(claude_config_dir()?.join("settings.json"))
}

/// Render the systemd user unit contents (pure; unit-tested).
///
/// The executable path and the `--host` argument are double-quoted
/// (systemd ExecStart quoting) so paths with spaces stay intact, and each
/// `--env KEY=VALUE` becomes a double-quoted, escaped `Environment=` line.
/// Malformed env pairs or an unsafe host are rejected before any unit text
/// is produced.
fn unit_contents(bin: &str, host: &str, port: u16, profile: &str, env: &[String]) -> Result<String> {
    validate_unit_host(host)?;
    let mut env_lines = String::new();
    for kv in env {
        let (key, value) = parse_env_pair(kv)?;
        env_lines.push_str(&format!(
            "Environment=\"{}={}\"\n",
            escape_systemd_double_quoted(&key),
            escape_systemd_double_quoted(&value)
        ));
    }
    Ok(format!(
        "[Unit]\nDescription=Headroom proxy ({profile})\nAfter=network-online.target\n\n[Service]\nType=simple\n{env_lines}ExecStart=\"{bin}\" proxy --host \"{host}\" --port {port}\nRestart=on-failure\nRestartSec=5\n\n[Install]\nWantedBy=default.target\n"
    ))
}

/// Validate the `--host` value written into the unit. systemd splits
/// ExecStart on whitespace, so a host containing whitespace, quotes,
/// backslashes, or control characters would break (or alter) the command
/// line; reject those instead of writing a broken unit.
fn validate_unit_host(host: &str) -> Result<()> {
    if host.is_empty() {
        anyhow::bail!("--host must not be empty");
    }
    if host
        .chars()
        .any(|c| c.is_whitespace() || c.is_control() || c == '"' || c == '\\')
    {
        anyhow::bail!(
            "invalid --host {host:?}: whitespace, quotes, backslashes, and control characters are not allowed in the systemd unit"
        );
    }
    Ok(())
}

/// Escape a fragment for a systemd double-quoted value: `\` -> `\\`,
/// `"` -> `\"`, and `%` -> `%%` (systemd specifier escaping so env values
/// containing `%` survive unit loading verbatim).
fn escape_systemd_double_quoted(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '%' => out.push_str("%%"),
            _ => out.push(c),
        }
    }
    out
}

/// Write a systemd user unit for the proxy (never started automatically).
pub fn write_unit(port: u16, host: &str, profile: &str, env: &[String]) -> Result<std::path::PathBuf> {
    let dir = std::env::var("HOME")
        .ok()
        .map(|h| std::path::Path::new(&h).join(".config/systemd/user"))
        .ok_or_else(|| anyhow::anyhow!("HOME not set"))?;
    std::fs::create_dir_all(&dir)?;
    let bin = std::env::current_exe()?.display().to_string();
    let unit = unit_contents(&bin, host, port, profile, env)?;
    let path = dir.join(format!("headroom-proxy-{profile}.service"));
    std::fs::write(&path, unit)?;
    Ok(path)
}

/// Validate a `KEY=VALUE` pair for the systemd `Environment=` line.
/// Newlines, carriage returns, and NUL bytes are rejected in both halves
/// (a value like `KEY=1\nRestart=always` would otherwise inject an
/// arbitrary extra directive into the unit).
fn parse_env_pair(pair: &str) -> Result<(String, String)> {
    let (key, value) = pair.split_once('=').ok_or_else(|| {
        anyhow::anyhow!("invalid --env {pair:?}: expected KEY=VALUE")
    })?;
    if key.trim().is_empty() {
        anyhow::bail!("invalid --env {pair:?}: key must be non-empty");
    }
    for (part, half) in [(key, "key"), (value, "value")] {
        if part.contains('\n') || part.contains('\r') || part.contains('\0') {
            anyhow::bail!(
                "invalid --env {pair:?}: {half} must not contain newline, carriage return, or NUL characters"
            );
        }
    }
    Ok((key.trim().to_string(), value.to_string()))
}

/// Remove a written unit file. Returns whether it existed.
pub fn remove_unit(profile: &str) -> Result<bool> {
    let path = std::env::var("HOME").ok().map(|h| {
        std::path::Path::new(&h).join(format!(".config/systemd/user/headroom-proxy-{profile}.service"))
    });
    let Some(path) = path else {
        return Ok(false);
    };
    if path.exists() {
        std::fs::remove_file(&path)?;
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Unit status (file existence + how-to-start hint).
pub fn status(profile: &str) -> String {
    let path = std::env::var("HOME").ok().map(|h| {
        std::path::Path::new(&h).join(format!(".config/systemd/user/headroom-proxy-{profile}.service"))
    });
    match path {
        Some(p) if p.exists() => format!(
            "installed: {}\nstart: systemctl --user start headroom-proxy-{profile}\nreload after changes: systemctl --user daemon-reload",
            p.display()
        ),
        _ => format!("not installed (run: headroom install apply --profile {profile})"),
    }
}

/// init: merge proxy env into a client config file (additive; existing
/// values win). Returns the touched path (or a manual-step note).
pub fn init_client(client: &str, port: u16) -> Result<String> {
    match client {
        "claude" => {
            let path = claude_settings_path()?;
            init_claude_at(&path, port)
        }
        "codex" => {
            let home = std::env::var("HOME")?;
            let path = std::path::Path::new(&home).join(".codex/config.toml");
            Ok(format!(
                "manual step: add OPENAI_BASE_URL = 'http://127.0.0.1:{port}/v1' to {}",
                path.display()
            ))
        }
        other => Err(anyhow::anyhow!("unknown client: {other}")),
    }
}

/// Merge the proxy env into the Claude settings file at `path`.
///
/// - Absent or empty file: initialize with a clean object.
/// - Existing file must parse as a JSON object; a malformed or non-object
///   file is a hard error naming the file and the parse failure, and the
///   file is left untouched (never silently replaced with `{}`).
fn init_claude_at(path: &std::path::Path, port: u16) -> Result<String> {
    let raw = std::fs::read_to_string(path).unwrap_or_default();
    let mut v: serde_json::Value = if raw.trim().is_empty() {
        serde_json::json!({})
    } else {
        serde_json::from_str(&raw).map_err(|e| {
            anyhow::anyhow!(
                "refusing to touch {}: not valid JSON ({e}); fix or remove the file and re-run `headroom init claude`",
                path.display()
            )
        })?
    };
    let Some(obj) = v.as_object_mut() else {
        anyhow::bail!(
            "refusing to touch {}: expected a JSON object, found {}; fix or remove the file and re-run `headroom init claude`",
            path.display(),
            type_name(&v)
        );
    };
    let env = obj.entry("env").or_insert_with(|| serde_json::json!({}));
    let Some(envobj) = env.as_object_mut() else {
        anyhow::bail!(
            "refusing to touch {}: the \"env\" key must be a JSON object, found {}",
            path.display(),
            type_name(env)
        );
    };
    envobj
        .entry("ANTHROPIC_BASE_URL")
        .or_insert_with(|| serde_json::json!(format!("http://127.0.0.1:{port}")));
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, serde_json::to_string_pretty(&v)? + "\n")?;
    Ok(path.display().to_string())
}

/// Human name of a JSON value's type (error messages).
fn type_name(v: &serde_json::Value) -> &'static str {
    match v {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "a boolean",
        serde_json::Value::Number(_) => "a number",
        serde_json::Value::String(_) => "a string",
        serde_json::Value::Array(_) => "an array",
        serde_json::Value::Object(_) => "an object",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("headroom-install-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn status_reports_missing_unit() {
        let s = status("nonexistent-test-profile");
        assert!(s.contains("not installed"));
    }

    #[test]
    fn unit_contents_quote_executable_and_render_env() {
        let unit = unit_contents(
            "/opt/head room/headroom",
            "127.0.0.1",
            8787,
            "default",
            &["HEADROOM_MODE=token".to_string()],
        )
        .unwrap();
        assert!(unit.contains("ExecStart=\"/opt/head room/headroom\" proxy --host \"127.0.0.1\" --port 8787\n"));
        assert!(unit.contains("Environment=\"HEADROOM_MODE=token\"\n"));
        assert!(unit.contains("Description=Headroom proxy (default)"));
        let unit6 = unit_contents("/bin/headroom", "::1", 8788, "v6", &[]).unwrap();
        assert!(unit6.contains("ExecStart=\"/bin/headroom\" proxy --host \"::1\" --port 8788\n"));
    }

    #[test]
    fn env_values_with_spaces_quotes_and_percent_are_escaped() {
        let unit = unit_contents(
            "/bin/headroom",
            "127.0.0.1",
            8787,
            "default",
            &[
                "HEADROOM_NOTE=hello world".to_string(),
                "HEADROOM_QUOTE=say \"hi\"".to_string(),
                "HEADROOM_PCT=100% done".to_string(),
                "HEADROOM_BACK=a\\b".to_string(),
            ],
        )
        .unwrap();
        assert!(unit.contains("Environment=\"HEADROOM_NOTE=hello world\"\n"));
        assert!(unit.contains("Environment=\"HEADROOM_QUOTE=say \\\"hi\\\"\"\n"));
        assert!(unit.contains("Environment=\"HEADROOM_PCT=100%% done\"\n"));
        assert!(unit.contains("Environment=\"HEADROOM_BACK=a\\\\b\"\n"));
        // No unquoted (injectable) Environment= lines remain.
        assert!(!unit.contains("\nEnvironment=HEADROOM"));
    }

    #[test]
    fn env_pair_newline_injection_is_rejected() {
        for pair in [
            "HEADROOM_MODE=token\nRestart=always",
            "HEADROOM_MODE=token\rRestart=always",
            "HEADROOM_MODE=to\u{0}ken",
            "BAD\nKEY=value",
        ] {
            let err = parse_env_pair(pair).unwrap_err();
            assert!(
                err.to_string().contains("must not contain newline"),
                "accepted {pair:?}: {err}"
            );
        }
        // The same rejection applies to the rendered unit.
        let err = unit_contents(
            "/bin/headroom",
            "127.0.0.1",
            8787,
            "default",
            &["HEADROOM_MODE=token\nRestart=always".to_string()],
        )
        .unwrap_err();
        assert!(err.to_string().contains("must not contain newline"), "{err}");
    }

    #[test]
    fn unit_host_with_whitespace_or_control_chars_is_rejected() {
        for host in ["127.0.0.1 x", "local host", "127.0.0.1\n", "127.0.0.1\u{0}", "127.0.0.1\"--evil", "127.0.0.1\\", ""] {
            assert!(
                unit_contents("/bin/headroom", host, 8787, "default", &[]).is_err(),
                "accepted host {host:?}"
            );
        }
        // Clean hosts still render.
        unit_contents("/bin/headroom", "127.0.0.1", 8787, "default", &[]).unwrap();
        unit_contents("/bin/headroom", "::1", 8787, "default", &[]).unwrap();
        unit_contents("/bin/headroom", "localhost", 8787, "default", &[]).unwrap();
    }

    #[test]
    fn env_pairs_parse_and_validate() {
        assert_eq!(parse_env_pair("KEY=value").unwrap(), ("KEY".to_string(), "value".to_string()));
        assert_eq!(parse_env_pair("K=a=b").unwrap().1, "a=b");
        assert!(parse_env_pair("no-equals").is_err());
        assert!(parse_env_pair("=value").is_err());
        assert!(parse_env_pair("   =value").is_err());
    }

    #[test]
    fn init_claude_merges_preserving_unrelated_keys() {
        let dir = temp_dir("merge");
        let path = dir.join("settings.json");
        std::fs::write(
            &path,
            r#"{"env":{"ANTHROPIC_BASE_URL":"https://custom.example","CUSTOM":"keep"},"other":123,"nested":{"a":[1]}}"#,
        )
        .unwrap();
        init_claude_at(&path, 8787).unwrap();
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        // Existing values win; unrelated keys are preserved.
        assert_eq!(v["env"]["ANTHROPIC_BASE_URL"], "https://custom.example");
        assert_eq!(v["env"]["CUSTOM"], "keep");
        assert_eq!(v["other"], 123);
        assert_eq!(v["nested"]["a"][0], 1);

        // A fresh file gets the proxy URL inserted.
        let fresh = dir.join("fresh.json");
        init_claude_at(&fresh, 9999).unwrap();
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&fresh).unwrap()).unwrap();
        assert_eq!(v["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:9999");
    }

    #[test]
    fn init_claude_empty_or_absent_file_initializes_cleanly() {
        let dir = temp_dir("empty");
        let empty = dir.join("empty.json");
        std::fs::write(&empty, "").unwrap();
        init_claude_at(&empty, 8787).unwrap();
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&empty).unwrap()).unwrap();
        assert_eq!(v["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8787");

        let absent = dir.join("absent.json");
        init_claude_at(&absent, 8787).unwrap();
        assert!(absent.exists());
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&absent).unwrap()).unwrap();
        assert_eq!(v["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8787");
    }

    #[test]
    fn init_claude_malformed_json_fails_without_touching_file() {
        let dir = temp_dir("malformed");
        let path = dir.join("settings.json");
        let garbage = "{not json at all";
        std::fs::write(&path, garbage).unwrap();
        let err = init_claude_at(&path, 8787).unwrap_err();
        assert!(err.to_string().contains(path.display().to_string().as_str()), "error names the file: {err}");
        // File is untouched.
        assert_eq!(std::fs::read_to_string(&path).unwrap(), garbage);
    }

    #[test]
    fn init_claude_non_object_json_fails_without_touching_file() {
        let dir = temp_dir("nonobject");
        for (name, content) in [("array", "[1,2]"), ("string", "\"hello\""), ("num", "42")] {
            let path = dir.join(format!("{name}.json"));
            std::fs::write(&path, content).unwrap();
            let err = init_claude_at(&path, 8787).unwrap_err();
            assert!(err.to_string().contains("refusing to touch"), "{name}: {err}");
            assert_eq!(std::fs::read_to_string(&path).unwrap(), content);
        }
    }

    #[test]
    fn init_claude_env_key_must_be_object() {
        let dir = temp_dir("envnotobj");
        let path = dir.join("settings.json");
        std::fs::write(&path, r#"{"env":"not-an-object"}"#).unwrap();
        let err = init_claude_at(&path, 8787).unwrap_err();
        assert!(err.to_string().contains("\"env\" key must be a JSON object"), "{err}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), r#"{"env":"not-an-object"}"#);
    }

    #[test]
    fn claude_settings_path_honors_claude_config_dir() {
        // Default: HOME/.claude/settings.json.
        let default = claude_settings_path().unwrap();
        assert!(default.ends_with(".claude/settings.json") || default.ends_with(".claude\\settings.json"));

        // Override: CLAUDE_CONFIG_DIR wins.
        std::env::set_var("CLAUDE_CONFIG_DIR", "/tmp/custom-claude-config");
        let custom = claude_settings_path().unwrap();
        assert_eq!(custom, std::path::Path::new("/tmp/custom-claude-config/settings.json"));
        std::env::remove_var("CLAUDE_CONFIG_DIR");

        // Blank override falls back to HOME.
        std::env::set_var("CLAUDE_CONFIG_DIR", "  ");
        let blank = claude_settings_path().unwrap();
        assert!(blank.ends_with("settings.json"));
        assert!(!blank.starts_with("  "));
        std::env::remove_var("CLAUDE_CONFIG_DIR");
    }
}
