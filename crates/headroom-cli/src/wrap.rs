//! wrap / unwrap — launch a CLI tool through the proxy.
//!
//! `headroom wrap claude` execs the tool with ANTHROPIC_BASE_URL /
//! OPENAI_BASE_URL pointed at the proxy. `unwrap` prints the unset lines.

use anyhow::Result;

/// Tools whose API base env vars we know.
const KNOWN_TOOLS: &[(&str, &str, &str)] = &[
    ("claude", "ANTHROPIC_BASE_URL", "http://127.0.0.1:{port}"),
    ("codex", "OPENAI_BASE_URL", "http://127.0.0.1:{port}/v1"),
];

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
    let mut envs: Vec<(String, String)> = match KNOWN_TOOLS.iter().find(|(n, _, _)| *n == tool_l) {
        Some((_, key, template)) => {
            vec![(key.to_string(), template.replace("{port}", &port.to_string()))]
        }
        None => vec![(
            "ANTHROPIC_BASE_URL".to_string(),
            format!("http://127.0.0.1:{port}"),
        )],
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

/// Print (or exec) the wrapped environment for a tool.
pub fn wrap(tool: &str, port: u16, args: &[String], print_env: bool, one_m: bool) -> Result<()> {
    let envs = wrap_envs(tool, port, one_m);
    if print_env {
        for (k, v) in &envs {
            println!("export {k}={}", shell_quote(v));
        }
        return Ok(());
    }
    let program = which_or_fail(tool)?;
    let mut cmd = build_command(&program, args, &envs);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let err = cmd.exec();
        Err(anyhow::anyhow!("exec {program} failed: {err}"))
    }
    #[cfg(not(unix))]
    {
        let status = cmd.status()?;
        std::process::exit(status.code().unwrap_or(1));
    }
}

/// Remove proxy env overrides (prints the unset lines).
pub fn unwrap(_tool: &str) -> Result<()> {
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
