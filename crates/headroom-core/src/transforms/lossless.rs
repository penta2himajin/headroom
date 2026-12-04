//! Lossless, format-native folds: byte-safe cleanup with no markers.
//!
//! Unlike the lossy transforms, these helpers never drop information that
//! cannot be reconstructed locally and never append CCR markers:
//!
//! * `fold_grep_heading` rewrites runs of `path:line:content` rows into
//!   one `path:` heading plus indented `"  line:content"` rows —
//!   reversible by concatenating the heading with each row.
//! * `strip_ansi` removes ANSI escape sequences.
//! * `collapse_log_runs` folds runs of 3+ repeated log lines into the
//!   first line plus `"[repeated N times]"` (trailing digits that differ
//!   between the lines are ignored when detecting the run).
//! * `minify_json` re-serializes JSON compactly when parsing succeeds and
//!   the compact form is strictly shorter; key order is preserved via the
//!   `preserve_order` serde_json feature.

use std::sync::LazyLock;

use regex::Regex;

use super::join_lines;

/// Folds runs of `path:line:content` rows for the same path into one
/// `"path:"` heading plus indented rows.
///
/// A row parses as grep output when it splits into a non-empty path, an
/// all-digit line number and the remaining content. Consecutive rows for
/// the same path (two or more) become a heading plus `"  line:content"`
/// rows; anything else passes through verbatim.
pub fn fold_grep_heading(text: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut group: Option<(String, Vec<String>)> = None;

    for line in text.lines() {
        match parse_grep_line(line) {
            Some((path, lineno, content)) => {
                let row = format!("{lineno}:{content}");
                let continues = matches!(&group, Some((current, _)) if *current == path);
                if continues {
                    if let Some((_, rows)) = group.as_mut() {
                        rows.push(row);
                    }
                } else {
                    flush_group(&mut out, group.take());
                    group = Some((path.to_string(), vec![row]));
                }
            }
            None => {
                flush_group(&mut out, group.take());
                out.push(line.to_string());
            }
        }
    }
    flush_group(&mut out, group.take());
    join_lines(&out, text)
}

/// Emits one folded group: a `"path:"` heading plus indented rows when the
/// group has two or more rows, the original lines otherwise.
fn flush_group(out: &mut Vec<String>, group: Option<(String, Vec<String>)>) {
    let Some((path, rows)) = group else {
        return;
    };
    if rows.len() >= 2 {
        out.push(format!("{path}:"));
        for row in rows {
            out.push(format!("  {row}"));
        }
    } else {
        for row in rows {
            out.push(format!("{path}:{row}"));
        }
    }
}

/// Timestamp shapes that can superficially split as `path:line:content`.
static TIMESTAMP_LINE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?x)^(?:",
        r"\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2}|",          // Go log
        r"\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}|",        // ISO-ish
        r"\d{2}/[A-Za-z]{3}/\d{4}:\d{2}:\d{2}:\d{2}|",      // nginx access
        r"[IWEF]\d{4}\s+\d{2}:\d{2}:\d{2}|",                // klog
        r"[IWEF],\s+\[\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}", // Ruby Logger
        r")"
    ))
    .expect("timestamp guard regex must compile")
});

/// Splits a `path:line:content` grep row; `None` for anything else.
///
/// The parser searches for a colon followed by an all-digit line number and
/// a second colon, rather than blindly taking the first colon. That keeps
/// Windows drive-letter paths (`C:\src\main.rs:10:text`) intact. Lines that
/// are really log timestamps or markup are rejected before this fold can
/// relabel them as grep output.
fn parse_grep_line(line: &str) -> Option<(&str, &str, &str)> {
    let trimmed = line.trim_start();
    if trimmed.is_empty()
        || trimmed.starts_with('<')
        || trimmed.starts_with("```")
        || TIMESTAMP_LINE_RE.is_match(trimmed)
    {
        return None;
    }

    let bytes = line.as_bytes();
    for first in memchr_positions(b':', bytes) {
        let second_start = first + 1;
        let Some(second_rel) = bytes[second_start..].iter().position(|&b| b == b':') else {
            break;
        };
        let second = second_start + second_rel;
        let path = &line[..first];
        let lineno = &line[second_start..second];
        let content = &line[second + 1..];
        if path.is_empty()
            || lineno.is_empty()
            || !lineno.bytes().all(|byte| byte.is_ascii_digit())
        {
            continue;
        }
        if looks_like_clock_split(path, lineno, content) {
            return None;
        }
        return Some((path, lineno, content));
    }
    None
}

fn memchr_positions(needle: u8, haystack: &[u8]) -> Vec<usize> {
    haystack
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| (b == needle).then_some(i))
        .collect()
}

/// `HH:MM:SS`-shaped accidental split: `path` ends in the hour, `lineno` is
/// the minute, and `content` begins with the seconds field.
fn looks_like_clock_split(path: &str, lineno: &str, content: &str) -> bool {
    if lineno.len() != 2 || lineno.parse::<u8>().unwrap_or(99) > 59 {
        return false;
    }
    let Some(hour_text) = path.chars().rev().take(2).collect::<Vec<_>>().into_iter().rev().collect::<String>().parse::<u8>().ok().map(|_| &path[path.len().saturating_sub(2)..]) else {
        return false;
    };
    if hour_text.parse::<u8>().unwrap_or(99) > 23 {
        return false;
    }
    let second: String = content.chars().take(2).collect();
    second.len() == 2
        && second.bytes().all(|b| b.is_ascii_digit())
        && second.parse::<u8>().unwrap_or(99) <= 59
        && content
            .chars()
            .nth(2)
            .is_none_or(|c| !c.is_ascii_digit())
}

/// Removes git `index <hex>..<hex>` bookkeeping lines from true unified
/// diffs. Non-diff text is returned byte-for-byte because this fold is
/// subtractive and has no local inverse.
pub fn strip_diff_index_lines(text: &str) -> String {
    if !looks_like_unified_diff(text) {
        return text.to_string();
    }
    let lines: Vec<String> = text
        .lines()
        .filter(|line| !is_diff_index_line(line))
        .map(str::to_string)
        .collect();
    join_lines(&lines, text)
}

fn looks_like_unified_diff(text: &str) -> bool {
    text.lines().any(|line| line.starts_with("diff --git "))
        || (text.lines().any(|line| line.starts_with("--- "))
            && text.lines().any(|line| line.starts_with("+++ ")))
}

fn is_diff_index_line(line: &str) -> bool {
    let Some(rest) = line.strip_prefix("index ") else {
        return false;
    };
    let Some((left, right)) = rest.split_once("..") else {
        return false;
    };
    let right_hex: String = right.chars().take_while(|c| c.is_ascii_hexdigit()).collect();
    !left.is_empty()
        && left.bytes().all(|b| b.is_ascii_hexdigit())
        && !right_hex.is_empty()
        && right.starts_with(&right_hex)
        && right[right_hex.len()..]
            .chars()
            .next()
            .is_none_or(|c| c.is_whitespace())
}

/// Removes ANSI escape sequences: CSI (`ESC [ params letter`), OSC
/// (`ESC ] ... BEL`) and charset selection (`ESC (B` and friends).
/// Malformed escapes are kept verbatim (fail-open).
pub fn strip_ansi(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == 0x1b {
            if i + 1 < bytes.len() && bytes[i + 1] == b'[' {
                // CSI: ESC [ <digits and semicolons> <final alpha byte>
                let mut j = i + 2;
                while j < bytes.len() && (bytes[j].is_ascii_digit() || bytes[j] == b';') {
                    j += 1;
                }
                if j < bytes.len() && bytes[j].is_ascii_alphabetic() {
                    i = j + 1;
                    continue;
                }
            } else if i + 1 < bytes.len() && bytes[i + 1] == b']' {
                // OSC: ESC ] ... BEL
                if let Some(bel) = bytes[i + 2..].iter().position(|&byte| byte == 0x07) {
                    i = i + 2 + bel + 1;
                    continue;
                }
            } else if i + 2 < bytes.len()
                && (bytes[i + 1] == b'(' || bytes[i + 1] == b')')
                && matches!(bytes[i + 2], b'0' | b'1' | b'2' | b'B')
            {
                // charset selection: ESC ( B, ESC ) 0, ...
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    // Only ASCII bytes were removed, so the remainder is still valid UTF-8.
    String::from_utf8(out).unwrap_or_else(|_| text.to_string())
}

/// Folds runs of 3+ consecutive repeated log lines into the first line plus
/// a `"[repeated N times]"` note (`N` is the total number of occurrences).
///
/// Lines compare equal after trimming trailing digits, so repeated lines
/// that differ only in a trailing counter collapse together. Blank lines
/// are never collapsed.
pub fn collapse_log_runs(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < lines.len() {
        let collapsible = !lines[i].trim().is_empty();
        let key = run_key(lines[i]);
        let mut run = 1usize;
        if collapsible {
            while i + run < lines.len() && run_key(lines[i + run]) == key {
                run += 1;
            }
        }
        if run >= 3 {
            out.push(lines[i].to_string());
            out.push(format!("[repeated {run} times]"));
        } else {
            for line in &lines[i..i + run] {
                out.push((*line).to_string());
            }
        }
        i += run;
    }
    join_lines(&out, text)
}

/// Run-comparison key: the line without its trailing digits.
fn run_key(line: &str) -> &str {
    line.trim_end()
        .trim_end_matches(|c: char| c.is_ascii_digit())
        .trim_end()
}

/// Compactly re-serializes JSON when it parses and the compact form is
/// strictly shorter; `None` otherwise (fail-open passthrough).
///
/// Key order is preserved: the workspace enables serde_json's
/// `preserve_order` feature.
pub fn minify_json(text: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(text).ok()?;
    let compact = serde_json::to_string(&value).ok()?;
    (compact.len() < text.len()).then_some(compact)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_grep_heading_groups_same_path() {
        let text = "src/main.rs:10:fn main() {}\nsrc/main.rs:12:    println!(\"hi\");\nsrc/lib.rs:1:pub mod x;\n";
        let out = fold_grep_heading(text);
        assert!(out.contains("src/main.rs:\n  10:fn main() {}\n  12:    println!(\"hi\");"));
        assert!(out.contains("src/lib.rs:1:pub mod x;"));
    }

    #[test]
    fn fold_grep_heading_is_reversible_by_concatenation() {
        let lines = [
            "src/a.rs:1:one".to_string(),
            "src/a.rs:2:two".to_string(),
            "src/b.rs:3:three".to_string(),
        ];
        let text = format!("{}\n", lines.join("\n"));
        let folded = fold_grep_heading(&text);

        let mut rebuilt: Vec<String> = Vec::new();
        let mut current_path: Option<String> = None;
        for line in folded.lines() {
            if let Some(row) = line.strip_prefix("  ") {
                let path = current_path.as_deref().expect("row follows a heading");
                rebuilt.push(format!("{path}:{row}"));
            } else if line.ends_with(':') && !line.contains(char::is_whitespace) {
                current_path = Some(line.trim_end_matches(':').to_string());
            } else {
                rebuilt.push(line.to_string());
            }
        }
        assert_eq!(rebuilt, lines);
    }

    #[test]
    fn fold_grep_heading_keeps_single_rows_and_prose() {
        let text = "just prose\nsrc/a.rs:1:only one row\nmore prose\n";
        assert_eq!(fold_grep_heading(text), text);
    }

    #[test]
    fn grep_fold_supports_windows_and_backslash_paths() {
        let text = "C:\\repo\\src\\main.rs:10:fn main() {}\nC:\\repo\\src\\main.rs:12:println!(\"hi\");\nsrc\\lib.rs:1:pub mod x;\nsrc\\lib.rs:2:pub mod y;\n";
        let out = fold_grep_heading(text);
        assert!(out.contains("C:\\repo\\src\\main.rs:\n  10:fn main() {}\n  12:println!(\"hi\");"));
        assert!(out.contains("src\\lib.rs:\n  1:pub mod x;\n  2:pub mod y;"));
    }

    #[test]
    fn grep_fold_rejects_timestamp_shapes() {
        let samples = [
            "2026/12/03 10:20:30 startup complete\n2026/12/03 10:20:31 ready\n",
            "2026-12-03T10:20:30 INFO startup\n2026-12-03T10:20:31 INFO ready\n",
            "I1203 10:20:30.123456 worker started\nI1203 10:20:31.123456 worker ready\n",
            "I, [2026-12-03 10:20:30] INFO -- startup\nI, [2026-12-03 10:20:31] INFO -- ready\n",
            "prefix 10:20:30 clock text\nprefix 10:20:31 clock text\n",
        ];
        for sample in samples {
            assert_eq!(fold_grep_heading(sample), sample, "timestamp folded: {sample:?}");
        }
    }

    #[test]
    fn grep_fold_rejects_markup_lines() {
        let text = "<div:10:content>\n<span:12:more>\n```rust\nsrc/a.rs:1:x\n```\n";
        assert_eq!(fold_grep_heading(text), text);
    }

    #[test]
    fn diff_index_lines_strip_only_from_real_diffs() {
        let diff = "diff --git a/x b/x\nindex 1111111..2222222 100644\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n";
        assert_eq!(
            strip_diff_index_lines(diff),
            "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"
        );
        let prose = "release notes\nindex 1111111..2222222 100644\nnot a diff\n";
        assert_eq!(strip_diff_index_lines(prose), prose);
    }

    #[test]
    fn strip_ansi_removes_csi_osc_and_charset_sequences() {
        assert_eq!(strip_ansi("\x1b[31mred\x1b[0m"), "red");
        assert_eq!(strip_ansi("a\x1b[1;32mgreen"), "agreen");
        assert_eq!(strip_ansi("\x1b]0;title\x07after"), "after");
        assert_eq!(strip_ansi("\x1b(Bplain"), "plain");
        assert_eq!(strip_ansi("no escapes here"), "no escapes here");
    }

    #[test]
    fn strip_ansi_keeps_malformed_escapes_verbatim() {
        assert_eq!(strip_ansi("\x1b[31"), "\x1b[31");
        assert_eq!(strip_ansi("\x1b"), "\x1b");
        assert_eq!(strip_ansi("\x1b]unterminated"), "\x1b]unterminated");
    }

    #[test]
    fn collapse_log_runs_folds_repeats() {
        let text = "GET /api 200\nGET /api 200\nGET /api 200\ndone\n";
        assert_eq!(collapse_log_runs(text), "GET /api 200\n[repeated 3 times]\ndone\n");
    }

    #[test]
    fn collapse_log_runs_folds_trailing_digit_variants() {
        let text = "req 200\nreq 201\nreq 202\nok\n";
        assert_eq!(collapse_log_runs(text), "req 200\n[repeated 3 times]\nok\n");
    }

    #[test]
    fn collapse_log_runs_keeps_pairs_and_blank_lines() {
        let text = "a\na\n\nb\nb\n";
        assert_eq!(collapse_log_runs(text), text);
    }

    #[test]
    fn minify_json_compacts_and_preserves_key_order() {
        let pretty = "{\n  \"b\": 1,\n  \"a\": [1, 2, 3]\n}\n";
        let out = minify_json(pretty).unwrap();
        assert_eq!(out, "{\"b\":1,\"a\":[1,2,3]}");

        let nested = "{\n  \"z\": {\"m\": 1, \"k\": 2},\n  \"a\": 3\n}";
        assert_eq!(minify_json(nested).unwrap(), "{\"z\":{\"m\":1,\"k\":2},\"a\":3}");
    }

    #[test]
    fn minify_json_rejects_non_shortening_or_invalid_input() {
        assert!(minify_json("{\"a\":1}").is_none()); // already compact
        assert!(minify_json("not json").is_none());
        assert!(minify_json("").is_none());
    }
}
