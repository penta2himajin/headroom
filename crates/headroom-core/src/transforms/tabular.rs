//! Tabular text detection and row elision for CSV, TSV and markdown tables.
//!
//! `is_tabular` recognizes a table when every non-blank line carries the
//! same delimiter count of 2 or more (on at least 3 lines) or when a
//! markdown `|---|` separator row is present.
//! `TabularCompressor::compress` keeps the header row (and the markdown
//! separator) plus the first and last data rows within a row budget and
//! elides the middle with a `"... (N rows elided)"` line plus a CCR
//! retrieval marker keyed on the original content. Small tables pass
//! through unchanged (`None`).

use crate::ccr;

use super::join_lines;

/// Row budget used when a caller has no preference.
pub const DEFAULT_MAX_ROWS: usize = 30;

/// Delimiter candidates, tried in priority order.
const DELIMITERS: [u8; 3] = *b",\t|";

/// Result of a `TabularCompressor::compress` run.
#[derive(Debug, Clone, PartialEq)]
pub struct TabularResult {
    /// Compressed table: header, kept rows, elision note and CCR marker.
    pub compressed: String,
    /// Table lines in the input (header and markdown separator included).
    pub rows_total: usize,
    /// Table lines kept (header, markdown separator and kept data rows).
    pub rows_kept: usize,
}

/// Row elider for delimited and markdown tables.
#[derive(Debug, Clone, Default)]
pub struct TabularCompressor;

/// Returns `true` when `text` looks like a delimited table (every
/// non-blank line carries the same delimiter count of 2 or more, on at
/// least 3 lines) or a markdown table (a `|---|` separator row plus at
/// least two pipe rows).
pub fn is_tabular(text: &str) -> bool {
    let lines = nonempty_lines(text);
    if lines.len() < 3 {
        return false;
    }
    if DELIMITERS
        .iter()
        .any(|&delim| consistent_count(&lines, delim).is_some())
    {
        return true;
    }
    if is_fixed_width_table(&lines) {
        return true;
    }
    is_markdown_table(&lines)
}

/// Returns the detected field delimiter: `b','`, `b'\t'` or `b'|'`.
///
/// A markdown separator row forces `b'|'` even when the pipe counts are
/// ragged. Returns `None` when no delimiter is used consistently.
pub fn detect_delimiter(text: &str) -> Option<u8> {
    let lines = nonempty_lines(text);
    for &delim in &DELIMITERS {
        if consistent_count(&lines, delim).is_some() {
            return Some(delim);
        }
    }
    if lines.iter().any(|line| is_markdown_separator(line)) {
        return Some(b'|');
    }
    None
}

impl TabularCompressor {
    /// Keeps the header plus the first and last data rows within
    /// `max_rows` total table lines and elides the middle.
    ///
    /// The markdown `|---|` separator row (when present) is always kept.
    /// Returns `None` when the text is not tabular or when no data row
    /// would be dropped (fail-open passthrough).
    pub fn compress(&self, content: &str, max_rows: usize) -> Option<TabularResult> {
        if !is_tabular(content) {
            return None;
        }
        let lines: Vec<&str> = content.lines().collect();
        let header_len = match lines.iter().position(|line| is_markdown_separator(line)) {
            Some(sep_idx) => sep_idx + 1, // header row(s) plus the separator
            None => 1,
        };
        if has_duplicate_header(content) {
            return None;
        }
        let data = &lines[header_len..];
        let budget = max_rows.saturating_sub(header_len);
        if data.len() <= budget {
            return None;
        }
        let keep_first = budget / 2;
        let keep_last = budget - keep_first;
        let mut keep = vec![false; data.len()];
        for slot in keep.iter_mut().take(keep_first.min(data.len())) {
            *slot = true;
        }
        for slot in keep
            .iter_mut()
            .skip(data.len().saturating_sub(keep_last))
        {
            *slot = true;
        }
        let delimiter = detect_delimiter(content);
        let first_separator = lines.iter().position(|line| is_markdown_separator(line));
        for (i, line) in data.iter().enumerate() {
            if is_protected_data_row(line, delimiter, first_separator, header_len + i) {
                keep[i] = true;
            }
        }
        let dropped = keep.iter().filter(|kept| !**kept).count();
        if dropped == 0 {
            return None;
        }

        let mut out: Vec<String> = lines[..header_len]
            .iter()
            .map(|line| (*line).to_string())
            .collect();
        let mut elision_written = false;
        for (i, line) in data.iter().enumerate() {
            if keep[i] {
                out.push((*line).to_string());
            } else if !elision_written {
                out.push(format!("... ({dropped} rows elided)"));
                elision_written = true;
            }
        }

        let mut compressed = join_lines(&out, content);
        compressed.push_str(&ccr::elided_marker(
            dropped,
            "rows",
            &ccr::ccr_hash(content),
        ));

        Some(TabularResult {
            rows_total: lines.len(),
            rows_kept: header_len + keep.iter().filter(|kept| **kept).count(),
            compressed,
        })
    }
}

/// Split a fixed-width row on column boundaries derived from the header's
/// runs of two or more spaces. Values may themselves contain single spaces;
/// they are never split naively on every double-space inside the row.
pub fn split_fixed_width_row(header: &str, row: &str) -> Vec<String> {
    let mut starts = vec![0usize];
    let bytes = header.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b' ' {
            let start = i;
            while i < bytes.len() && bytes[i] == b' ' {
                i += 1;
            }
            if i - start >= 2 {
                starts.push(i);
            }
        } else {
            i += 1;
        }
    }
    if starts.len() == 1 {
        return vec![row.trim().to_string()];
    }
    let mut out = Vec::new();
    for idx in 0..starts.len() {
        let start = starts[idx];
        let end = starts.get(idx + 1).copied().unwrap_or(row.len()).min(row.len());
        out.push(row.get(start.min(end)..end).unwrap_or("").trim().to_string());
    }
    out
}

fn is_fixed_width_table(lines: &[&str]) -> bool {
    if lines.len() < 3 {
        return false;
    }
    let header = lines[0];
    let bytes = header.as_bytes();
    let mut gutters = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b' ' {
            let start = i;
            while i < bytes.len() && bytes[i] == b' ' {
                i += 1;
            }
            if i - start >= 2 {
                gutters += 1;
            }
        } else {
            i += 1;
        }
    }
    gutters >= 2
}

fn header_fields(content: &str) -> Vec<String> {
    let Some(header) = content.lines().find(|line| !line.trim().is_empty()) else {
        return Vec::new();
    };
    let trimmed = header.trim();
    if trimmed.starts_with('|') && trimmed.ends_with('|') {
        return trimmed
            .trim_matches('|')
            .split('|')
            .map(|field| field.trim().to_string())
            .collect();
    }
    match detect_delimiter(content) {
        Some(b',') => header.split(',').map(|f| f.trim().to_string()).collect(),
        Some(b'\t') => header.split('\t').map(|f| f.trim().to_string()).collect(),
        Some(b'|') => header.split('|').map(|f| f.trim().to_string()).collect(),
        _ => Vec::new(),
    }
}

fn has_duplicate_header(content: &str) -> bool {
    let fields = header_fields(content);
    let mut seen = std::collections::HashSet::new();
    fields.iter().any(|field| !seen.insert(field.to_string()))
}

fn is_protected_data_row(
    line: &str,
    delimiter: Option<u8>,
    first_separator: Option<usize>,
    absolute_index: usize,
) -> bool {
    if line.trim().is_empty() {
        return true;
    }
    if matches!(delimiter, Some(b',')) {
        let trimmed = line.trim();
        if !trimmed.is_empty() && trimmed.bytes().all(|b| b == b',') {
            return true;
        }
    }
    first_separator.is_some_and(|sep| absolute_index != sep && is_markdown_separator(line))
}

/// The non-blank lines of `text`.
fn nonempty_lines(text: &str) -> Vec<&str> {
    text.lines().filter(|line| !line.trim().is_empty()).collect()
}

/// The per-line count of `delim` when it is the same (>= 2) on every line.
fn consistent_count(lines: &[&str], delim: u8) -> Option<usize> {
    let mut count: Option<usize> = None;
    for line in lines {
        let current = line
            .as_bytes()
            .iter()
            .filter(|&&byte| byte == delim)
            .count();
        match count {
            None => count = Some(current),
            Some(previous) if previous == current => {}
            _ => return None,
        }
    }
    let count = count?;
    (count >= 2).then_some(count)
}

/// True for a markdown alignment row such as `| --- | :---: |`.
fn is_markdown_separator(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with('|')
        && trimmed.ends_with('|')
        && trimmed.contains('-')
        && trimmed
            .chars()
            .all(|c| c == '|' || c == '-' || c == ':' || c.is_whitespace())
}

/// True for a markdown table: a separator row plus at least two pipe rows.
fn is_markdown_table(lines: &[&str]) -> bool {
    lines.iter().any(|line| is_markdown_separator(line))
        && lines
            .iter()
            .filter(|line| {
                let trimmed = line.trim();
                trimmed.starts_with('|') && trimmed.ends_with('|')
            })
            .count()
            >= 3
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 3-column CSV with a header and `rows` data rows.
    fn csv_rows(rows: usize) -> String {
        let mut csv = String::from("id,name,value\n");
        for i in 0..rows {
            csv.push_str(&format!("{i},row{i},{i}00\n"));
        }
        csv
    }

    #[test]
    fn detects_csv_and_elides_middle_rows() {
        let content = csv_rows(40);
        assert!(is_tabular(&content));
        assert_eq!(detect_delimiter(&content), Some(b','));

        let result = TabularCompressor.compress(&content, 10).unwrap();
        assert_eq!(result.rows_total, 41);
        assert_eq!(result.rows_kept, 10);
        assert!(result.compressed.starts_with("id,name,value\n"));
        assert!(result.compressed.contains("\n0,row0,000\n"));
        assert!(result.compressed.contains("\n39,row39,3900"));
        assert!(!result.compressed.contains("\n20,row20,"));
        assert!(result.compressed.contains("... (31 rows elided)"));
        let hash = ccr::ccr_hash(&content);
        assert!(result.compressed.contains(&format!(
            "\n[31 rows elided. Retrieve original: hash={hash}]"
        )));
    }

    #[test]
    fn compresses_tsv() {
        let content = "a\tb\tc\n1\t2\t3\n4\t5\t6\n7\t8\t9\n10\t11\t12\n13\t14\t15\n16\t17\t18\n";
        assert!(is_tabular(content));
        assert_eq!(detect_delimiter(content), Some(b'\t'));

        let result = TabularCompressor.compress(content, 4).unwrap();
        assert_eq!(result.rows_total, 7);
        assert_eq!(result.rows_kept, 4);
        assert!(result.compressed.starts_with("a\tb\tc\n"));
        assert!(result
            .compressed
            .contains("\n1\t2\t3\n... (3 rows elided)\n13\t14\t15\n16\t17\t18"));
        assert!(result.compressed.contains("... (3 rows elided)"));
    }

    #[test]
    fn compresses_markdown_tables_keeping_separator() {
        let mut content = String::from("| id | name |\n|----|------|\n");
        for i in 0..12 {
            content.push_str(&format!("| {i} | item{i} |\n"));
        }
        assert!(is_tabular(&content));
        assert_eq!(detect_delimiter(&content), Some(b'|'));

        let result = TabularCompressor.compress(&content, 6).unwrap();
        assert_eq!(result.rows_total, 14);
        assert_eq!(result.rows_kept, 6);
        assert!(result.compressed.contains("|----|------|"));
        assert!(result.compressed.contains("... (8 rows elided)"));
        assert!(result.compressed.contains("| 11 | item11 |"));
    }

    #[test]
    fn duplicate_header_names_pass_through_verbatim() {
        let mut content = String::from("id,name,id\n");
        for i in 0..20 {
            content.push_str(&format!("{i},row{i},{i}\n"));
        }
        assert!(TabularCompressor.compress(&content, 8).is_none());
    }

    #[test]
    fn interior_blank_and_empty_csv_rows_survive_elision() {
        let mut content = String::from("id,name,value\n");
        for i in 0..20 {
            if i == 8 {
                content.push('\n');
            }
            if i == 9 {
                content.push_str(",,\n");
            }
            content.push_str(&format!("{i},row{i},{i}00\n"));
        }
        let result = TabularCompressor.compress(&content, 8).unwrap();
        let blank_pos = result.compressed.find("\n\n");
        assert!(blank_pos.is_some(), "interior blank row missing: {}", result.compressed);
        assert!(result.compressed.contains(",,"), "empty CSV record missing");
    }

    #[test]
    fn separator_like_markdown_data_rows_are_preserved() {
        let mut content = String::from("| id | marker |\n|---|---|\n");
        for i in 0..15 {
            if i == 7 {
                content.push_str("| --- | --- |\n");
            }
            content.push_str(&format!("| {i} | value{i} |\n"));
        }
        let result = TabularCompressor.compress(&content, 7).unwrap();
        assert!(result.compressed.contains("| --- | --- |"));
    }

    #[test]
    fn fixed_width_tables_use_header_column_boundaries() {
        let header = "NAME        STATUS       OWNER";
        let row = "api server  healthy      platform team";
        assert_eq!(
            split_fixed_width_row(header, row),
            vec!["api server", "healthy", "platform team"]
        );
        let content = format!(
            "{header}\n{}\n{}\n{}\n",
            row,
            "worker      degraded     infra team",
            "database    healthy      data team"
        );
        assert!(is_tabular(&content));
    }

    #[test]
    fn small_table_passes_through() {
        let content = "a,b,c\n1,2,3\n4,5,6\n";
        assert!(is_tabular(content));
        assert!(TabularCompressor.compress(content, DEFAULT_MAX_ROWS).is_none());
    }

    #[test]
    fn prose_is_not_tabular() {
        assert!(!is_tabular("hello world\nanother line\nmore text here"));
        assert!(!is_tabular("a,b,c\n1,2,3")); // too few lines
        assert!(!is_tabular("hello, world\nfoo, bar\nbaz, qux")); // single commas
        assert_eq!(detect_delimiter("hello, world\nfoo, bar\nbaz, qux"), None);
    }

    #[test]
    fn detect_delimiter_prefers_commas_then_tabs_then_pipes() {
        assert_eq!(detect_delimiter("a,b,c\n1,2,3\n4,5,6\n"), Some(b','));
        assert_eq!(detect_delimiter("a\tb\tc\n1\t2\t3\n4\t5\t6\n"), Some(b'\t'));
        assert_eq!(
            detect_delimiter("| a | b | c |\n| 1 | 2 | 3 |\n| 4 | 5 | 6 |\n"),
            Some(b'|')
        );
        assert_eq!(detect_delimiter("no delimiters\nin this text\nat all"), None);
    }
}
