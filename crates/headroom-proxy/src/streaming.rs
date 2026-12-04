//! SSE usage extraction (read-only: responses still stream through
//! untouched; this only observes tokens for the savings ledger).

/// Accumulated usage from a streamed response.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SseUsage {
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cache_read_input_tokens: i64,
    pub cache_creation_input_tokens: i64,
}

/// Incremental SSE accumulator. Feed raw chunks; events may split across
/// chunk boundaries (a trailing partial line is buffered).
#[derive(Debug, Default)]
pub struct SseAccumulator {
    pending: String,
    usage: SseUsage,
    started: bool,
}

impl SseAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one raw chunk of the stream.
    pub fn feed(&mut self, chunk: &str) {
        let mut chunk = chunk;
        if !self.started {
            self.started = true;
            chunk = chunk.strip_prefix('\u{feff}').unwrap_or(chunk);
        }
        self.pending.push_str(chunk);
        let pending = std::mem::take(&mut self.pending);
        let mut lines: Vec<&str> = pending.split('\n').collect();
        let trailing = lines.pop().unwrap_or("").to_string();
        self.pending = trailing;
        for line in lines {
            self.parse_line(line);
        }
    }

    fn parse_line(&mut self, line: &str) {
        let line = line.strip_suffix('\r').unwrap_or(line);
        // RFC 6202 permits zero or one spaces after `data:`. Strip at most one;
        // compact `data:{...}` frames are valid and must not be dropped (#4306).
        let Some(data) = line
            .strip_prefix("data:")
            .map(|rest| rest.strip_prefix(' ').unwrap_or(rest))
        else {
            return;
        };
        if data.trim() == "[DONE]" {
            return;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(data) else {
            return;
        };
        // Anthropic: message_start carries usage.input_tokens (+cache).
        if v["type"] == "message_start" {
            let u = &v["message"]["usage"];
            self.observe_anthropic_usage(u);
        }
        // Anthropic: message_delta carries usage.output_tokens (cumulative).
        if v["type"] == "message_delta" {
            if let Some(n) = v["usage"]["output_tokens"].as_i64() {
                self.usage.output_tokens = self.usage.output_tokens.max(n);
            }
            // Some providers include a cumulative cache/input snapshot here too.
            self.observe_anthropic_usage(&v["usage"]);
        }
        // OpenAI Responses API terminal events (#4695).
        if v["type"] == "response.completed" || v["type"] == "response.done" {
            let u = &v["response"]["usage"];
            if let Some(n) = u["input_tokens"].as_i64() {
                self.usage.input_tokens = self.usage.input_tokens.max(n);
            }
            if let Some(n) = u["output_tokens"].as_i64() {
                self.usage.output_tokens = self.usage.output_tokens.max(n);
            }
            if let Some(n) = u["input_tokens_details"]["cached_tokens"].as_i64() {
                self.usage.cache_read_input_tokens = self.usage.cache_read_input_tokens.max(n);
            }
        }
        // OpenAI chat chunk with stream_options.include_usage.
        if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
            if let Some(n) = u["prompt_tokens"].as_i64() {
                self.usage.input_tokens = self.usage.input_tokens.max(n);
            }
            if let Some(n) = u["completion_tokens"].as_i64() {
                self.usage.output_tokens = self.usage.output_tokens.max(n);
            }
            if let Some(n) = u["prompt_tokens_details"]["cached_tokens"].as_i64() {
                self.usage.cache_read_input_tokens = self.usage.cache_read_input_tokens.max(n);
            }
        }
    }

    fn observe_anthropic_usage(&mut self, u: &serde_json::Value) {
        if let Some(n) = u["input_tokens"].as_i64() {
            self.usage.input_tokens = self.usage.input_tokens.max(n);
        }
        if let Some(n) = u["cache_read_input_tokens"].as_i64() {
            self.usage.cache_read_input_tokens = self.usage.cache_read_input_tokens.max(n);
        }
        if let Some(n) = u["cache_creation_input_tokens"].as_i64() {
            self.usage.cache_creation_input_tokens = self.usage.cache_creation_input_tokens.max(n);
        }
    }

    /// Finish and return the accumulated usage.
    pub fn finish(mut self) -> SseUsage {
        if !self.pending.is_empty() {
            let last = std::mem::take(&mut self.pending);
            self.parse_line(&last);
        }
        self.usage
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ANTHROPIC_STREAM: &str = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":120,\"cache_read_input_tokens\":80,\"cache_creation_input_tokens\":11}}}\n\nevent: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":42}}\n\ndata: [DONE]\n\n";

    #[test]
    fn anthropic_stream_usage() {
        let mut acc = SseAccumulator::new();
        acc.feed(ANTHROPIC_STREAM);
        let u = acc.finish();
        assert_eq!(u.input_tokens, 120);
        assert_eq!(u.cache_read_input_tokens, 80);
        assert_eq!(u.cache_creation_input_tokens, 11);
        assert_eq!(u.output_tokens, 42);
    }

    #[test]
    fn openai_stream_usage() {
        let stream = "data: {\"id\":\"1\",\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":7,\"prompt_tokens_details\":{\"cached_tokens\":30}}}\n\ndata: [DONE]\n\n";
        let mut acc = SseAccumulator::new();
        acc.feed(stream);
        let u = acc.finish();
        assert_eq!(u.input_tokens, 50);
        assert_eq!(u.output_tokens, 7);
        assert_eq!(u.cache_read_input_tokens, 30);
    }

    #[test]
    fn compact_data_frames_are_not_dropped() {
        let mut acc = SseAccumulator::new();
        acc.feed("data:{\"type\":\"message_delta\",\"usage\":{\"output_tokens\":9}}\n");
        assert_eq!(acc.finish().output_tokens, 9);
    }

    #[test]
    fn only_one_space_after_data_is_stripped() {
        let mut acc = SseAccumulator::new();
        acc.feed("data:  {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":3}}\n");
        // Two spaces means the JSON payload starts with a space, which is still
        // valid JSON; the parser accepts it. This test primarily locks that the
        // frame reaches the JSON parser rather than being discarded.
        assert_eq!(acc.finish().output_tokens, 3);
    }

    #[test]
    fn openai_responses_completed_usage() {
        let stream = "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":91,\"output_tokens\":13,\"input_tokens_details\":{\"cached_tokens\":44}}}}\n\n";
        let mut acc = SseAccumulator::new();
        acc.feed(stream);
        let u = acc.finish();
        assert_eq!(u.input_tokens, 91);
        assert_eq!(u.output_tokens, 13);
        assert_eq!(u.cache_read_input_tokens, 44);
    }

    #[test]
    fn openai_responses_done_usage() {
        let stream = "data:{\"type\":\"response.done\",\"response\":{\"usage\":{\"input_tokens\":12,\"output_tokens\":2,\"input_tokens_details\":{\"cached_tokens\":1}}}}\n\n";
        let mut acc = SseAccumulator::new();
        acc.feed(stream);
        assert_eq!(acc.finish().input_tokens, 12);
    }

    #[test]
    fn leading_utf8_bom_is_ignored() {
        let mut acc = SseAccumulator::new();
        acc.feed("\u{feff}data:{\"type\":\"message_delta\",\"usage\":{\"output_tokens\":5}}\n");
        assert_eq!(acc.finish().output_tokens, 5);
    }

    #[test]
    fn event_split_across_chunks() {
        let mut acc = SseAccumulator::new();
        acc.feed("data: {\"type\":\"message_de");
        acc.feed("lta\",\"usage\":{\"output_tokens\":9}}\n");
        assert_eq!(acc.finish().output_tokens, 9);
    }
}
