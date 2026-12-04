//! Opt-in cost-aware model routing (#1706/#2395).
//!
//! Disabled by default. Rules are ordered and fail closed to "no route" on
//! malformed input: a bad rule is skipped and never widened into a match.

use serde_json::Value;

#[derive(Debug, Clone, PartialEq)]
pub struct ModelRouteRule {
    pub match_model_prefix: Option<String>,
    pub max_input_tokens: Option<i64>,
    pub min_input_tokens: Option<i64>,
    pub require_no_tools: Option<bool>,
    pub target_model: String,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteDecision {
    pub target_model: String,
    pub reason: Option<String>,
    pub rule_index: usize,
}

#[derive(Debug, Clone)]
pub struct ModelRouter {
    pub enabled: bool,
    pub log_only: bool,
    rules: Vec<ModelRouteRule>,
}

impl ModelRouter {
    pub fn new(rules: Vec<ModelRouteRule>, log_only: bool) -> Self {
        Self { enabled: true, log_only, rules }
    }

    pub fn disabled() -> Self {
        Self { enabled: false, log_only: false, rules: Vec::new() }
    }

    pub fn from_env() -> Self {
        if !env_enabled("HEADROOM_MODEL_ROUTER_ENABLED") {
            return Self::disabled();
        }
        let log_only = env_enabled("HEADROOM_MODEL_ROUTER_LOG_ONLY");
        let rules = std::env::var("HEADROOM_MODEL_ROUTES")
            .ok()
            .map(|raw| parse_rules(&raw))
            .unwrap_or_default();
        Self { enabled: true, log_only, rules }
    }

    pub fn rule_count(&self) -> usize {
        self.rules.len()
    }

    /// Evaluate ordered rules against an Anthropic `/v1/messages` body.
    pub fn evaluate(&self, body: &Value) -> Option<RouteDecision> {
        if !self.enabled {
            return None;
        }
        let model = body.get("model").and_then(Value::as_str).unwrap_or("");
        let input_tokens = estimate_input_tokens(body);
        let has_tools = body
            .get("tools")
            .and_then(Value::as_array)
            .map(|tools| !tools.is_empty())
            .unwrap_or(false);
        for (idx, rule) in self.rules.iter().enumerate() {
            if let Some(prefix) = &rule.match_model_prefix {
                if !model.starts_with(prefix) {
                    continue;
                }
            }
            if rule.max_input_tokens.map(|max| input_tokens > max).unwrap_or(false) {
                continue;
            }
            if rule.min_input_tokens.map(|min| input_tokens < min).unwrap_or(false) {
                continue;
            }
            if rule.require_no_tools == Some(true) && has_tools {
                continue;
            }
            return Some(RouteDecision {
                target_model: rule.target_model.clone(),
                reason: rule.reason.clone(),
                rule_index: idx,
            });
        }
        None
    }
}

fn env_enabled(name: &str) -> bool {
    std::env::var(name)
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}

fn estimate_input_tokens(body: &Value) -> i64 {
    let counter = headroom_core::tokens::EstimatingTokenCounter::default();
    body.get("messages")
        .and_then(Value::as_array)
        .map(|messages| messages.iter().map(|m| counter.count_message(m) as i64).sum())
        .unwrap_or(0)
}

/// Parse ordered route rules. Malformed JSON yields no rules; malformed
/// entries are skipped individually.
pub fn parse_rules(raw: &str) -> Vec<ModelRouteRule> {
    let Ok(Value::Array(items)) = serde_json::from_str::<Value>(raw) else {
        return Vec::new();
    };
    items.iter().filter_map(parse_rule).collect()
}

fn parse_rule(v: &Value) -> Option<ModelRouteRule> {
    let obj = v.as_object()?;
    let target_model = obj.get("target_model")?.as_str()?.trim();
    if target_model.is_empty() {
        return None;
    }
    let string_opt = |key: &str| -> Option<Option<String>> {
        match obj.get(key) {
            None => Some(None),
            Some(Value::String(s)) => Some(Some(s.clone())),
            Some(_) => None,
        }
    };
    let int_opt = |key: &str| -> Option<Option<i64>> {
        match obj.get(key) {
            None => Some(None),
            Some(v) => v.as_i64().map(Some),
        }
    };
    let bool_opt = |key: &str| -> Option<Option<bool>> {
        match obj.get(key) {
            None => Some(None),
            Some(v) => v.as_bool().map(Some),
        }
    };
    Some(ModelRouteRule {
        match_model_prefix: string_opt("match_model_prefix")?,
        max_input_tokens: int_opt("max_input_tokens")?,
        min_input_tokens: int_opt("min_input_tokens")?,
        require_no_tools: bool_opt("require_no_tools")?,
        target_model: target_model.to_string(),
        reason: string_opt("reason")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn router() -> ModelRouter {
        ModelRouter::new(parse_rules(r#"[
            {"match_model_prefix":"claude-opus","max_input_tokens":1000,"require_no_tools":true,"target_model":"claude-haiku","reason":"small"},
            {"min_input_tokens":1000,"target_model":"claude-opus","reason":"large"},
            {"match_model_prefix":"claude","target_model":"claude-sonnet"}
        ]"#), false)
    }

    #[test]
    fn ordered_rules_match_prefix_tokens_and_tools() {
        let body = json!({"model":"claude-opus-4-5","messages":[{"role":"user","content":"tiny"}]});
        let decision = router().evaluate(&body).unwrap();
        assert_eq!(decision.target_model, "claude-haiku");
        assert_eq!(decision.rule_index, 0);
    }

    #[test]
    fn tools_skip_require_no_tools_rule() {
        let body = json!({"model":"claude-opus","messages":[{"role":"user","content":"tiny"}],"tools":[{"name":"x"}]});
        assert_eq!(router().evaluate(&body).unwrap().target_model, "claude-sonnet");
    }

    #[test]
    fn malformed_json_and_rules_fail_open() {
        assert!(parse_rules("not json").is_empty());
        let rules = parse_rules(r#"[{"target_model":""},{"target_model":"ok"},{"target_model":1}]"#);
        assert_eq!(rules.len(), 1);
        assert_eq!(rules[0].target_model, "ok");
    }

    #[test]
    fn min_max_input_tokens() {
        let long = "x".repeat(5000);
        let body = json!({"model":"m","messages":[{"role":"user","content":long}]});
        assert_eq!(router().evaluate(&body).unwrap().target_model, "claude-opus");
    }
}
