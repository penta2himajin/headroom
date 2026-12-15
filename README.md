# headroom (Rust port)

Rust port of [headroom-ai](https://pypi.org/project/headroom-ai/) — the local
context-optimization layer for LLM applications. The Python original (v0.41.0)
is ~240k lines; this port re-implements the full product surface in Rust: the
compression transforms, the local optimization proxy, the CCR
(Compress-Cache-Retrieve) store, the savings ledger, the memory subsystem, the
MCP server, and the complete CLI. The port tracks the v0.41.0 feature
baseline and additionally ports selected upstream v0.42–v0.45+ features and
fixes (Streamable HTTP MCP transport with Host/Origin validation and bearer
auth, the model router, project-prefixed proxy routes, selective
tool-result protection, CCR TTL configuration, and hardening for the
systemd installer and shell wrappers).

## Scope

**headroom-core** — pure compression transforms (no IO):
- content-type detection (JSON array / search results / build logs / git
  diff / HTML / tabular / config / source code / plain text)
- SmartCrusher (statistical JSON-array crusher with lossless-first
  `[N]{schema}` CSV densification), search / log / diff compressors,
  TextCrusher (deterministic extractive, BM25)
- config compressor (YAML/TOML/INI folding), tabular compressor, HTML
  main-content extraction, dense-line elider, error detection, lossless
  folds (grep heading / ANSI strip / log runs / JSON minify),
  cross-turn dedup, Read lifecycle, spreadsheet (xlsx -> CSV)
- CCR marker grammar (`<<ccr:HASH>>`, `Retrieve more: hash=...`), compaction
  codec (encode + expand), tag protector, estimating token counter

**headroom-store** — durable state:
- CCR store: SQLite (`~/.headroom/ccr_store.db`), schema-compatible with
  the Python implementation (same table, same JSON entry blob); entry TTL
  defaults to 30 minutes and is configurable via
  `HEADROOM_CCR_TTL_SECONDS`
- savings ledger: JSONL (`~/.headroom/savings_events.jsonl`), schema v2
  events compatible with the Python ledger (the Rust CLI reads the ledger
  your Python proxy already wrote)
- memory DB: SQLite with FTS5 search (`~/.headroom/memory.db`)

**headroom-proxy** — axum-based local proxy (default `127.0.0.1:8787`):
- `POST /v1/messages` (Anthropic), `POST /v1/chat/completions` (OpenAI),
  `POST /v1/responses` + `/v1/codex/responses` (OpenAI Responses API)
- compresses large tool outputs in request bodies; SSE responses stream
  through untouched (with usage observation); fail-open on any error
- rate limiting (RPM/TPM sliding window), USD budget check (hourly/daily/
  monthly), Prometheus `/metrics`, cache-mode session prefix freezing
- `GET /livez`, `GET /readyz`, `GET /stats`, `POST /v1/retrieve`,
  `GET /v1/retrieve/{hash}`, catch-all passthrough
- `POST /v1/compress` (compress an arbitrary request body),
  `GET /v1/retrieve/stats` (store retrieval counters),
  `GET /favicon.ico` (quiet 200 for browser clients)
- optional listener auth via `HEADROOM_PROXY_TOKEN` (clients send
  `Authorization: Bearer <token>`)
- optional model routing: set `HEADROOM_MODEL_ROUTER_ENABLED` and
  `HEADROOM_MODEL_ROUTES` (a JSON array of ordered rules such as
  `[{"match_model_prefix":"claude-3-5-haiku","target_model":"claude-sonnet-4"}]`,
  with optional `min_input_tokens` / `max_input_tokens` /
  `require_no_tools` guards) to rewrite request models;
  `HEADROOM_MODEL_ROUTER_LOG_ONLY` dry-runs without rewriting

**headroom-mcp** — MCP server exposing `headroom_compress`,
`headroom_retrieve`, `headroom_stats`, `headroom_read` (same tool names +
schemas as the Python server). Runs over stdio (`headroom mcp serve`) or as
a native Streamable HTTP transport on a separate port (`headroom proxy
--mcp-port <port>`). The HTTP transport validates Host/Origin headers
(DNS-rebinding defense; extra hosts via `HEADROOM_MCP_ALLOWED_HOSTS`),
supports optional bearer auth (`HEADROOM_MCP_TOKEN`), and `headroom_read`
is workspace-confined (`HEADROOM_WORKSPACE_ROOT`; traversal and symlinks
outside the workspace are rejected, gated by `HEADROOM_MCP_READ=on`).
Set `HEADROOM_MCP_STATS=off` to omit the `headroom_stats` tool.

**headroom-cli** — the `headroom` binary, all 28 commands:
proxy, doctor, savings, retrieve, mcp, memory (list/show/stats/add/edit/
delete/prune/purge/export/import/reindex/search), perf, inspect, audit-reads,
wrap, unwrap, install (apply/remove/status), init, diff, loc, sg, update,
rollout, telemetry, copilot-auth, capture, evals, learn, agent-savings,
output-savings, dashboard, deploy, recover, tools.

Notable CLI/env options: `--route PORT=OPENAI_URL[|ANTHROPIC_URL]`
(repeatable; bind one listener per upstream pair, ignoring `--port`),
`--mcp-port` (native Streamable HTTP MCP transport), `--protect-tool-results`
/ `HEADROOM_PROTECT_TOOL_RESULTS` (bare/truthy value protects all tool
results; a comma-separated tool list like `Bash,gh` protects only those
tools; `false`/`0` disables), `headroom install apply --env KEY=VALUE`
(repeatable extra `Environment=` lines in the systemd unit, escaped and
validated), `headroom wrap --1m` (Claude 1M-context beta), and
`HEADROOM_PROXY_TOKEN` / `HEADROOM_MODEL_ROUTER_ENABLED` /
`HEADROOM_MODEL_ROUTES` / `HEADROOM_CCR_TTL_SECONDS` as above.

**Documented deviations** (deterministic Rust replacements for ML/network
features): Kompress (ModernBERT ONNX) -> TextCrusher; trafilatura HTML
extraction -> heuristic extraction; litellm pricing -> built-in price table
with the same $3/1M fallback; bundled tool binaries (difft/scc/ast-grep) ->
PATH passthrough; no telemetry beacon is sent.

## Design rules (ported from the Python original)

1. **Fail-open everywhere** — compression, store, and ledger failures never
   break a request; the original body is forwarded instead.
2. **Deterministic compression** — no randomness or wall-clock decisions in
   the pipeline, so provider prompt-cache prefixes stay byte-stable.
3. **Inflation guard** — if the compressed body is larger, the original is
   forwarded.
4. **Protection gates** — the last 4 messages, frozen prefix, excluded tools
   (Read/Glob/Grep/Write/Edit/WebSearch/WebFetch/...), and error outputs
   (<= 8000 chars) are never compressed.
5. **Hash discipline** — CCR hashes are SHA-256 truncated to 24 hex (Python
   store default) or 12 hex (native crusher paths); markers accept 12-24.

## Cross-implementation compatibility (verified)

- Rust-encoded densified blocks expand via the Python `expand_compacted()`
- Rust-generated CCR markers match the Python marker regexes
- Rust-written CCR store rows are readable by the Python sqlite3 client
- The Rust `headroom savings` reads the ledger your Python proxy already
  wrote (schema v2 events)

## Build

    cargo build --release
    # binary at target/release/headroom

## Run

    headroom proxy                     # listen on 127.0.0.1:8787
    headroom proxy --rpm 60 --budget 10 --mode cache
    headroom doctor                    # health check
    headroom savings                   # savings report (shared ledger)
    headroom memory add "lesson"       # memories (SQLite FTS5)
    headroom retrieve <hash>           # print an original from the CCR store
    headroom mcp                       # MCP stdio server

Client wiring (same as Python headroom):

    export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
    export OPENAI_BASE_URL=http://127.0.0.1:8787/v1

### Run an agent through the proxy

Start `headroom proxy` in one terminal. In another, choose a command for
your login method. The overrides apply to the child process only.

    headroom wrap grok                  # xAI API key or Grok login
    headroom wrap codex                 # OpenAI API key or ChatGPT login
    headroom wrap agy                   # OpenAI-compatible gateway

Use `--port 9000` to select another local listener and `--` to separate
agent arguments, for example `headroom wrap codex --port 9000 -- exec "hello"`.

Codex uses a temporary HTTP provider. Run it through the wrapper directly.
The wrapper picks the route from the credential codex will send. A
non-empty `CODEX_API_KEY` wins, as it does in codex, and uses `/v1`.
Otherwise the wrapper reads `$CODEX_HOME/auth.json` (default `~/.codex`):
a ChatGPT login (`auth_mode` `chatgpt` or `chatgptAuthTokens`, or a
file with tokens and no `auth_mode`) uses the ChatGPT Codex backend
(`/chatgpt`), and an API-key login uses `/v1`. Other `auth_mode` values
stop the wrapper unless `--chatgpt` is given. With no stored credential, a key set only in
`OPENAI_API_KEY` uses `/v1`, and with no credential at all codex logs in
itself over `/v1`. `--chatgpt` forces the ChatGPT route, for example when
credentials live in the keyring, and fails when codex would send an API
key. For Codex, `--print-env` only exports the legacy API base URL and
cannot supply provider options. It is incompatible with `--chatgpt`.

The proxy tells a ChatGPT credential apart by its `chatgpt-account-id`
header; a bearer token alone does not say who issued it. A request with
that header and no `x-api-key` goes to the ChatGPT backend from OpenAI API
paths. It is refused with HTTP 400 on Anthropic, `/xai` and `/grok` routes,
and anywhere it comes with `x-api-key`. `/chatgpt` refuses `x-api-key` and
an `Authorization` header that comes without the account id, and
`x-xai-token-auth` is accepted only on `/grok`.

Grok uses separate routes for xAI API keys (`/xai/v1`) and Grok login
(`/grok/v1`). The wrapper sets the xAI route only when `XAI_API_KEY` is
set, because that override also redirects image, video and voice requests;
otherwise it removes an inherited `GROK_XAI_API_BASE_URL`.
Grok ignores an override when `$GROK_HOME/config.toml` (default `~/.grok`)
sets the same endpoint under `[endpoints]`. The wrapper therefore refuses to
run when that file sets `cli_chat_proxy_base_url`, or `xai_api_base_url`
while `XAI_API_KEY` is set, and names the key to remove.

The `/xai`, `/grok` and `/chatgpt` routes have fixed destinations, including
for model lookups and other auxiliary requests. They ignore `--openai-api-url` and
`X-Headroom-Base-URL`. The proxy decompresses zstd Responses requests before
processing tool outputs and applies the body limit to both representations.
Other content encodings except identity return HTTP 415 on Responses routes.
Grok's Chat Completions fallback passes through without compression.

For Antigravity CLI, set `AGY_LLM_GATEWAY_API_KEY` and
`AGY_LLM_GATEWAY_MODELS` (comma-separated model IDs) for the proxy's
OpenAI upstream. The default upstream is `https://api.openai.com`.
To use a different gateway, start a dedicated listener with
`headroom proxy --port 9000 --openai-api-url https://gateway.example/v1`
and run `headroom wrap agy --port 9000`. Verify the upstream before supplying
a key. If the shell already points `AGY_LLM_GATEWAY_URL` at another gateway,
the wrapper refuses to redirect the key. The wrapper uses the [OpenAI Chat Completions gateway protocol](https://docs.cloud.google.com/gemini/enterprise/docs/ai-developer-tools/connect-enterprise-gateway).
It does not use Google OAuth or the native Gemini protocol.

## Tests

    cargo test --workspace          # full unit + integration suite
    python3 scripts/golden.py       # cross-implementation checks (after
                                    # cargo test -p headroom-core --test golden)

`cargo test --workspace` runs every crate's suite (core, store, proxy,
mcp, cli); the exact test count grows with the port, so run the command
for the current number rather than relying on a fixed figure.

## Layout

    crates/headroom-core      transforms, detection, codec, markers, tokens
    crates/headroom-store     CCR SQLite store, savings ledger, memory DB
    crates/headroom-proxy     axum proxy: routes, compression, upstream,
                              rate limit, budget, metrics, sessions, SSE
    crates/headroom-mcp       stdio JSON-RPC MCP server
    crates/headroom-cli       the headroom binary (28 commands)
