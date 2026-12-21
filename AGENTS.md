# hermes-core — Agent & Contributor Guide

`hermes-core` is an embeddable, dependency-injected enterprise AI agent SDK targeting **Python >= 3.14**.

## Hard Architectural Invariants

All changes under `hermes_core/` MUST preserve the invariants enforced by `tests/test_invariants.py`:

1. **Zero ambient configuration or secret reads**: Never read `os.environ`, `os.getenv`, `.env`, `config.yaml`, or `~/.hermes` (`HERMES_HOME`) inside `hermes_core/`. All config, credentials, paths, and collaborators are injected via `hermes_core.config.*` dataclasses or constructor arguments. (The sole vetted exception is minimal `PATH` lookup inside `hermes_core/terminal_backends/local.py`.)
2. **Zero import-time side effects**: Importing any `hermes_core.*` module in a clean environment (`HOME=/nonexistent`, empty env) must create zero files, spawn zero background threads, perform zero network I/O, and avoid eagerly importing bundled provider/MCP SDKs (`anthropic`, `google.genai`, `mcp`).
3. **Strict per-instance isolation & thread safety**: No mutable process-global registries, session allowlists, process tables, or tool caches. Every `AIAgent` owns its own `ToolRegistry`, `HookRegistry`, `ApprovalGate`, `ProcessRegistry`, `TodoStore`, and `InterruptToken`.
4. **Byte-stable system prompts**: Build the system prompt once per session and refresh it ONLY at explicit context-compression boundaries (or when callers opt in via `AIAgent.reconfigure(..., refresh_prompt=True)`). Dynamic hints (subdirectory `AGENTS.md`, `/steer`) ride tool results or standalone user messages.
5. **Fail-closed safety boundaries**:
   - `ApprovalGate` fails closed when approval is required and no `ApprovalHandler` is supplied (or if the handler raises/times out).
   - `HookRegistry` fails closed on `pre_tool_call` exceptions and timeouts (`{"action": "block", ...}`).
   - `skill_view` never exposes `offset`/`limit` truncation parameters on instructional skill content.
   - `ProcessRegistry` tears down background trees parent-first (`psutil` descendant snapshot -> SIGTERM parent -> grace -> SIGTERM/SIGKILL survivors).
6. **Clean internal package boundaries**: All internal imports use `hermes_core.*`. Bundled provider/MCP SDKs (`anthropic`, `google.genai`, `mcp`) are core dependencies (zero `[project.optional-dependencies]` extras) and must remain lazy-imported inside their adapters for fast startup and zero import-time side effects.

## Development Commands

Use the repository root and the checked-in `uv.lock`. Source builds use maturin and require Cargo, Rust and a system linker. Rebuild after changes under `rust/` before checking native parity.

```bash
# Provision / update Python 3.14 environment
uv sync --python 3.14 --group dev --frozen

# Rebuild the extension after editing Rust
uv run --frozen maturin develop --release
uv run --frozen python -c "from hermes_core._accel import HAS_NATIVE; print(HAS_NATIVE)"

# Show skipped native checks when the extension is unavailable
uv run --frozen pytest -q -rs

# Lint with ruff
uv run --frozen ruff check hermes_core tests examples benchmarks

# Verify clean-room import with empty environment
env -i HOME=/nonexistent PATH=/usr/bin:/bin .venv/bin/python -B -c "import hermes_core; print(hermes_core.__version__)"
```

## Maintenance references

- The [documentation index](docs/index.md) covers public interfaces, configuration, examples and host responsibilities. The scripts in [examples/](examples/) use offline model clients by default.
- The [main tracking guide](docs/main-tracking.md) records the two upstream snapshots, source locations, test coverage and pending reviews. Check equivalent behavior in both `agent/loop.py` and `agent/async_loop.py` when porting turn changes.
- A single agent serializes its turns. The [host coordination example](docs/local-sqlite-workers.md) covers independent processes sharing a SQLite store or writable workspace. Keep cross-process scheduling in the host.
