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

```bash
# Provision / update Python 3.14 environment
uv sync --python 3.14 --group dev

# Run full test suite (invariants, runtime, persistence, approval, terminal, providers, tools, agent E2E)
uv run pytest

# Lint with ruff
uv run ruff check hermes_core tests examples

# Verify clean-room import with empty environment
env -i HOME=/nonexistent PATH=/usr/bin:/bin .venv/bin/python -c "import hermes_core; print(hermes_core.__version__)"
```
