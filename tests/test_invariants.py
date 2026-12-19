"""Architecture & boundary invariant tests for ``hermes_core``.

Enforces the non-negotiable enterprise SDK boundaries across EVERY `.py` file
under ``hermes_core/``:
1. ZERO imports of legacy host packages or bare top-level legacy modules.
2. ZERO implicit ``os.environ`` / ``os.getenv`` / ``dotenv`` / ``~/.hermes`` /
   ``HERMES_HOME`` reads (with an explicitly vetted, narrow PATH-only allowance
   in ``terminal_backends/local.py``).
3. ZERO import-time side effects (no files written, no background threads,
   clean import under ``HOME=/nonexistent`` and an empty environment).
4. Python 3.14 runtime check & valid AST compilation of every module.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HERMES_CORE_DIR = REPO_ROOT / "hermes_core"

FORBIDDEN_TOP_LEVEL_IMPORTS: frozenset[str] = frozenset({
    # Legacy host/surface packages
    "hermes_cli",
    "gateway",
    "tui_gateway",
    "acp_adapter",
    "bots",
    "browser",
    "speech",
    "cron",
    "pm",
    "plugins",
    "cli",
    "run_agent",
    "hermes_constants",
    "hermes_bootstrap",
    "nemo_relay",
    "hermes_platform",
    "hermes_time",
    "hermes_state",
    "hermes_logging",
    "hermes_yaml",
    "model_tools",
    # Bare legacy core package names (must always be imported as hermes_core.*)
    "agent",
    "tools",
    "approval",
    "terminal_backends",
    "persistence",
    "providers",
    # Implicit env file loaders
    "dotenv",
})

# Narrowly vetted relative paths permitted to read ONLY non-secret PATH/Windows
# baseline variables for subprocess execution (never os.environ.copy() or HERMES_*).
VETTED_ENV_FILES: frozenset[str] = frozenset({
    "terminal_backends/local.py",
})

FORBIDDEN_ENV_SUBSTRINGS_IN_CODE: tuple[str, ...] = (
    "~/.hermes",
    "HERMES_HOME",
)

DELETED_PHASE5_MODULES: frozenset[str] = frozenset({
    "hermes_core.transports",
    "hermes_core.providers.bedrock_adapter",
    "hermes_core.providers.vertex_adapter",
    "hermes_core.providers.azure_adapter",
    "hermes_core.providers.credential_pool",
    "hermes_core.terminal_backends.docker",
    "hermes_core.terminal_backends.docker_guards",
    "hermes_core.terminal_backends.ssh",
    "hermes_core.terminal_backends.remote_common",
    "hermes_core.approval._shell_parser",
    "hermes_core.approval.patterns",
    "anydoc",
})

DELETED_PHASE5_PATHS: tuple[str, ...] = (
    "hermes_core/transports",
    "hermes_core/providers/bedrock_adapter.py",
    "hermes_core/providers/vertex_adapter.py",
    "hermes_core/providers/azure_adapter.py",
    "hermes_core/providers/credential_pool.py",
    "hermes_core/terminal_backends/docker.py",
    "hermes_core/terminal_backends/docker_guards.py",
    "hermes_core/terminal_backends/ssh.py",
    "hermes_core/terminal_backends/remote_common.py",
    "hermes_core/approval/_shell_parser.py",
    "hermes_core/approval/patterns.py",
    "docs/protocol.md",
    "examples/clients",
)


def _iter_core_py_files() -> list[Path]:
    assert HERMES_CORE_DIR.is_dir(), f"{HERMES_CORE_DIR} does not exist"
    return sorted(
        p for p in HERMES_CORE_DIR.rglob("*.py")
        if "__pycache__" not in p.parts
    )


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    """Return AST node ids of module, class, and function docstrings."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                ids.add(id(node.body[0].value))
    return ids


def test_python_version_is_3_14_or_newer() -> None:
    assert sys.version_info >= (3, 14), f"Expected Python >=3.14, got {sys.version}"


def test_zero_forbidden_legacy_or_dotenv_imports() -> None:
    """AST scan: no file under hermes_core/ may import any legacy or dotenv module."""
    violations: list[str] = []
    for path in _iter_core_py_files():
        rel = path.relative_to(HERMES_CORE_DIR).as_posix()
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in FORBIDDEN_TOP_LEVEL_IMPORTS:
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    top = node.module.split(".", 1)[0]
                    if top in FORBIDDEN_TOP_LEVEL_IMPORTS:
                        violations.append(f"{rel}:{node.lineno}: from {node.module} import ...")
            elif isinstance(node, ast.Call):
                # Catch dynamic importlib.import_module("legacy...") / __import__("legacy...")
                func_name = ""
                if isinstance(node.func, ast.Name):
                    func_name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    func_name = node.func.attr
                if func_name in ("__import__", "import_module") and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                        top = arg0.value.split(".", 1)[0]
                        if top in FORBIDDEN_TOP_LEVEL_IMPORTS:
                            violations.append(f"{rel}:{node.lineno}: {func_name}({arg0.value!r})")
    assert not violations, "Forbidden legacy/dotenv imports found:\n" + "\n".join(violations)


def test_zero_implicit_env_reads_outside_vetted_allowlist() -> None:
    """AST scan: no os.environ / os.getenv / os.putenv / load_dotenv outside vetted PATH helper."""
    violations: list[str] = []
    os_env_attrs = frozenset({"environ", "environb", "getenv", "getenvb", "putenv", "unsetenv"})

    for path in _iter_core_py_files():
        rel = path.relative_to(HERMES_CORE_DIR).as_posix()
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))

        # Track aliases for `os` (e.g. `import os as _os`)
        os_aliases: set[str] = {"os"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "os":
                        os_aliases.add(alias.asname or "os")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "os":
                for alias in node.names:
                    if alias.name in os_env_attrs:
                        if rel not in VETTED_ENV_FILES:
                            violations.append(f"{rel}:{node.lineno}: from os import {alias.name}")

        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in os_env_attrs:
                if isinstance(node.value, ast.Name) and node.value.id in os_aliases:
                    if rel not in VETTED_ENV_FILES:
                        violations.append(f"{rel}:{node.lineno}: {node.value.id}.{node.attr}")
                    else:
                        # Even in vetted files, forbid os.environ.copy() or dict(os.environ)
                        pass

        # In vetted files, verify no os.environ.copy(), dict(os.environ), or non-PATH reads
        if rel in VETTED_ENV_FILES:
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "copy"
                    and isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "environ"
                ):
                    violations.append(f"{rel}:{node.lineno}: os.environ.copy() is forbidden even in vetted file")
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "dict"
                    and node.args
                    and isinstance(node.args[0], ast.Attribute)
                    and node.args[0].attr == "environ"
                ):
                    violations.append(f"{rel}:{node.lineno}: dict(os.environ) is forbidden even in vetted file")
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "get"
                    and isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "environ"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value != "PATH"
                ):
                    violations.append(
                        f"{rel}:{node.lineno}: vetted file may only read 'PATH' from os.environ, got {node.args[0].value!r}"
                    )

    assert not violations, "Implicit environment reads found:\n" + "\n".join(violations)


def test_zero_hermes_home_or_dot_hermes_references_in_code() -> None:
    """AST scan: code string literals (excluding docstrings) must not reference ~/.hermes or HERMES_HOME."""
    violations: list[str] = []
    for path in _iter_core_py_files():
        rel = path.relative_to(HERMES_CORE_DIR).as_posix()
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        doc_ids = _docstring_node_ids(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
                for forbidden in FORBIDDEN_ENV_SUBSTRINGS_IN_CODE:
                    if forbidden in node.value:
                        violations.append(f"{rel}:{node.lineno}: code string literal contains {forbidden!r}")
    assert not violations, "Hardcoded ~/.hermes or HERMES_HOME references found:\n" + "\n".join(violations)


def test_zero_deleted_phase5_modules_or_imports() -> None:
    """Phase 5 slimming invariant: deleted modules must not exist or be imported anywhere in hermes_core/."""
    existing = [rel for rel in DELETED_PHASE5_PATHS if (REPO_ROOT / rel).exists()]
    assert not existing, f"Deleted Phase 5 paths still exist: {existing}"

    violations: list[str] = []
    for path in _iter_core_py_files():
        rel = path.relative_to(HERMES_CORE_DIR).as_posix()
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(alias.name == d or alias.name.startswith(f"{d}.") for d in DELETED_PHASE5_MODULES):
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if any(node.module == d or node.module.startswith(f"{d}.") for d in DELETED_PHASE5_MODULES):
                    violations.append(f"{rel}:{node.lineno}: from {node.module} import ...")
                elif node.module == "hermes_core.approval":
                    for alias in node.names:
                        if alias.name in ("_shell_parser", "patterns"):
                            violations.append(f"{rel}:{node.lineno}: from hermes_core.approval import {alias.name}")
    assert not violations, "Imports of deleted Phase 5 modules found:\n" + "\n".join(violations)


def test_pyproject_bundles_core_sdks_with_zero_optional_dependencies() -> None:
    """Packaging invariant: OpenAI, Anthropic, Google GenAI, and MCP are bundled core deps with ZERO extras."""
    pyproject_path = REPO_ROOT / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data["project"]
    assert "optional-dependencies" not in project, (
        f"pyproject.toml must not define [project.optional-dependencies], found: {project.get('optional-dependencies')}"
    )
    deps = project.get("dependencies", [])
    dep_names = {d.split(">", 1)[0].split("<", 1)[0].split("=", 1)[0].split("[", 1)[0].split(";", 1)[0].strip().lower() for d in deps}
    for required in ("openai", "anthropic", "google-genai", "mcp"):
        assert required in dep_names, f"Missing bundled core dependency {required!r} in pyproject.toml: {deps}"

    # Verify no stale hermes-core[anthropic|google|mcp|all|doc-extract] extra references remain in hermes_core/
    stale_refs: list[str] = []
    for path in _iter_core_py_files():
        rel = path.relative_to(HERMES_CORE_DIR).as_posix()
        text = path.read_text(encoding="utf-8")
        for extra in ("hermes-core[anthropic]", "hermes-core[google]", "hermes-core[mcp]", "hermes-core[all]", "hermes-core[doc-extract]"):
            if extra in text:
                stale_refs.append(f"{rel}: contains stale {extra!r}")
    assert not stale_refs, "Stale optional-extra references found in hermes_core/:\n" + "\n".join(stale_refs)


def test_zero_import_time_side_effects_in_clean_subprocess(tmp_path: Path) -> None:
    """Importing every module in hermes_core under HOME=/nonexistent and empty env must:
    - succeed cleanly with exit code 0,
    - create zero files/directories in cwd,
    - spawn zero background threads,
    - never import forbidden legacy modules at runtime.
    """
    work_dir = tmp_path / "empty_cwd"
    work_dir.mkdir()

    probe = """
import json, os, pkgutil, sys, threading, importlib
from pathlib import Path

sys.path.insert(0, sys.argv[1])
work_dir = Path(sys.argv[2])

threads_before = threading.active_count()
import hermes_core

imported = ["hermes_core"]
for modinfo in pkgutil.walk_packages(hermes_core.__path__, prefix="hermes_core."):
    importlib.import_module(modinfo.name)
    imported.append(modinfo.name)

threads_after = threading.active_count()
created_files = [str(p.relative_to(work_dir)) for p in work_dir.rglob("*")]

forbidden = {
    "hermes_cli", "gateway", "tui_gateway", "acp_adapter", "bots", "browser",
    "speech", "cron", "pm", "plugins", "cli", "run_agent", "hermes_constants",
    "hermes_bootstrap", "nemo_relay", "dotenv",
    "agent", "tools", "approval", "terminal_backends", "persistence", "providers",
}
optional_sdks = {"anthropic", "boto3", "botocore", "google", "azure", "mcp", "httpx2", "anydoc", "starlette", "uvicorn", "websockets"}
leaked = sorted(m for m in sys.modules if m.split(".", 1)[0] in forbidden)
eager_optional = sorted(m for m in sys.modules if m.split(".", 1)[0] in optional_sdks)

print(json.dumps({
    "imported_count": len(imported),
    "imported": imported,
    "threads_before": threads_before,
    "threads_after": threads_after,
    "created_files": created_files,
    "leaked_modules": leaked,
    "eager_optional_sdks": eager_optional,
}))
"""

    clean_env = {
        "HOME": "/nonexistent",
        "USERPROFILE": "/nonexistent",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PATH": "/usr/bin:/bin",
    }
    proc = subprocess.run(
        [sys.executable, "-c", probe, str(REPO_ROOT), str(work_dir)],
        cwd=str(work_dir),
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Clean subprocess import failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["imported_count"] >= 40, f"Expected full hermes_core package tree, got {data['imported_count']} modules"
    assert data["created_files"] == [], f"Import created files: {data['created_files']}"
    assert data["threads_after"] == data["threads_before"], (
        f"Import spawned background threads: before={data['threads_before']} after={data['threads_after']}"
    )
    assert data["leaked_modules"] == [], f"Legacy/dotenv modules leaked into sys.modules: {data['leaked_modules']}"
    assert data["eager_optional_sdks"] == [], (
        f"Optional SDKs must be lazy-imported, not loaded at import time: {data['eager_optional_sdks']}"
    )


def test_deduplicated_helpers_single_source_of_truth() -> None:
    """Deduplication invariant: shared helpers must be single-source-of-truth re-exports."""
    import hermes_core.agent.message_flow as message_flow
    import hermes_core.agent.prompt_caching as prompt_caching
    import hermes_core.providers.anthropic_adapter as anthropic_adapter
    import hermes_core.providers.base as providers_base
    import hermes_core.tools.schemas as tools_schemas

    assert message_flow.sanitize_surrogates is providers_base.sanitize_surrogates
    assert message_flow.repair_tool_call_arguments is providers_base.repair_tool_call_arguments
    assert tools_schemas.strip_pattern_and_format is providers_base.strip_pattern_and_format
    assert tools_schemas.strip_slash_enum is providers_base.strip_slash_enum
    assert prompt_caching.apply_anthropic_prompt_caching is anthropic_adapter.apply_anthropic_prompt_caching
    assert prompt_caching.strip_anthropic_cache_control is anthropic_adapter.strip_anthropic_cache_control


def test_process_registry_has_no_unused_heartbeat_thread() -> None:
    """ProcessRegistry must not carry legacy Gateway heartbeat thread state or methods."""
    from hermes_core.terminal_backends import ProcessRegistry

    assert not hasattr(ProcessRegistry, "arm_heartbeat")
    assert not hasattr(ProcessRegistry, "_heartbeat_thread")
    registry = ProcessRegistry()
    assert not hasattr(registry, "arm_heartbeat")
    assert not hasattr(registry, "_heartbeat_thread")


def test_top_level_all_is_curated_and_resolves() -> None:
    """Public top-level API surface stays curated (<= 75 symbols) and every export resolves."""
    import hermes_core

    exports = hermes_core.__all__
    assert len(exports) <= 75, f"Expected curated hermes_core.__all__ <= 75, got {len(exports)}"
    assert len(exports) == len(set(exports)), "Duplicate symbols found in hermes_core.__all__"
    missing = [name for name in exports if not hasattr(hermes_core, name)]
    assert not missing, f"Unresolved symbols in hermes_core.__all__: {missing}"
