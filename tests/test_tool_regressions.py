"""Regression cases for atomic edits, attachments, terminal env and callback deadlines."""

import asyncio
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from hermes_core import (
    ApprovalConfig,
    ApprovalDecision,
    ApprovalGate,
    ClarifyGate,
    DirectorySkillSource,
    HookRegistry,
    InterruptToken,
    LocalTerminalBackend,
    ProcessRegistry,
    SkillDocument,
    SmartApprovalEvaluator,
    TerminalConfig,
    ToolExecutionContext,
    ToolExecutor,
    ToolRegistry,
    register_builtin_tools,
)
from hermes_core.tools.builtin import files
from hermes_core.tools.builtin.skills import skill_manage_tool
from hermes_core.tools.builtin.terminal import terminal_tool


def test_concurrent_patch_serializes_whole_edit_and_child_writes(tmp_path: Path, monkeypatch):
    target = tmp_path / "demo.txt"
    target.write_text("alpha\nbeta\n")
    registry = ToolRegistry()
    register_builtin_tools(registry)
    first = ToolExecutor(registry)
    second = ToolExecutor(registry.clone())
    original = files._atomic_write_text
    writing = threading.Event()
    release = threading.Event()
    second_started = threading.Event()

    def delay_first(path, content):
        if not writing.is_set():
            writing.set()
            assert release.wait(2)
        original(path, content)

    def patch(executor, line):
        if line == "beta":
            second_started.set()
        return json.loads(
            executor.execute(
                "patch",
                {"path": "demo.txt", "old_string": line, "new_string": line.upper()},
                ToolExecutionContext(workspace_dir=str(tmp_path)),
            )
        )

    monkeypatch.setattr(files, "_atomic_write_text", delay_first)
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(patch, first, "alpha")
        assert writing.wait(2)
        b = pool.submit(patch, second, "beta")
        try:
            assert second_started.wait(2)
            # A conflicting edit must not complete during the first transaction.
            with pytest.raises(TimeoutError):
                b.result(timeout=0.08)
        finally:
            release.set()
        assert a.result()["status"] == b.result()["status"] == "patched"
    assert target.read_text() == "ALPHA\nBETA\n"


def test_skill_text_edit_preserves_attachment_bytes_mode_and_explicit_removal(tmp_path: Path):
    source = DirectorySkillSource([tmp_path], writable_dir=tmp_path)
    source.save_skill(
        SkillDocument(
            "manual",
            "a manual",
            "before",
            files={
                "references/readme.md": "remove",
                "scripts/run.sh": "echo before",
            },
        )
    )
    base = tmp_path / "manual"
    image = base / "assets" / "picture.png"
    image.parent.mkdir()
    blob = b"\x89PNG\x00\xff"
    image.write_bytes(blob)
    script = base / "scripts" / "run.sh"
    script.chmod(0o755)
    original = script.stat()
    res = json.loads(
        skill_manage_tool(source=source, name="manual", action="patch", old_string="before", new_string="after")
    )
    assert res["success"], res
    assert "after" in source.get_skill("manual").content
    assert image.read_bytes() == blob
    assert script.stat().st_ino == original.st_ino
    assert script.stat().st_mode == original.st_mode
    res = json.loads(
        skill_manage_tool(
            source=source, name="manual", action="write_file", file_path="scripts/run.sh", file_content="echo updated"
        )
    )
    assert res["success"]
    assert script.read_text() == "echo updated"
    assert script.stat().st_mode == original.st_mode
    res = json.loads(
        skill_manage_tool(source=source, name="manual", action="remove_file", file_path="references/readme.md")
    )
    assert res["success"], res
    assert source.get_skill_file("manual", "references/readme.md") is None
    assert not (base / "references/readme.md").exists()
    assert script.exists() and image.read_bytes() == blob


def test_body_only_edit_leaves_external_attachment_updates_intact(tmp_path: Path):
    source = DirectorySkillSource([tmp_path], writable_dir=tmp_path)
    source.save_skill(
        SkillDocument(
            "demo",
            "notes",
            "original",
            files={
                "references/a.md": "a",
                "references/b.md": "b",
            },
        )
    )
    stale = source.get_skill("demo")
    directory = tmp_path / "demo" / "references"
    (directory / "a.md").write_text("changed externally")
    (directory / "b.md").unlink()
    stale.content = "new body"
    source.save_skill(stale)
    assert source.get_skill("demo").files == {"references/a.md": "changed externally"}


@pytest.mark.parametrize("reverse", [False, True])
def test_directory_skill_category_conflicts_and_existing_nested_skills(tmp_path: Path, reverse):
    source = DirectorySkillSource([tmp_path], writable_dir=tmp_path)
    parent = SkillDocument("reports", "parent", "notes")
    child = SkillDocument("chart", "child", "child", category="reports")
    if reverse:
        source.save_skill(child)
        with pytest.raises(ValueError):
            source.save_skill(parent)
        assert source.get_skill("chart") is not None
        return
    source.save_skill(parent)
    with pytest.raises(ValueError):
        source.save_skill(child)
    preexisting = tmp_path / "reports" / "chart"
    preexisting.mkdir()
    (preexisting / "SKILL.md").write_text("---\nname: chart\ndescription: child\n---\ncontent")
    assert source.delete_skill("reports")
    assert source.get_skill("chart") is not None
    assert source.get_skill("reports") is None


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable bits")
def test_v4a_rollback_restores_mode(tmp_path: Path, monkeypatch):
    script = tmp_path / "script.sh"
    script.write_bytes(b"echo sample\r\n")
    script.chmod(0o751)
    original = files._atomic_write_text

    def fail_addition(path, content):
        if Path(path).name == "new.txt":
            raise OSError("simulated failure")
        original(path, content)

    monkeypatch.setattr(files, "_atomic_write_text", fail_addition)
    ctx = ToolExecutionContext(workspace_dir=str(tmp_path), approval_gate=ApprovalGate(ApprovalConfig(mode="auto")))
    r = json.loads(
        files.patch_tool(
            {
                "mode": "patch",
                "patch": "*** Begin Patch\n*** Delete File: script.sh\n*** Add File: new.txt\n+content\n*** End Patch",
            },
            ctx,
        )
    )
    assert "rolled back" in r["error"]
    assert script.read_bytes() == b"echo sample\r\n"
    assert script.stat().st_mode & 0o777 == 0o751


@pytest.mark.parametrize("use_pty", [False, True])
def test_terminal_environment_in_background(tmp_path: Path, use_pty):
    registry = ProcessRegistry()
    terminal = LocalTerminalBackend(
        TerminalConfig(env={"REVIEW_REGION": "west"}), cwd=str(tmp_path), process_registry=registry
    )
    ctx = ToolExecutionContext(
        terminal_backend=terminal, process_registry=registry, task_id="worker", workspace_dir=str(tmp_path)
    )
    try:
        for env, expected in (({}, "west"), ({"REVIEW_REGION": "east"}, "east")):
            cmd = {"command": 'echo "$REVIEW_REGION"', "env": env}
            fg = json.loads(terminal_tool(cmd, ctx))
            assert fg["output"].strip() == expected
            bg = json.loads(terminal_tool({**cmd, "background": True, "pty": use_pty}, ctx))
            end = registry.wait(bg["session_id"], timeout=3, caller_task_id=ctx.task_id)
            assert end["output"].strip() == expected
    finally:
        registry.cleanup()
        terminal.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("native_async", [True, False])
async def test_sync_and_async_gates_discard_late_callbacks(native_async):
    def delay(value):
        time.sleep(0.07)
        return value

    def wrap(value):
        async def answer(_req):
            await asyncio.sleep(0.07)
            return value

        return answer if native_async else lambda _req: delay(value)

    gate = ApprovalGate(ApprovalConfig(), handler=wrap(ApprovalDecision.allow_once()), handler_timeout=0.01)
    clarify = ClarifyGate(handler=wrap("ok"), handler_timeout=0.01)
    smart = SmartApprovalEvaluator(wrap("APPROVE"), timeout=0.01)
    args = ("review", "edit", "demo", "test")
    assert not gate.request_approval(*args).approved
    assert not (await gate.arequest_approval(*args)).approved
    assert clarify.ask("ok?").outcome == "error"
    assert (await clarify.aask("ok?")).outcome == "error"
    assert smart.evaluate("demo", "test").outcome == "escalate"
    assert (await smart.aevaluate("demo", "test")).outcome == "escalate"


@pytest.mark.asyncio
async def test_sync_tools_leave_async_loop_free_and_native_handlers_keep_loop():
    loop = asyncio.get_running_loop()
    done = threading.Event()
    registry = ToolRegistry()

    def wait(args):
        loop.call_soon_threadsafe(done.set)
        return {"ran": done.wait(0.5)}

    async def native(args):
        return {"same": asyncio.get_running_loop() is loop}

    registry.register("wait", "fixture", {}, wait)
    registry.register("native", "fixture", {}, native)
    executor = ToolExecutor(registry)
    assert json.loads(await executor.aexecute("wait"))["ran"]
    assert json.loads(await executor.aexecute("native"))["same"]


@pytest.mark.asyncio
@pytest.mark.parametrize("native_async", [True, False])
async def test_executor_deadlines_isolate_interrupts_and_bound_output(native_async):
    registry = ToolRegistry()

    def wait(args, ctx):
        ctx.interrupt_token.wait(0.3)
        return "late"

    async def native(args, ctx):
        await asyncio.sleep(0.3)
        return "late"

    registry.register("wait", "fixture", {}, native if native_async else wait, execution_timeout=0.02)
    registry.register("big", "fixture", {}, lambda args: "x" * 300, max_result_size_chars=32)
    registry.register(
        "media", "fixture", {}, lambda args: {"_multimodal": True, "content": ["x" * 100]}, max_result_size_chars=32
    )
    executor = ToolExecutor(registry)
    token = InterruptToken()
    ctx = ToolExecutionContext(interrupt_token=token)
    for res in (executor.execute_detailed("wait", {}, ctx), await executor.aexecute_detailed("wait", {}, ctx)):
        assert res.status == "error" and "timed out" in res.error.lower()
        assert not token.is_set()
        assert res.duration_ms < 250
    assert len(executor.execute("big")) <= 32
    assert len(await executor.aexecute("big")) <= 32
    media = await executor.aexecute_detailed("media")
    assert len(media.output) <= 32 and json.loads(media.output)["error"]
    hooks = HookRegistry()
    hooks.register("post_tool_call", lambda: {"result": "x" * 1000})
    assert len(await executor.aexecute("big", {}, ToolExecutionContext(hook_registry=hooks))) <= 32
