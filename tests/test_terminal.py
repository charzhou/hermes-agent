"""Tests for ``hermes_core.terminal_backends`` (local backend, process registry, pluggable factory)."""

from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import psutil
import pytest
from hermes_core.config import TerminalConfig
from hermes_core.runtime.context import InterruptToken
from hermes_core.terminal_backends import (
    CommandResult,
    LocalTerminalBackend,
    ProcessRegistry,
    TerminalBackend,
    TerminalBackendFactory,
    create_terminal_backend,
)


def _pid_alive_non_zombie(pid: int) -> bool:
    try:
        proc = psutil.Process(pid)
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


class TestLocalTerminalBackend:
    def test_foreground_execution_cwd_and_truncation(self, tmp_path: Path) -> None:
        cfg = TerminalConfig(backend="local", timeout_seconds=10.0, max_output_chars=200)
        reg = ProcessRegistry(daemon_term_grace_seconds=0.3)
        backend = LocalTerminalBackend(cfg, cwd=str(tmp_path), process_registry=reg)
        try:
            res = backend.execute("pwd && echo hello_world && echo err_line >&2")
            assert res.exit_code == 0
            assert not res.timed_out
            assert not res.interrupted
            assert str(tmp_path.resolve()) in res.output
            assert "hello_world" in res.output
            assert "err_line" in res.output

            # Truncation bound
            big = backend.execute("python3 -c \"print('A' * 2000)\"")
            assert big.exit_code == 0
            assert big.truncated is True
            assert len(big.output) <= 400
        finally:
            backend.cleanup()
            reg.cleanup()

    def test_explicit_env_only_never_leaks_host_secrets(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("FAKE_HOST_SECRET", "super-secret-host-value-999")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-host-leak-1234567890")
        monkeypatch.setenv("HERMES_HOME", "/tmp/should-not-leak")

        cfg = TerminalConfig(
            backend="local",
            env={"EXPLICIT_APP_VAR": "caller_injected_ok"},
        )
        reg = ProcessRegistry(daemon_term_grace_seconds=0.2)
        backend = LocalTerminalBackend(cfg, cwd=str(tmp_path), process_registry=reg)
        try:
            res = backend.execute("env")
            assert res.exit_code == 0
            assert "EXPLICIT_APP_VAR=caller_injected_ok" in res.output
            assert "FAKE_HOST_SECRET" not in res.output
            assert "super-secret-host-value-999" not in res.output
            assert "OPENAI_API_KEY" not in res.output
            assert "sk-host-leak-1234567890" not in res.output
            assert "HERMES_HOME" not in res.output
        finally:
            backend.cleanup()
            reg.cleanup()

    def test_timeout_and_interrupt_token(self, tmp_path: Path) -> None:
        cfg = TerminalConfig(backend="local", timeout_seconds=10.0)
        reg = ProcessRegistry(daemon_term_grace_seconds=0.2)
        backend = LocalTerminalBackend(cfg, cwd=str(tmp_path), process_registry=reg)
        try:
            timed = backend.execute("sleep 15", timeout=0.4)
            assert timed.timed_out is True
            assert timed.exit_code != 0

            token = InterruptToken()

            def _trigger() -> None:
                time.sleep(0.25)
                token.cancel("user_stop")

            t = threading.Thread(target=_trigger, daemon=True)
            t.start()
            started = time.monotonic()
            interrupted = backend.execute("sleep 15", timeout=10.0, interrupt_token=token)
            elapsed = time.monotonic() - started
            t.join(timeout=2)
            assert interrupted.interrupted is True
            assert elapsed < 5.0
        finally:
            backend.cleanup()
            reg.cleanup()


class TestProcessRegistry:
    def test_per_instance_isolation_and_stdin_log(self, tmp_path: Path) -> None:
        reg_a = ProcessRegistry(daemon_term_grace_seconds=0.2)
        reg_b = ProcessRegistry(daemon_term_grace_seconds=0.2)
        try:
            sess_a = reg_a.spawn_local("sleep 30", cwd=str(tmp_path), task_id="agent-a")
            proc_b = subprocess.Popen(
                ["bash", "-c", "read line && echo GOT:$line"],
                cwd=str(tmp_path),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            sess_b = reg_b.adopt_local(
                proc_b,
                command="read line && echo GOT:$line",
                cwd=str(tmp_path),
                task_id="agent-b",
            )
            assert reg_b.get(sess_a.id) is None
            assert reg_a.get(sess_b.id) is None

            # Killing everything in reg_a must NOT affect reg_b
            reg_a.kill_all()
            assert reg_a.count_running() == 0
            assert reg_b.get(sess_b.id) is not None

            sub = reg_b.submit_stdin(sess_b.id, "enterprise_ping")
            assert sub["status"] == "ok"
            waited = reg_b.wait(sess_b.id, timeout=5.0)
            assert waited["status"] == "exited"
            assert waited["exit_code"] == 0
            log = reg_b.read_log(sess_b.id)
            assert "GOT:enterprise_ping" in log["output"]
        finally:
            reg_a.cleanup()
            reg_b.cleanup()

    def test_parent_first_process_tree_cleanup_kills_descendants_and_sigterm_trapper(
        self,
        tmp_path: Path,
    ) -> None:
        reg = ProcessRegistry(daemon_term_grace_seconds=0.25)
        pid_file = tmp_path / "child.pid"
        try:
            # 1. Parent + grandchild sleep
            sess = reg.spawn_local(
                f"sleep 30 & echo $! > {pid_file}; wait",
                cwd=str(tmp_path),
                task_id="tree-test",
            )
            deadline = time.monotonic() + 3.0
            while not pid_file.is_file() or not pid_file.read_text(encoding="utf-8").strip():
                assert time.monotonic() < deadline, "Grandchild PID file was not written"
                time.sleep(0.05)
            child_pid = int(pid_file.read_text(encoding="utf-8").strip())
            assert _pid_alive_non_zombie(child_pid)

            res = reg.kill_process(sess.id)
            assert res["status"] == "killed"
            # Wait briefly for kernel reap
            reap_deadline = time.monotonic() + 2.0
            while _pid_alive_non_zombie(child_pid) and time.monotonic() < reap_deadline:
                time.sleep(0.05)
            assert not _pid_alive_non_zombie(child_pid), f"Orphaned grandchild PID {child_pid} survived kill"

            # 2. SIGTERM-ignoring process escalates to SIGKILL and reports killed
            trapper = reg.spawn_local("trap '' TERM; sleep 30", cwd=str(tmp_path), task_id="trap-test")
            time.sleep(0.25)
            trap_res = reg.kill_process(trapper.id)
            assert trap_res["status"] == "killed"
        finally:
            reg.cleanup()

    def test_ownership_transfer_for_subagent_handoff(self, tmp_path: Path) -> None:
        reg = ProcessRegistry(daemon_term_grace_seconds=0.2)
        try:
            sess = reg.spawn_local("sleep 30", cwd=str(tmp_path), task_id="child-1", owner_task_id="child-1")
            assert [s.id for s in reg.running_owned_by("child-1")] == [sess.id]
            out = reg.transfer_ownership(sess.id, from_owner="child-1", to_owner="parent-1", to_task_id="parent-1")
            assert out is not None and out.owner_task_id == "parent-1"
            assert reg.running_owned_by("child-1") == []
            assert [s.id for s in reg.running_owned_by("parent-1")] == [sess.id]

            # Cleanup of child-1 must NOT kill handed-off process now owned by parent-1
            reg.cleanup(task_id="child-1")
            assert reg.get(sess.id) is not None and not reg.get(sess.id).exited  # type: ignore[union-attr]
        finally:
            reg.cleanup()


class TestTerminalBackendFactory:
    def test_per_instance_custom_backend_registration_and_backend_options(self, tmp_path: Path) -> None:
        factory_a = TerminalBackendFactory()
        factory_b = TerminalBackendFactory()

        class _K8sSandboxBackend(TerminalBackend):
            is_local = False
            is_ephemeral_sandbox = True

            def __init__(self, cfg: TerminalConfig, reg: ProcessRegistry | None = None, **kw: Any) -> None:
                super().__init__(cwd=kw.get("cwd") or "/workspace", process_registry=reg)
                self.backend_options = dict(cfg.backend_options)
                self.task_id = kw.get("task_id")

            @property
            def name(self) -> str:
                return "k8s"

            def _run_bash(self, cmd_string: str, **kwargs: Any) -> Any:
                raise NotImplementedError

            def execute(self, command: str, **kwargs: Any) -> CommandResult:
                return CommandResult(output=f"k8s:{self.backend_options.get('namespace')}:{command}", exit_code=0)

            def cleanup(self) -> None:
                return None

        factory_a.register("k8s", lambda cfg, reg, **kw: _K8sSandboxBackend(cfg, reg, **kw))

        assert factory_a.has("local")
        assert factory_a.has("k8s")
        assert not factory_b.has("k8s")

        k8s_cfg = TerminalConfig(
            backend="k8s",
            backend_options={"namespace": "enterprise-sandboxes", "pod_cpu": "2"},
        )
        backend = create_terminal_backend(k8s_cfg, factory=factory_a, cwd="/workspace", task_id="sess-42")
        assert isinstance(backend, _K8sSandboxBackend)
        assert backend.cwd == "/workspace"
        assert backend.is_local is False
        assert backend.is_ephemeral_sandbox is True
        assert backend.backend_options == {"namespace": "enterprise-sandboxes", "pod_cpu": "2"}
        assert backend.task_id == "sess-42"
        res = backend.execute("echo hi")
        assert res.output == "k8s:enterprise-sandboxes:echo hi"

        # Unregistered custom backend (and removed legacy docker/ssh names) raise actionable ValueError
        for unknown in ("k8s", "docker", "ssh"):
            with pytest.raises(ValueError, match="TerminalBackendFactory|Unknown terminal backend"):
                create_terminal_backend(TerminalConfig(backend=unknown), factory=factory_b)


class TestPhase4And5TerminalRegressions:
    """Regression suite for hardened local backend, ProcessRegistry, and subagent isolation."""

    def test_local_is_not_ephemeral_sandbox(self, tmp_path: Path) -> None:
        # SEC-H2: Local backend is never an ephemeral sandbox
        local = LocalTerminalBackend(TerminalConfig(backend="local"), cwd=str(tmp_path))
        try:
            assert local.is_local is True
            assert local.is_ephemeral_sandbox is False
        finally:
            local.cleanup()

    def test_process_registry_owner_authorization_and_posix_reader_cleanup(self, tmp_path: Path) -> None:
        # SEC-M1 + CONC-M5: Cross-owner process ops return not_found; POSIX kill joins reader before closing stdout
        reg = ProcessRegistry(daemon_term_grace_seconds=0.2)
        try:
            sess = reg.spawn_local("sleep 30", cwd=str(tmp_path), task_id="tenant-a", owner_task_id="tenant-a")
            prefix = sess.id[:8]

            # Cross-owner denied uniformly (both full ID and prefix)
            assert reg.get(sess.id, caller_task_id="tenant-b") is None
            assert reg.get(prefix, caller_task_id="tenant-b") is None
            assert reg.poll(sess.id, caller_task_id="tenant-b")["status"] == "not_found"
            assert reg.read_log(sess.id, caller_task_id="tenant-b")["status"] == "not_found"
            assert reg.wait(sess.id, timeout=0.1, caller_task_id="tenant-b")["status"] == "not_found"
            assert reg.write_stdin(sess.id, "x", caller_task_id="tenant-b")["status"] == "not_found"
            assert reg.submit_stdin(sess.id, "x", caller_task_id="tenant-b")["status"] == "not_found"
            assert reg.close_stdin(sess.id, caller_task_id="tenant-b")["status"] == "not_found"
            assert reg.kill_process(sess.id, caller_task_id="tenant-b")["status"] == "not_found"
            assert reg.list_sessions(caller_task_id="tenant-b") == []

            # Owning task_id or explicit allowed_owner_ids succeeds
            assert reg.poll(sess.id, caller_task_id="tenant-a")["status"] == "running"
            assert len(reg.list_sessions(allowed_owner_ids=["tenant-a"])) == 1

            # CONC-M5: POSIX kill joins _reader_thread cleanly before closing stdout
            res = reg.kill_process(sess.id, caller_task_id="tenant-a")
            assert res["status"] == "killed"
            if sess._reader_thread is not None:
                assert not sess._reader_thread.is_alive()

            # Clean exit before kill preserves exit_code=0
            fast = reg.spawn_local("echo done", cwd=str(tmp_path), task_id="tenant-a")
            waited = reg.wait(fast.id, timeout=3.0, caller_task_id="tenant-a")
            assert waited["status"] == "exited"
            assert waited["exit_code"] == 0
        finally:
            reg.cleanup()

    def test_local_home_isolation_and_sensitive_env_scrubbing(self, tmp_path: Path) -> None:
        # SEC-M4: Local defaults POSIX HOME to isolated cwd (not host pwd home) and scrubs sensitive env
        from hermes_core.terminal_backends.local import _resolve_default_home, build_minimal_env

        real_home = _resolve_default_home()
        env_default = build_minimal_env(
            {"SAFE_VAR": "ok", "OPENAI_API_KEY": "sk-should-be-scrubbed"},
            cwd=str(tmp_path),
        )
        assert env_default["HOME"] == str(tmp_path)
        assert env_default["HOME"] != real_home
        assert "SAFE_VAR" in env_default
        assert "OPENAI_API_KEY" not in env_default

        env_host_home = build_minimal_env({}, cwd=str(tmp_path), allow_host_home=True)
        assert env_host_home["HOME"] == real_home

    def test_clone_for_subagent_isolates_cwd_and_snapshot(self, tmp_path: Path) -> None:
        # CONC-H5: Subagent clone has isolated cwd and snapshot without mutating or tearing down parent
        sub_dir = tmp_path / "child_dir"
        sub_dir.mkdir()
        parent = LocalTerminalBackend(TerminalConfig(backend="local"), cwd=str(tmp_path))
        child = parent.clone_for_subagent("sub-task-1")
        try:
            res_c = child.execute(f"cd {sub_dir} && pwd")
            assert res_c.exit_code == 0
            assert str(sub_dir.resolve()) in res_c.output
            assert Path(parent.cwd).resolve() == tmp_path.resolve()
            assert child._ensure_snapshot_path() != parent._ensure_snapshot_path()

            # Cleaning up child must NOT break parent
            child.cleanup()
            res_p = parent.execute("pwd")
            assert res_p.exit_code == 0
            assert str(tmp_path.resolve()) in res_p.output
        finally:
            parent.cleanup()

