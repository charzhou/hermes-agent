"""Build isolated wheels and compare the pre-async revision against the worktree."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "b5f22745f8afc689ae468c08439d7c4697549210"


def wheel(source, output):
    output.mkdir()
    subprocess.run(
        ["maturin", "build", "--release", "--locked", "--offline", "-i", sys.executable, "-o", str(output)],
        cwd=source, check=True, stdout=sys.stderr,
    )
    package, = output.glob("*.whl")
    with zipfile.ZipFile(package) as archive:
        archive.extractall(output)
    return output


def run(package, name, *args):
    proc = subprocess.run(
        [sys.executable, "-B", str(ROOT / "benchmarks" / f"{name}.py"), *args],
        cwd=package, env={**os.environ, "PYTHONPATH": str(package)}, check=True, stdout=subprocess.PIPE, text=True,
    )
    lines = proc.stdout.splitlines()
    if name == "turns":
        assert lines[0].startswith("Native: True.")
        return [{"name": key, "ms": float(ms)} for key, ms in map(str.split, lines[1:])]
    return list(map(json.loads, lines))


def check_package(package, *, native):
    # Guard against an editable install shadowing a wheel or the Python control.
    subprocess.run(
        [sys.executable, "-B", "-c", (
            "from pathlib import Path\n"
            "from hermes_core import _accel\n"
            "assert Path(_accel.__file__).resolve().parent.parent == Path.cwd()\n"
            f"assert _accel.HAS_NATIVE is {native}\n"
        )],
        cwd=package, env={**os.environ, "PYTHONPATH": str(package)}, check=True,
    )


def compare(tmp):
    baseline = tmp / "baseline"
    baseline.mkdir()
    subprocess.run(["git", "archive", BASE, "-o", str(tmp / "source.tar")], cwd=ROOT, check=True)
    with tarfile.open(tmp / "source.tar") as archive:
        archive.extractall(baseline, filter="data")
    a, b = wheel(baseline, tmp / "a"), wheel(ROOT, tmp / "b")
    fallback = tmp / "fallback"
    shutil.copytree(b / "hermes_core", fallback / "hermes_core", ignore=shutil.ignore_patterns("*.so", "*.pyd"))
    for package in (a, b, fallback):
        check_package(package, native=package != fallback)
    replay = run(a, "replay")
    if not (replay == run(b, "replay") == run(fallback, "replay")):
        raise ValueError("Replay mismatch between baseline, worktree and Python fallback")
    data = {
        "baseline": BASE, "python": platform.python_version(), "os": sys.platform, "cpu": platform.machine(),
        "packages": {k: version(k) for k in ("openai", "anthropic", "google-genai", "httpx")},
        "replay": replay, "runs": {}, "admission": [],
    }
    for label, package, transport in (("a1", a, "sync"), ("b1", b, "async"), ("b2", b, "async"), ("a2", a, "sync")):
        print(f"Measuring {label} ({transport})", file=sys.stderr, flush=True)
        result = data["runs"][label] = {
            "concurrency": run(package, "concurrency", "--transport", transport, "--sessions", "1", "64", "128", "256"),
            "turns": run(package, "turns"), "history": run(package, "history"), "protocols": run(package, "protocols"),
        }
        if package == b:
            result["storage"] = run(package, "storage")
        else:
            # Separate the default thread-pool ceiling from HTTP transport cost.
            result["expanded_pool"] = run(
                a, "concurrency", "--transport", "sync", "--workers", "128", "--sessions", "128", "256",
            )
            for sample, control in zip(result["expanded_pool"], result["concurrency"][-2:], strict=True):
                if sample["requests"] != control["requests"]:
                    raise ValueError("Wire request mismatch in expanded thread pool benchmark")
        for test, field in (("protocols", "payload"), ("concurrency", "requests")):
            expected = data["runs"]["a1"][test]
            if [v[field] for v in result[test]] != [v[field] for v in expected]:
                raise ValueError(f"Wire request mismatch for {test} in {label}")
    print("Measuring host admission limits", file=sys.stderr, flush=True)
    for n in (0, 128, 96, 64, 64, 96, 128, 0):
        sample, = run(b, "concurrency", "--sessions", "256", "--active", str(n))
        if sample["requests"] != data["runs"]["a1"]["concurrency"][-1]["requests"]:
            raise ValueError("Wire request mismatch in admission benchmark")
        data["admission"].append(sample)
    return data


if __name__ == "__main__":
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("Run with Python assertions enabled")
    with tempfile.TemporaryDirectory() as directory:
        print(json.dumps(compare(Path(directory)), indent=2))
