"""Optional native Rust/PyO3 hot-path accelerator loader for ``hermes_core``.

Loads ``hermes_core._native`` when compiled and available; falls back cleanly to
``None`` (100% pure-Python implementations) on source-only installs.
Zero import-time side effects, zero threads, zero environment reads.
"""

from __future__ import annotations

from typing import Any

try:
    from hermes_core import _native as NATIVE  # type: ignore[attr-defined]
except ImportError:
    NATIVE: Any = None

HAS_NATIVE: bool = NATIVE is not None

__all__ = ["HAS_NATIVE", "NATIVE"]
