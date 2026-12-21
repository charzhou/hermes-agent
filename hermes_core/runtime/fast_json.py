"""High-throughput JSON serialization helpers backed by ``orjson`` with stdlib fallback.

Preserves exact UTF-8 semantics, graceful ``default=str`` fallback, and stdlib
compatibility for non-string dict keys or custom formatting options.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

try:
    import orjson as _orjson
except ImportError:  # pragma: no cover - orjson is a bundled core dependency
    _orjson = None

__all__ = [
    "fast_dumps",
    "fast_dumps_bytes",
    "fast_dumps_canonical",
    "fast_loads",
]


# orjson silently converts integers outside its 64-bit range to floats.
_LONG_INTEGER = re.compile(r"[0-9]{19}")
_LONG_INTEGER_BYTES = re.compile(rb"[0-9]{19}")


def fast_loads(data: str | bytes | bytearray | memoryview) -> Any:
    """Decode JSON string/bytes via ``orjson`` (falls back to stdlib ``json.loads``)."""
    if isinstance(data, memoryview):
        data = data.tobytes()
    if _orjson is not None:
        # A JSON string cannot contain numeric tokens. SQLite stores plain message
        # text this way, so avoid a full second scan even for very long transcripts.
        if len(data) >= 19 and not (
            (type(data) is str and data.startswith('"'))
            or (type(data) is bytes and data.startswith(b'"'))
        ):
            pattern = _LONG_INTEGER if isinstance(data, str) else _LONG_INTEGER_BYTES
            if pattern.search(data):
                return json.loads(data)
        try:
            return _orjson.loads(data)
        except Exception:
            pass
    return json.loads(data)


def fast_dumps(
    obj: Any,
    *,
    sort_keys: bool = False,
    ensure_ascii: bool = False,
    default: Callable[[Any], Any] | None = None,
) -> str:
    """Encode *obj* to a compact UTF-8 JSON ``str`` (falls back to stdlib ``json.dumps``)."""
    if _orjson is not None and not ensure_ascii:
        opt = _orjson.OPT_SORT_KEYS if sort_keys else 0
        try:
            return _orjson.dumps(obj, option=opt, default=default).decode("utf-8")
        except TypeError:
            pass
    return json.dumps(
        obj,
        ensure_ascii=ensure_ascii,
        sort_keys=sort_keys,
        separators=(",", ":"),
        default=default,
    )


def fast_dumps_bytes(
    obj: Any,
    *,
    sort_keys: bool = False,
    default: Callable[[Any], Any] | None = None,
) -> bytes:
    """Encode *obj* directly to compact UTF-8 JSON ``bytes`` without intermediate ``str`` decode."""
    if _orjson is not None:
        opt = _orjson.OPT_SORT_KEYS if sort_keys else 0
        try:
            return _orjson.dumps(obj, option=opt, default=default)
        except TypeError:
            pass
    return json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=sort_keys,
        separators=(",", ":"),
        default=default,
    ).encode("utf-8")


def fast_dumps_canonical(obj: Any) -> str:
    """Encode *obj* with sorted keys and compact separators (matches ``json.dumps(..., separators=(',', ':'), sort_keys=True)``)."""
    if _orjson is not None:
        try:
            return _orjson.dumps(obj, option=_orjson.OPT_SORT_KEYS).decode("utf-8")
        except TypeError:
            pass
    return json.dumps(obj, separators=(",", ":"), sort_keys=True)
