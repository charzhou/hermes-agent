"""PTY terminal-query responder, canonical line-discipline tracker, and ANSI stripping.

Harvested from Hermes's ``pty_query_responder.py``, ``process_registry_stdin.py``,
and ``utils/text.py`` with zero global mutable state: each PTY session owns its
own :class:`PtyQueryResponder` and :class:`PtyLineTracker` instances.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import threading
from dataclasses import dataclass, field
from typing import Any

try:
    import termios
except ImportError:  # Windows: pywinpty/ConPTY handles terminal queries and line discipline itself
    termios = None  # type: ignore[assignment]

__all__ = [
    "PtyLineTracker",
    "PtyQueryResponder",
    "pty_backend_available",
    "strip_ansi",
]

# ── ANSI stripping (full ECMA-48) ────────────────────────────────────────────

_ANSI_ESCAPE_RE = re.compile(
    r"\x1b"
    r"(?:"
    r"\[[\x30-\x3f]*[\x20-\x2f]*[\x40-\x7e]"  # CSI sequence
    r"|\][\s\S]*?(?:\x07|\x1b\\)"  # OSC (BEL or ST terminator)
    r"|[PX^_][\s\S]*?(?:\x1b\\)"  # DCS/SOS/PM/APC strings
    r"|[\x20-\x2f]+[\x30-\x7e]"  # nF escape sequences
    r"|[\x30-\x7e]"  # Fp/Fe/Fs single-byte
    r")"
    r"|\x9b[\x30-\x3f]*[\x20-\x2f]*[\x40-\x7e]"  # 8-bit CSI
    r"|\x9d[\s\S]*?(?:\x07|\x9c)"  # 8-bit OSC
    r"|[\x80-\x9f]",  # Other 8-bit C1 controls
    re.DOTALL,
)
_HAS_ESCAPE = re.compile(r"[\x1b\x80-\x9f]")


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences; clean text passes through unchanged (fast path)."""
    if not text or not _HAS_ESCAPE.search(text):
        return text
    return _ANSI_ESCAPE_RE.sub("", text)


def pty_backend_available() -> bool:
    """Return True when the platform's optional PTY library is importable."""
    module_name = "winpty" if sys.platform == "win32" else "ptyprocess"
    return importlib.util.find_spec(module_name) is not None


# ── Blocking terminal-query responder (POSIX PTY) ────────────────────────────

_ESC = 0x1B
# DEC private-mode queries carry a numeric mode of bounded length; anything
# longer is not a query we answer (and is passed through untouched).
_MAX_MODE_DIGITS = 10
# Longest handled sequence: ESC [ ? <digits> $ p
_MAX_QUERY_BYTES = _MAX_MODE_DIGITS + 5


class PtyQueryResponder:
    """Incremental scanner for blocking ANSI terminal queries in a PTY stream.

    Programs running inside a headless PTY sometimes probe their terminal with
    device status reports (``ESC[5n``), window-size queries (``ESC[18t``),
    cursor-position reports (``ESC[6n``), or DEC private-mode queries
    (``ESC[?<mode>$p``). Without an emulator on the master side, those programs
    block forever or leak raw query bytes into captured output.

    Feed raw output chunks through :meth:`process`; it returns
    ``(output_bytes, response_bytes)`` with handled queries stripped and bounded
    answers produced to write back to the PTY. Call :meth:`flush` at EOF to
    recover any incomplete trailing escape sequence.
    """

    def __init__(self, rows: int = 24, cols: int = 80) -> None:
        self._query_responses: tuple[tuple[bytes, bytes], ...] = (
            # Device status report: terminal operating normally.
            (b"\x1b[5n", b"\x1b[0n"),
            # Window-size query: report the PTY's row/col text area.
            (b"\x1b[18t", b"\x1b[8;%d;%dt" % (rows, cols)),
            # Cursor-position report: row 1, column 1.
            (b"\x1b[6n", b"\x1b[1;1R"),
        )
        self._pending = bytearray()

    def process(self, data: bytes) -> tuple[bytes, bytes]:
        """Scan ``data``; return ``(output_bytes, response_bytes)``."""
        if not self._pending and _ESC not in data:
            return data, b""

        output = bytearray()
        responses = bytearray()
        pending = self._pending

        for byte in data:
            if not pending and byte != _ESC:
                output.append(byte)
                continue

            if byte == _ESC:
                # A fresh ESC aborts any partial sequence — flush it through.
                output += pending
                pending.clear()
            pending.append(byte)

            if (
                len(pending) == 1
                or bytes(pending) == b"\x1b["
                or (
                    pending[1] == ord("[")
                    and not (0x40 <= byte <= 0x7E)
                    and len(pending) < _MAX_QUERY_BYTES
                )
            ):
                # Still accumulating a possible query.
                continue

            seq = bytes(pending)
            matched = False
            for query, response in self._query_responses:
                if seq == query:
                    responses += response
                    matched = True
                    break
            if not matched:
                mode = seq[3:-2]
                if (
                    seq.startswith(b"\x1b[?")
                    and seq.endswith(b"$p")
                    and 0 < len(mode) <= _MAX_MODE_DIGITS
                    and mode.isdigit()
                ):
                    # DEC private-mode query: report mode as unrecognized.
                    responses += b"\x1b[?" + mode + b";0$y"
                else:
                    # Not a handled query — pass the sequence through.
                    output += pending
            pending.clear()

        return bytes(output), bytes(responses)

    def flush(self) -> bytes:
        """Return any incomplete trailing sequence held back by the scanner."""
        tail = bytes(self._pending)
        self._pending.clear()
        return tail


# ── Per-PTY canonical-mode input & EOF tracker ───────────────────────────────


def _line_attrs(pty: Any) -> list[Any] | None:
    """Return the PTY's termios attributes, or ``None`` when unavailable."""
    if termios is None:
        return None
    try:
        return termios.tcgetattr(pty.fd)
    except (termios.error, OSError, AttributeError, ValueError, TypeError):
        return None


def _cc(cc: Any, index_name: str) -> int | None:
    index = getattr(termios, index_name, None)
    value = cc[index] if index is not None and index < len(cc) else None
    value = value[0] if isinstance(value, bytes) else value
    return value or None  # 0 is _POSIX_VDISABLE


def _map_cr_nl(t: Any, iflag: int, c: int) -> int | None:
    if c == 13 and iflag & t.IGNCR:
        return None
    if c == 13 and iflag & t.ICRNL:
        return 10
    return 13 if c == 10 and iflag & t.INLCR else c


def _erase_char(line: bytearray, _c: int | None, utf8: bool) -> None:
    while utf8 and line and line[-1] & 0xC0 == 0x80:  # IUTF8: erase the whole character
        line.pop()
    if line:
        line.pop()


def _erase_word_linux(line: bytearray, _c: int | None, utf8: bool) -> None:
    """Linux n_tty WERASE: erase back over non-word characters, then the word."""
    seen_word = False
    while line:
        start = len(line) - 1
        while utf8 and start > 0 and line[start] & 0xC0 == 0x80:
            start -= 1
        if utf8 and line[start] & 0xC0 == 0x80:
            return
        c = line[start]
        if c < 0x80 and (chr(c).isalnum() or c == 0x5F) or c >= 0xC0 and c not in (0xD7, 0xF7):
            seen_word = True
        elif seen_word:
            return
        del line[start:]


def _erase_word_bsd(line: bytearray, _c: int | None, _utf8: bool) -> None:
    """BSD/macOS VWERASE without ALTWERASE: erase back over blanks, then to previous space/tab."""
    while line and line[-1] in b" \t":
        line.pop()
    while line and line[-1] not in b" \t":
        line.pop()


def _erase_word(line: bytearray, c: int | None, utf8: bool) -> None:
    if sys.platform.startswith("linux"):
        _erase_word_linux(line, c, utf8)
    else:
        _erase_word_bsd(line, c, utf8)


_EDITS = {
    "add": lambda line, c, _utf8: line.append(c),
    "end": lambda line, _c, _utf8: line.clear(),
    "kill": lambda line, _c, _utf8: line.clear(),
    "skip": lambda _line, _c, _utf8: None,
    "erase": _erase_char,
    "werase": _erase_word,
}


def _control_actions(t: Any, iflag: int, lflag: int, cc: Any) -> dict[int, str]:
    """Map control bytes to canonical line-discipline edits (n_tty precedence)."""
    rows = [("VEOF", "end"), ("VEOL", "end"), ("VKILL", "kill"), ("VERASE", "erase")]
    if lflag & t.IEXTEN:
        rows += [("VEOL2", "end"), ("VWERASE", "werase"), ("VLNEXT", "lnext")]
    if lflag & t.ISIG:
        rows += [(name, "skip" if lflag & t.NOFLSH else "kill") for name in ("VINTR", "VQUIT", "VSUSP")]
    if iflag & t.IXON:
        rows += [("VSTART", "skip"), ("VSTOP", "skip")]
    actions: dict[int, str] = {10: "end"}
    for name, action in rows:
        if (value := _cc(cc, name)) is not None:
            actions[value] = action
    return actions


def _canonical_feed(line: bytearray, raw: bytes, attrs: list[Any], literal: bool) -> bool:
    """Replay ``raw`` through POSIX canonical input processing; return updated lnext state."""
    t = termios
    if t is None:
        return False
    iflag, lflag = attrs[0], attrs[3]
    actions = _control_actions(t, iflag, lflag, attrs[6])
    utf8 = bool(iflag & getattr(t, "IUTF8", 0))
    for c in raw:
        if iflag & t.ISTRIP:
            c &= 0x7F
        if literal:
            literal = False
            line.append(c)
            continue
        mapped = _map_cr_nl(t, iflag, c)
        action = "skip" if mapped is None else actions.get(mapped, "add")
        if action == "lnext":
            literal = True
        else:
            _EDITS[action](line, mapped, utf8)
    return literal


@dataclass
class PtyLineTracker:
    """Per-session POSIX PTY input/EOF tracker.

    In POSIX canonical mode, a single Ctrl-D (EOF) at the start of an empty line
    makes ``read()`` return 0, whereas after a partial line it flushes pending
    bytes and a second Ctrl-D reports EOF. Tracking writes per-session avoids any
    process-global PTY registry.
    """

    _lock: threading.Lock = field(default_factory=threading.Lock)
    _line: bytearray | None = field(default_factory=bytearray)
    _lnext: bool = False

    def write(self, pty: Any, raw: bytes) -> None:
        """Write ``raw`` to a POSIX PTY and replay it through its current line discipline."""
        with self._lock:
            pty.write(raw)
            self._record_write(pty, raw)

    def send_eof(self, pty: Any) -> None:
        """Send as many EOFs as the canonical edit buffer needs to report end-of-input."""
        with self._lock:
            for _ in range(self._eofs_needed(pty)):
                pty.sendeof()
            if self._line is not None:
                self._line = bytearray()
                self._lnext = False

    def _record_write(self, pty: Any, raw: bytes) -> None:
        if not raw or termios is None:
            return
        attrs = _line_attrs(pty)
        line, literal = self._line, self._lnext
        if attrs is None:
            line, literal = None, False
        elif not attrs[3] & termios.ICANON:
            line, literal = bytearray(), False
        elif line is not None:
            literal = _canonical_feed(line, raw, attrs, literal)
        self._line, self._lnext = line, literal

    def _eofs_needed(self, pty: Any) -> int:
        if termios is None or (not self._line and not self._lnext):
            return 1
        attrs = _line_attrs(pty)
        if attrs is None or not attrs[3] & termios.ICANON:
            return 1
        return 3 if self._lnext else 2
