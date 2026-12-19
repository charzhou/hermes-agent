"""Fuzzy find-and-replace and V4A multi-file patch engine.

Harvested from Hermes's file patching subsystem into a pure, stateless Python 3.14
module with zero global state or legacy dependencies.

Provides:
- 9+ ordered fuzzy matching strategies (exact, line_trimmed, whitespace_normalized,
  indentation_flexible, escape_normalized, trimmed_boundary, unicode_normalized,
  whitespace_collapsed, block_anchor, context_aware)
- Escape-drift auto-correction and verification
- ``read_file`` line-number gutter (``N|``) stripping recovery
- Per-line local line-ending preservation (CRLF / LF / mixed files)
- "Did you mean?" closest-line diagnostic hints
- V4A patch parser (``parse_v4a_patch``) and two-phase transactional applier
  (``apply_v4a_operations``)
"""

from __future__ import annotations

import bisect
import contextlib
import difflib
import inspect
import ntpath
import os
import posixpath
import re
import sys
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from enum import Enum
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Optional, Sequence

from hermes_core._accel import NATIVE as _NATIVE

Span = tuple[int, int]
KeepEndings = bool | list[Optional[int]]


# ---------------------------------------------------------------------------
# Result dataclasses & line-ending / BOM helpers
# ---------------------------------------------------------------------------

@dataclass
class PatchResult:
    """Result from applying a single-file or multi-file patch."""

    success: bool = False
    diff: str = ""
    files_modified: list[str] = field(default_factory=list)
    files_created: list[str] = field(default_factory=list)
    files_deleted: list[str] = field(default_factory=list)
    lint: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    no_change: bool = False
    note: Optional[str] = None
    strategy: Optional[str] = None
    match_count: int = 0

    _DICT_FIELDS = (
        "diff",
        "files_modified",
        "files_created",
        "files_deleted",
        "lint",
        "error",
    )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"success": self.success}
        if self.no_change:
            result["no_change"] = True
        if self.note:
            result["note"] = self.note
        if self.strategy:
            result["strategy"] = self.strategy
        for key in self._DICT_FIELDS:
            value = getattr(self, key)
            if value:
                result[key] = value
        return result


_UTF8_BOM = "\ufeff"
_LF_LINE_RE = re.compile(r"[^\n]*\n|[^\n]+")
_LINE_MATCH_LIMIT = 20_000


def strip_bom(text: str) -> tuple[str, bool]:
    """Return ``(text_without_leading_bom, had_bom)``."""
    if text and text.startswith(_UTF8_BOM):
        return text[len(_UTF8_BOM):], True
    return text, False


def detect_line_ending(sample: str) -> Optional[str]:
    """Dominant line ending of *sample* (``\\r\\n`` or ``\\n``), or None."""
    head = sample[:4096] if sample else ""
    if "\r\n" in head:
        return "\r\n"
    if "\n" in head:
        return "\n"
    return None


def normalize_line_endings(text: str, target: str) -> str:
    """Convert every line ending (CRLF, lone CR, LF) in *text* to *target*."""
    lf_normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if target == "\n":
        return lf_normalized
    if target == "\r\n":
        return lf_normalized.replace("\n", "\r\n")
    return text


def _split_line_ending(line: str) -> tuple[str, str]:
    if line.endswith("\r\n"):
        return line[:-2], "\r\n"
    if line.endswith("\n"):
        return line[:-1], "\n"
    return line, ""


def _ending_of_line_at(text: str, index: int) -> Optional[str]:
    newline = text.find("\n", index)
    if newline == -1:
        newline = text.rfind("\n", 0, index)
    if newline == -1:
        return None
    return "\r\n" if newline and text[newline - 1] == "\r" else "\n"


def _keep_paired_line_endings(
    old: list[tuple[str, str]],
    new: list[tuple[str, str]],
    kept_lines: Sequence[Optional[int]],
    fallback: Optional[str],
) -> str:
    out: list[str] = []
    after, landed = 0, 0
    anchors = (k for k in kept_lines if k is not None)
    gap_end = next(anchors, len(old))
    for (body, ending), i in zip(new, kept_lines):
        if i is not None:
            gap_end = next(anchors, len(old))
            after, landed, body = i + 1, 0, old[i][0]
        if i is not None and bool(old[i][1]) == bool(ending):
            ending = old[i][1]
        elif ending:
            near = i if i is not None else min(after + landed, max(after, gap_end - 1))
            ending = next(
                (old[k][1] for k in (near, near - 1) if 0 <= k < len(old) and old[k][1]),
                fallback or ending,
            )
        landed += i is None
        out.append(body + ending)
    return "".join(out)


def _keep_untouched_line_endings(
    original: str,
    edited: str,
    fallback: Optional[str],
    kept_lines: Optional[Sequence[Optional[int]]] = None,
) -> str:
    old = [_split_line_ending(line) for line in _LF_LINE_RE.findall(original)]
    new = [_split_line_ending(line) for line in _LF_LINE_RE.findall(edited)]
    if (
        kept_lines is not None
        and len(kept_lines) == len(new)
        and all(
            i is None or (0 <= i < len(old) and old[i][0].strip() == new[j][0].strip())
            for j, i in enumerate(kept_lines)
        )
    ):
        return _keep_paired_line_endings(old, new, kept_lines, fallback)

    shortest = min(len(old), len(new))
    head = 0
    while head < shortest and old[head][0] == new[head][0]:
        head += 1
    tail = 0
    while tail < shortest - head and old[-1 - tail][0] == new[-1 - tail][0]:
        tail += 1
    old_end, new_end = len(old) - tail, len(new) - tail
    blocks: list[tuple[str, int, int, int, int]] = [("equal", 0, head, 0, head)]
    by_position = ("span", head, old_end, head, new_end)
    if max(old_end, new_end) - head > _LINE_MATCH_LIMIT:
        blocks.append(by_position)
    else:
        old_span = [body for body, _ in old[head:old_end]]
        new_span = [body for body, _ in new[head:new_end]]
        opcodes = difflib.SequenceMatcher(None, old_span, new_span).get_opcodes()
        matched = sum(i2 - i1 for tag, i1, i2, _j1, _j2 in opcodes if tag == "equal")
        in_place = sum(a == b for a, b in zip(old_span, new_span))
        if len(old_span) == len(new_span) and in_place >= matched:
            blocks.append(by_position)
        else:
            blocks += [
                (tag, i1 + head, i2 + head, j1 + head, j2 + head)
                for tag, i1, i2, j1, j2 in opcodes
            ]
    blocks.append(("equal", old_end, len(old), new_end, len(new)))

    def ending_near(index: int) -> str:
        for i in (index, index - 1):
            if 0 <= i < len(old) and old[i][1]:
                return old[i][1]
        return fallback or ""

    out: list[str] = []
    for tag, i1, i2, j1, j2 in blocks:
        if tag == "delete":
            continue
        for offset, (body, ending) in enumerate(new[j1:j2]):
            at = i1 + offset
            same_line = tag == "equal" or (tag == "span" and at < i2 and old[at][0] == body)
            if same_line and bool(old[at][1]) == bool(ending):
                ending = old[at][1]
            elif ending:
                near = at if tag == "equal" else min(at, i2 - 1) if tag == "span" else i1
                ending = ending_near(near) or ending
            out.append(body + ending)
    return "".join(out)


def _with_local_line_endings(
    content: str,
    start: int,
    end: int,
    replacement: str,
    kept_lines: Optional[Sequence[Optional[int]]] = None,
) -> str:
    if end > start and content[end - 1 : end + 1] == "\r\n":
        return _with_local_line_endings(content, start, end + 1, replacement + "\n", kept_lines)[:-1]
    if kept_lines is None and "\n" not in replacement:
        return replacement
    region = content[start:end]
    newline = -1 if region.endswith("\n") else content.find("\n", end)
    if newline != -1:
        region += "\r\n" if newline > end and content[newline - 1] == "\r" else "\n"
    return _keep_untouched_line_endings(
        region, replacement, _ending_of_line_at(content, max(start, end - 1)), kept_lines
    )


def unified_diff(path: str, old: str, new: Optional[str]) -> str:
    """Compute a unified diff from ``a/<path>`` to ``b/<path>`` (or ``/dev/null`` on deletion)."""
    return "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            [] if new is None else new.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile="/dev/null" if new is None else f"b/{path}",
        )
    )


# ---------------------------------------------------------------------------
# Escape-drift auto-correction
# ---------------------------------------------------------------------------

_BACKSLASH_RUN_RE = re.compile(r"\\+")
_QUOTE_WITH_BACKSLASHES_RE = {q: re.compile(r"(\\*)" + q) for q in ("'", '"')}


class AmbiguousEscapeDriftError(ValueError):
    """Raised when replacement escapes cannot be distinguished from wire drift."""


def _halve_backslash_runs(s: str) -> str:
    return _BACKSLASH_RUN_RE.sub(lambda m: "\\" * (len(m.group(0)) // 2), s)


def _all_backslash_runs_even(s: str) -> bool:
    return all(len(run) % 2 == 0 for run in _BACKSLASH_RUN_RE.findall(s))


def maybe_correct_backslash_doubling(old_string: str, new_string: str, content: str) -> tuple[str, str]:
    """Halve a verified doubled anchor only when the replacement has no backslashes."""
    if "\\" not in old_string or old_string in content:
        return old_string, new_string
    if not _all_backslash_runs_even(old_string):
        return old_string, new_string

    halved_old = _halve_backslash_runs(old_string)
    if halved_old not in content:
        return old_string, new_string

    if "\\" in new_string:
        raise AmbiguousEscapeDriftError(
            "Escape-drift detected: halving old_string's backslashes matches the file, "
            "but correcting new_string could remove intentional backslashes. "
            "Re-read the file and resend old_string/new_string with their intended escaping."
        )
    return halved_old, new_string


def _strip_spurious_quote_escapes(s: str) -> str:
    return s.replace("\\'", "'").replace('\\"', '"')


def _quote_escapes_all_spurious(*strings: str) -> bool:
    for quote, pattern in _QUOTE_WITH_BACKSLASHES_RE.items():
        if not any("\\" + quote in s for s in strings):
            continue
        if any(len(m.group(1)) != 1 for s in strings for m in pattern.finditer(s)):
            return False
    return True


def maybe_correct_quote_escaping(old_string: str, new_string: str, content: str) -> tuple[str, str]:
    """Correct spurious backslash-before-quote wire drift verified against *content*."""
    has_quote_suspect = (
        ("\\'" in old_string and "\\'" in new_string)
        or ('\\"' in old_string and '\\"' in new_string)
    )
    if not has_quote_suspect or old_string in content:
        return old_string, new_string
    if not _quote_escapes_all_spurious(old_string, new_string):
        return old_string, new_string

    stripped_old = _strip_spurious_quote_escapes(old_string)
    if stripped_old not in content:
        return old_string, new_string

    unproven = [q for q in ("'", '"') if "\\" + q in new_string and "\\" + q not in old_string]
    if unproven:
        shown = " and ".join("\\" + q for q in unproven)
        raise AmbiguousEscapeDriftError(
            "Escape-drift detected: removing the spurious quote escapes in old_string matches "
            f"the file, but new_string also contains {shown}, which old_string gives no evidence "
            "for. Re-read the file and resend old_string/new_string with their intended escaping."
        )

    return stripped_old, _strip_spurious_quote_escapes(new_string)


def maybe_correct_escape_drift(
    old_string: str,
    new_string: str,
    content: str,
) -> tuple[str, str, Optional[str]]:
    """Apply verified escape-drift auto-correction before fuzzy matching."""
    corrected_old, corrected_new = maybe_correct_quote_escaping(old_string, new_string, content)
    if corrected_old != old_string:
        return (
            corrected_old,
            corrected_new,
            "escape-drift auto-corrected: stripped a spurious backslash before a quote/apostrophe "
            "in old_string/new_string (a JSON-double-escaping wire artifact) before matching.",
        )

    corrected_old, corrected_new = maybe_correct_backslash_doubling(old_string, new_string, content)
    if corrected_old != old_string:
        return (
            corrected_old,
            corrected_new,
            "escape-drift auto-corrected: halved doubled backslash runs in old_string "
            "before matching; new_string has no backslashes and was left unchanged.",
        )

    return old_string, new_string, None


# ---------------------------------------------------------------------------
# Fuzzy matching strategies
# ---------------------------------------------------------------------------

IDENTICAL_STRINGS_ERROR = (
    "No edit was applied because old_string and new_string are identical. "
    "Provide the existing text to replace in old_string and the changed "
    "replacement text in new_string."
)

UNICODE_MAP = {
    "\u201c": '"',
    "\u201d": '"',
    "\u2018": "'",
    "\u2019": "'",
    "\u2014": "--",
    "\u2013": "-",
    "\u2026": "...",
    "\u00a0": " ",
    "\u2212": "-",
    "\u2000": " ",
    "\u2001": " ",
    "\u2002": " ",
    "\u2003": " ",
    "\u2004": " ",
    "\u2005": " ",
    "\u2006": " ",
    "\u2007": " ",
    "\u2008": " ",
    "\u2009": " ",
    "\u200a": " ",
    "\u202f": " ",
    "\u205f": " ",
    "\u3000": " ",
}


def _unicode_normalize(text: str) -> str:
    for char, repl in UNICODE_MAP.items():
        text = text.replace(char, repl)
    return text


def _calculate_line_positions(
    content_lines: list[str], start_line: int, end_line: int, content_length: int
) -> Span:
    start_pos = sum(len(line) + 1 for line in content_lines[:start_line])
    end_pos = sum(len(line) + 1 for line in content_lines[:end_line]) - 1
    return start_pos, min(content_length, end_pos)


def _window_spans(
    content: str,
    content_lines: list[str],
    n: int,
    accept: Callable[[int], bool],
) -> list[Span]:
    return [
        _calculate_line_positions(content_lines, i, i + n, len(content))
        for i in range(len(content_lines) - n + 1)
        if accept(i)
    ]


def _match_transformed_lines(
    content: str,
    pattern: str,
    transform: Callable[[list[str]], list[str]],
) -> list[Span]:
    content_lines = content.split("\n")
    pattern_norm = transform(pattern.split("\n"))
    n = len(pattern_norm)
    return _window_spans(
        content,
        content_lines,
        n,
        lambda i: transform(content_lines[i : i + n]) == pattern_norm,
    )


def _strip_boundary(lines: list[str]) -> list[str]:
    lines = list(lines)
    lines[0] = lines[0].strip()
    if len(lines) > 1:
        lines[-1] = lines[-1].strip()
    return lines


def _build_orig_to_norm_map(original: str) -> list[int]:
    result: list[int] = []
    norm_pos = 0
    for char in original:
        result.append(norm_pos)
        repl = UNICODE_MAP.get(char)
        norm_pos += len(repl) if repl is not None else 1
    result.append(norm_pos)
    return result


def _invert_norm_map(orig_to_norm: list[int]) -> dict[int, int]:
    inverted: dict[int, int] = {}
    for orig_pos, norm_pos in enumerate(orig_to_norm[:-1]):
        inverted.setdefault(norm_pos, orig_pos)
    return inverted


def _norm_end_to_orig(orig_to_norm: list[int], orig_start: int, norm_end: int) -> int:
    orig_len = len(orig_to_norm) - 1
    orig_end = orig_start
    while orig_end < orig_len and orig_to_norm[orig_end] < norm_end:
        orig_end += 1
    return orig_end


def _map_positions_norm_to_orig(orig_to_norm: list[int], norm_matches: list[Span]) -> list[Span]:
    norm_to_orig_start = _invert_norm_map(orig_to_norm)
    results: list[Span] = []
    for norm_start, norm_end in norm_matches:
        if norm_start in norm_to_orig_start:
            orig_start = norm_to_orig_start[norm_start]
            results.append((orig_start, _norm_end_to_orig(orig_to_norm, orig_start, norm_end)))
    return results


def _map_normalized_positions(
    original: str, normalized: str, normalized_matches: list[Span]
) -> list[Span]:
    orig_to_norm: list[int] = []
    orig_idx = norm_idx = 0
    while orig_idx < len(original) and norm_idx < len(normalized):
        if original[orig_idx] == normalized[norm_idx]:
            orig_to_norm.append(norm_idx)
            orig_idx += 1
            norm_idx += 1
        elif original[orig_idx] in " \t" and normalized[norm_idx] == " ":
            orig_to_norm.append(norm_idx)
            orig_idx += 1
            if orig_idx < len(original) and original[orig_idx] not in " \t":
                norm_idx += 1
        else:
            orig_to_norm.append(norm_idx)
            orig_idx += 1
    orig_to_norm.extend([len(normalized)] * (len(original) - orig_idx))

    norm_to_orig_start: dict[int, int] = {}
    norm_to_orig_end: dict[int, int] = {}
    for orig_pos, norm_pos in enumerate(orig_to_norm):
        norm_to_orig_start.setdefault(norm_pos, orig_pos)
        norm_to_orig_end[norm_pos] = orig_pos

    original_matches: list[Span] = []
    for norm_start, norm_end in normalized_matches:
        if norm_start in norm_to_orig_start:
            orig_start = norm_to_orig_start[norm_start]
        else:
            orig_start = min(i for i, n in enumerate(orig_to_norm) if n >= norm_start)
        if norm_end - 1 in norm_to_orig_end:
            orig_end = norm_to_orig_end[norm_end - 1] + 1
        else:
            orig_end = orig_start + (norm_end - norm_start)
        if norm_end < len(normalized) and normalized[norm_end - 1] == " ":
            while orig_end < len(original) and original[orig_end] in " \t":
                orig_end += 1
        original_matches.append((orig_start, min(orig_end, len(original))))
    return original_matches


def _strategy_exact(content: str, pattern: str) -> list[Span]:
    """Strategy 1: exact, non-overlapping occurrences."""
    if _NATIVE is not None:
        return list(_NATIVE.find_exact_spans_fast(content, pattern))
    return [m.span() for m in re.finditer(re.escape(pattern), content)]


def _strategy_line_trimmed(content: str, pattern: str) -> list[Span]:
    """Strategy 2: strip each line before comparing."""
    if _NATIVE is not None:
        return list(_NATIVE.find_line_trimmed_spans_fast(content, pattern))
    return _match_transformed_lines(content, pattern, lambda ls: [line.strip() for line in ls])


def _strategy_whitespace_normalized(content: str, pattern: str) -> list[Span]:
    """Strategy 3: collapse runs of spaces/tabs to a single space."""
    def normalize(s: str) -> str:
        return re.sub(r"[ \t]+", " ", s)

    content_normalized = normalize(content)
    matches_in_normalized = _strategy_exact(content_normalized, normalize(pattern))
    if not matches_in_normalized:
        return []
    return _map_normalized_positions(content, content_normalized, matches_in_normalized)


def _strategy_indentation_flexible(content: str, pattern: str) -> list[Span]:
    """Strategy 4: ignore leading indentation entirely."""
    if _NATIVE is not None:
        return list(_NATIVE.find_indent_flexible_spans_fast(content, pattern))
    return _match_transformed_lines(content, pattern, lambda ls: [line.lstrip() for line in ls])


def _strategy_escape_normalized(content: str, pattern: str) -> list[Span]:
    """Strategy 5: treat literal ``\\n``/``\\t``/``\\r`` in the pattern as control chars."""
    pattern_unescaped = pattern.replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "\r")
    if pattern_unescaped == pattern:
        return []
    return _strategy_exact(content, pattern_unescaped)


def _strategy_trimmed_boundary(content: str, pattern: str) -> list[Span]:
    """Strategy 6: strip whitespace on the first and last lines only."""
    if _NATIVE is not None:
        return list(_NATIVE.find_trimmed_boundary_spans_fast(content, pattern))
    return _match_transformed_lines(content, pattern, _strip_boundary)


def _strategy_unicode_normalized(content: str, pattern: str) -> list[Span]:
    """Strategy 7: exact/line-trimmed match after Unicode->ASCII normalization."""
    norm_pattern = _unicode_normalize(pattern)
    norm_content = _unicode_normalize(content)
    if norm_content == content and norm_pattern == pattern:
        return []
    norm_matches = _strategy_exact(norm_content, norm_pattern) or _strategy_line_trimmed(
        norm_content, norm_pattern
    )
    if not norm_matches:
        return []
    return _map_positions_norm_to_orig(_build_orig_to_norm_map(content), norm_matches)


def _strategy_whitespace_collapsed(content: str, pattern: str) -> list[Span]:
    """Strategy 8 (hard-wrapped text): collapse all whitespace runs to single spaces."""
    if pattern != pattern.strip():
        return []
    matches = _strategy_exact(re.sub(r"\s+", " ", content), re.sub(r"\s+", " ", pattern))
    if not matches:
        return []
    run_starts: list[int] = []
    shrunk = [0]
    for run in re.finditer(r"\s{2,}", content):
        run_starts.append(run.start() - shrunk[-1])
        shrunk.append(shrunk[-1] + len(run.group()) - 1)

    def to_original(norm_pos: int) -> int:
        return norm_pos + shrunk[bisect.bisect_left(run_starts, norm_pos)]

    return [(to_original(start), to_original(end)) for start, end in matches]


def _strategy_block_anchor(content: str, pattern: str) -> list[Span]:
    """Strategy 9: anchor on first+last lines, similarity-score the middle (requires >=3 lines)."""
    pattern_lines = _unicode_normalize(pattern).split("\n")
    if len(pattern_lines) < 3:
        return []
    first_line = pattern_lines[0].strip()
    last_line = pattern_lines[-1].strip()
    n = len(pattern_lines)

    norm_content_lines = _unicode_normalize(content).split("\n")
    potential_matches = {
        i
        for i in range(len(norm_content_lines) - n + 1)
        if norm_content_lines[i].strip() == first_line
        and norm_content_lines[i + n - 1].strip() == last_line
    }
    threshold = 0.75
    pattern_middle = "\n".join(pattern_lines[1:-1])

    def similar(i: int) -> bool:
        if i not in potential_matches:
            return False
        content_middle = "\n".join(norm_content_lines[i + 1 : i + n - 1])
        return SequenceMatcher(None, content_middle, pattern_middle).ratio() >= threshold

    return _window_spans(content, content.split("\n"), n, similar)


def _strategy_context_aware(content: str, pattern: str) -> list[Span]:
    """Strategy 10 (last resort): anchored per-line similarity, requires >=3 lines and >=0.80 per line."""
    pattern_lines = pattern.split("\n")
    content_lines = content.split("\n")
    n = len(pattern_lines)
    if n < 3 or n > len(content_lines):
        return []
    first_pat = pattern_lines[0].strip()
    last_pat = pattern_lines[-1].strip()

    def _sim(a: str, b: str) -> float:
        if 3 * min(len(a), len(b)) < 2 * max(len(a), len(b)):
            return 0.0
        return 1.0 if a == b else SequenceMatcher(None, a, b).ratio()

    def accept(i: int) -> bool:
        block_lines = content_lines[i : i + n]
        if _sim(first_pat, block_lines[0].strip()) < 0.80:
            return False
        if _sim(last_pat, block_lines[-1].strip()) < 0.80:
            return False
        return all(
            not p_line.strip() or _sim(p_line.strip(), c_line.strip()) >= 0.80
            for p_line, c_line in zip(pattern_lines, block_lines)
        )

    return _window_spans(content, content_lines, n, accept)


STRATEGIES: list[tuple[str, Callable[[str, str], list[Span]]]] = [
    ("exact", _strategy_exact),
    ("line_trimmed", _strategy_line_trimmed),
    ("whitespace_normalized", _strategy_whitespace_normalized),
    ("indentation_flexible", _strategy_indentation_flexible),
    ("escape_normalized", _strategy_escape_normalized),
    ("trimmed_boundary", _strategy_trimmed_boundary),
    ("unicode_normalized", _strategy_unicode_normalized),
    ("whitespace_collapsed", _strategy_whitespace_collapsed),
    ("block_anchor", _strategy_block_anchor),
    ("context_aware", _strategy_context_aware),
]

SIMILARITY_STRATEGIES = frozenset({"block_anchor", "context_aware"})
_PRECISE_STRATEGIES = [entry for entry in STRATEGIES if entry[0] not in SIMILARITY_STRATEGIES]
_SIMILARITY_TIER = [entry for entry in STRATEGIES if entry[0] in SIMILARITY_STRATEGIES]
_WHOLE_LINE_STRATEGIES = [entry for entry in STRATEGIES if entry[0] == "line_trimmed"]


def boundary_note(
    strategies: Iterable[Optional[str]],
    target: str = "old_string's",
    where: str = "",
) -> Optional[str]:
    """Return a review note when an edit span was located by a similarity strategy."""
    used = list(dict.fromkeys(s for s in strategies if s in SIMILARITY_STRATEGIES))
    if not used:
        return None
    return (
        f"Non-exact match (strategy: {', '.join(used)}){where}. The edit span was located "
        f"approximately, not matched to {target} literal boundaries — review the diff below to "
        "confirm the change landed exactly where intended (a shifted boundary can duplicate or "
        "drop a line just outside the edited region)."
    )


def is_already_applied(content: str, old_string: str, new_string: str) -> bool:
    """True when the edit is already present (re-sent edit -> success-shaped no-op)."""
    if not new_string or len(new_string.strip()) < 8 or new_string not in content:
        return False
    return old_string == new_string or old_string not in content


def _matched_regions(content: str, matches: list[Span]) -> str:
    return "".join(content[start:end] for start, end in matches)


def _format_match_locations(content: str, matches: list[Span], cap: int = 5) -> str:
    rows: list[str] = []
    for start, _end in matches[:cap]:
        line_no = content.count("\n", 0, start) + 1
        line_start = content.rfind("\n", 0, start) + 1
        line_end = content.find("\n", line_start)
        if line_end == -1:
            line_end = len(content)
        snippet = content[line_start:line_end].strip()
        if len(snippet) > 80:
            snippet = snippet[:77] + "..."
        rows.append(f"  L{line_no}: {snippet}")
    extra = len(matches) - cap
    if extra > 0:
        rows.append(f"  ... and {extra} more")
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# read_file gutter recovery
# ---------------------------------------------------------------------------

_GUTTER_LINE = re.compile(r"^(\d+)\|", re.MULTILINE)
GUTTER_STRIPPED_NOTE = (
    "old_string carried read_file's line-number prefixes (`N|`); they were stripped "
    "before matching. Send file text without the `N|` gutter next time."
)
GUTTER_NEW_STRING_ERROR = (
    "old_string looks like read_file output with its `N|` line-number prefixes, but "
    "new_string's `N|` prefixes are not a clean read_file gutter (missing on some non-blank "
    "lines, or not numbered consecutively), so the intended replacement text is ambiguous. "
    "Resend both strings without any `N|` prefixes."
)
GUTTER_MISS_SUFFIX = (
    " (its read_file `N|` line-number prefixes were stripped first; only an exact or "
    "whitespace-tolerant match of the remaining text is accepted)"
)


def _strip_line_number_gutter(text: str, min_numbered: int = 2) -> Optional[str]:
    stripped: list[str] = []
    expected: Optional[int] = None
    numbered = 0
    for line in text.split("\n"):
        match = _GUTTER_LINE.match(line)
        if match is None and line.strip():
            return None
        if match is not None:
            if expected is not None and int(match.group(1)) != expected:
                return None
            expected, numbered = int(match.group(1)), numbered + 1
            line = line[match.end():]
        if expected is not None:
            expected += 1
        stripped.append(line)
    return "\n".join(stripped) if numbered >= min_numbered else None


def _gutter_stripped_old(
    content: str, old_string: str
) -> Optional[tuple[str, list[tuple[str, Callable[[str, str], list[Span]]]]]]:
    stripped_old = _strip_line_number_gutter(old_string, min_numbered=1)
    if stripped_old is None or not stripped_old.strip() or _GUTTER_LINE.search(content):
        return None
    if _strip_line_number_gutter(old_string) is None:
        return stripped_old, _WHOLE_LINE_STRATEGIES
    return stripped_old, _PRECISE_STRATEGIES


def _gutter_recovery(
    content: str,
    stripped_old: str,
    strategies: list[tuple[str, Callable[[str, str], list[Span]]]],
    new_string: str,
    replace_all: bool,
    correction_notes: Optional[list[str]],
    keep_line_endings: KeepEndings = False,
) -> Optional[tuple[str, int, Optional[str], Optional[str]]]:
    stripped_new = _strip_line_number_gutter(new_string, min_numbered=1)
    if stripped_new is None:
        if _GUTTER_LINE.search(new_string):
            return content, 0, None, GUTTER_NEW_STRING_ERROR
        stripped_new = new_string
    if stripped_old == stripped_new:
        return content, 0, None, IDENTICAL_STRINGS_ERROR
    result = _run_strategy_chain(
        content, stripped_old, stripped_new, replace_all, strategies, keep_line_endings
    )
    if result and result[3] is None and correction_notes is not None:
        correction_notes.append(GUTTER_STRIPPED_NOTE)
    return result


# ---------------------------------------------------------------------------
# Escape-drift guards & replacement shaping
# ---------------------------------------------------------------------------

def _detect_newline_literal_drift(
    content: str, matches: list[Span], old_string: str, new_string: str
) -> Optional[str]:
    if "\\n" not in new_string:
        return None
    old_literals = old_string.count("\\n")
    for start, end in matches:
        region = content[start:end]
        if "\n" in region and old_literals > region.count("\\n"):
            return (
                "Escape-drift detected: old_string contains more literal "
                "'\\\\n' sequences than the matched region of the file, which "
                "has real line breaks there instead. This is almost always a "
                "tool-call serialization artifact where a line break got escaped "
                "one extra time; new_string would write it as backslash + n. "
                "Re-read the file with read_file and pass old_string/new_string "
                "with actual line breaks, keeping only the '\\\\n' sequences "
                "that appear literally in the file."
            )
    return None


def _backslash_runs(s: str) -> list[int]:
    return [len(run) for run in re.findall(r"\\+", s)]


def _detect_backslash_doubling(
    matched_regions: str, old_string: str, new_string: str
) -> Optional[str]:
    old_runs = _backslash_runs(old_string)
    file_runs = _backslash_runs(matched_regions)
    if (
        not old_runs
        or not file_runs
        or len(old_runs) != len(file_runs)
        or old_runs == file_runs
        or any(o != f * 2 for o, f in zip(old_runs, file_runs))
        or not (any(f >= 2 for f in file_runs) or len(file_runs) >= 2)
        or _backslash_runs(new_string) == file_runs
    ):
        return None
    return (
        "Escape-drift detected: every backslash run in old_string is exactly "
        "twice as long as in the matched region of the file (e.g. the file "
        "has `\\\\` where old_string has `\\\\\\\\`). The tool-call arguments "
        "were JSON-escaped one extra time; applying new_string verbatim would "
        "double every backslash in the file. Re-read the file with read_file "
        "and resend old_string/new_string with the backslash counts exactly "
        "as they appear in the file."
    )


def _detect_escape_drift(
    content: str, matches: list[Span], old_string: str, new_string: str
) -> Optional[str]:
    has_quote_suspects = "\\'" in new_string or '\\"' in new_string
    if not has_quote_suspects and "\\" not in old_string:
        return None

    matched_regions = _matched_regions(content, matches)
    if has_quote_suspects:
        for suspect in ("\\'", '\\"'):
            if suspect in new_string and suspect in old_string and suspect not in matched_regions:
                plain = suspect[1]
                return (
                    f"Escape-drift detected: old_string and new_string contain "
                    f"the literal sequence {suspect!r} but the matched region of "
                    f"the file does not. This is almost always a tool-call "
                    f"serialization artifact where an apostrophe or quote got "
                    f"prefixed with a spurious backslash. Re-read the file with "
                    f"read_file and pass old_string/new_string without "
                    f"backslash-escaping {plain!r} characters."
                )
    newline_drift = _detect_newline_literal_drift(content, matches, old_string, new_string)
    if newline_drift:
        return newline_drift
    return _detect_backslash_doubling(matched_regions, old_string, new_string)


_UNESCAPABLE = (("\\t", "\t", re.compile("\t")), ("\\r", "\r", re.compile("\r(?!\n)")))


def _maybe_unescape_new_string(
    new_string: str, content: str, matches: list[Span], old_string: str
) -> str:
    if "\\t" not in new_string and "\\r" not in new_string:
        return new_string
    matched_regions = _matched_regions(content, matches)
    for literal, control, typed in _UNESCAPABLE:
        if (
            literal in new_string
            and control in matched_regions
            and (literal in old_string or typed.search(old_string))
        ):
            new_string = new_string.replace(literal, control)
    return new_string


def _leading_whitespace(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def _first_meaningful_line(text: str) -> Optional[str]:
    return next((line for line in text.split("\n") if line.strip()), None)


def _match_starts_mid_line(content: str, start: int, end: int) -> bool:
    first_line_start = start
    for line in content[start:end].split("\n"):
        if line.strip():
            line_start = content.rfind("\n", 0, first_line_start) + 1
            return bool(content[line_start:first_line_start].strip(" \t\r"))
        first_line_start += len(line) + 1
    return False


def _reindent_replacement(
    file_region: str,
    old_string: str,
    new_string: str,
    *,
    match_starts_mid_line: bool,
) -> str:
    if not new_string or match_starts_mid_line:
        return new_string
    old_first = _first_meaningful_line(old_string)
    file_first = _first_meaningful_line(file_region)
    if old_first is None or file_first is None:
        return new_string
    old_indent = _leading_whitespace(old_first)
    file_indent = _leading_whitespace(file_first)
    if old_indent == file_indent:
        return new_string

    out_lines: list[str] = []
    for line in new_string.split("\n"):
        if not line.strip():
            out_lines.append(line)
        elif _leading_whitespace(line).startswith(old_indent):
            out_lines.append(file_indent + line[len(old_indent):])
        else:
            out_lines.append(file_indent + line.lstrip(" \t"))
    return "\n".join(out_lines)


def _unicode_edit_plan(old_string: str, new_string: str) -> tuple[str, list[tuple[str, int, int, int, int]]]:
    norm_old = _unicode_normalize(old_string)
    return norm_old, SequenceMatcher(None, norm_old, new_string).get_opcodes()


def _preserve_unicode_in_replacement(
    file_region: str,
    new_string: str,
    plan: tuple[str, list[tuple[str, int, int, int, int]]],
) -> str:
    norm_old, opcodes = plan
    if norm_old != _unicode_normalize(file_region):
        return new_string

    file_orig_to_norm = _build_orig_to_norm_map(file_region)
    result_parts: list[str] = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            orig_start = bisect.bisect_right(file_orig_to_norm, i1) - 1
            orig_end = _norm_end_to_orig(file_orig_to_norm, orig_start, i2)
            result_parts.append(file_region[orig_start:orig_end])
        elif tag != "delete":
            result_parts.append(new_string[j1:j2])
    return "".join(result_parts)


def _paired_row_edit(
    content: str, start: int, end: int, replacement: str, pairs: list[Optional[int]]
) -> tuple[int, int, str]:
    taken = 2 if content.startswith("\r\n", end) else int(content.startswith("\n", end))
    if taken:
        end += taken
        if not pairs:
            line_start = content.rfind("\n", 0, start) + 1
            if not content[line_start:start].strip(" \t"):
                return line_start, end, ""
            lf = content.index("\n", start, end)
            return start, end, "\r\n" if lf > start and content[lf - 1] == "\r" else "\n"
        replacement += "\n"
    return start, end, _with_local_line_endings(content, start, end, replacement, pairs)


def _apply_replacements(
    content: str,
    matches: list[Span],
    new_string: str,
    old_string: Optional[str] = None,
    unicode_plan: Optional[tuple[str, list[tuple[str, int, int, int, int]]]] = None,
    keep_line_endings: KeepEndings = False,
) -> str:
    result = content
    right_start = len(content)
    for start, end in sorted(matches, key=lambda x: x[0], reverse=True):
        adjusted = new_string
        if old_string is not None:
            region = content[start:end]
            if unicode_plan is not None:
                adjusted = _preserve_unicode_in_replacement(region, adjusted, unicode_plan)
            adjusted = _reindent_replacement(
                region,
                old_string,
                adjusted,
                match_starts_mid_line=_match_starts_mid_line(content, start, end),
            )
        if keep_line_endings is not False:
            if end > start and start and content[start - 1 : start + 1] == "\r\n":
                start -= 1
            if end > right_start:
                end = right_start
                if result.startswith("\r\n", end):
                    adjusted = adjusted.removesuffix("\r")
            if isinstance(keep_line_endings, list):
                start, end, adjusted = _paired_row_edit(content, start, end, adjusted, keep_line_endings)
            else:
                adjusted = _with_local_line_endings(content, start, end, adjusted)
            right_start = start
        result = result[:start] + adjusted + result[end:]
    return result


def _run_strategy_chain(
    content: str,
    old_string: str,
    new_string: str,
    replace_all: bool,
    strategies: list[tuple[str, Callable[[str, str], list[Span]]]],
    keep_line_endings: KeepEndings = False,
) -> Optional[tuple[str, int, Optional[str], Optional[str]]]:
    for strategy_name, strategy_fn in strategies:
        matches = strategy_fn(content, old_string)
        if not matches:
            continue

        if len(matches) > 1 and not replace_all:
            locations = _format_match_locations(content, matches)
            return (
                content,
                0,
                None,
                (
                    f"Found {len(matches)} matches for old_string. "
                    f"Provide more context to make it unique, or use replace_all=True. "
                    f"Matches:\n{locations}"
                ),
            )
        if replace_all and len(matches) > 1 and strategy_name in SIMILARITY_STRATEGIES:
            return (
                content,
                0,
                None,
                (
                    f"Found {len(matches)} approximate matches via the "
                    f"'{strategy_name}' strategy; replace_all only applies to exact "
                    f"matches. Provide the precise text (whitespace included) so an "
                    f"exact/line-trimmed match can be made."
                ),
            )

        if strategy_name != "exact":
            drift_err = _detect_escape_drift(content, matches, old_string, new_string)
            if drift_err:
                return content, 0, None, drift_err

        effective_new = _maybe_unescape_new_string(new_string, content, matches, old_string)
        new_content = _apply_replacements(
            content,
            matches,
            effective_new,
            old_string=old_string if strategy_name != "exact" else None,
            unicode_plan=(
                _unicode_edit_plan(old_string, effective_new)
                if strategy_name == "unicode_normalized"
                else None
            ),
            keep_line_endings=keep_line_endings,
        )
        return new_content, len(matches), strategy_name, None
    return None


def fuzzy_find_and_replace(
    content: str,
    old_string: str,
    new_string: str,
    replace_all: bool = False,
    *,
    correction_notes: Optional[list[str]] = None,
    keep_line_endings: bool = False,
    kept_lines: Optional[list[Optional[int]]] = None,
) -> tuple[str, int, Optional[str], Optional[str]]:
    """Find and replace via the ordered fuzzy strategy chain.

    Returns ``(new_content, match_count, strategy_name, error)``; on failure
    ``(content, 0, None, error)``.
    """
    if not old_string:
        return (
            content,
            0,
            None,
            (
                "old_string is empty — nothing to match. Set old_string to the exact "
                "existing text the replacement should replace (read the file first if "
                "unsure). To create a new file or fully rewrite one, use write_file "
                "instead. Do not re-send this call unchanged."
            ),
        )
    if not old_string.strip():
        return (
            content,
            0,
            None,
            (
                "old_string is only whitespace — provide non-blank text to match. Set it "
                "to the exact existing text the replacement should replace (read the file "
                "first if unsure). Do not re-send this call unchanged."
            ),
        )
    try:
        old_string, new_string, correction_note = maybe_correct_escape_drift(
            old_string, new_string, content
        )
    except AmbiguousEscapeDriftError as exc:
        return content, 0, None, str(exc)
    if old_string == new_string:
        return content, 0, None, IDENTICAL_STRINGS_ERROR

    keep: KeepEndings = kept_lines if keep_line_endings and kept_lines is not None else keep_line_endings
    result = _run_strategy_chain(content, old_string, new_string, replace_all, _PRECISE_STRATEGIES, keep)
    stripped = None if result else _gutter_stripped_old(content, old_string)
    if result is None and stripped is not None:
        result = _gutter_recovery(content, *stripped, new_string, replace_all, correction_notes, keep)
    elif result is None:
        result = _run_strategy_chain(content, old_string, new_string, replace_all, _SIMILARITY_TIER, keep)
    if result is None:
        return (
            content,
            0,
            None,
            "Could not find a match for old_string in the file"
            + (GUTTER_MISS_SUFFIX if stripped is not None else ""),
        )
    if result[3] is None and correction_note and correction_notes is not None:
        correction_notes.append(correction_note)
    return result


# ---------------------------------------------------------------------------
# "Did you mean?" diagnostics
# ---------------------------------------------------------------------------

def _visualize_whitespace(line: str) -> str:
    stripped = line.lstrip(" \t")
    prefix = line[: len(line) - len(stripped)]
    return prefix.replace("\t", "→").replace(" ", "·") + stripped


def find_closest_lines(
    old_string: str, content: str, context_lines: int = 2, max_results: int = 3
) -> str:
    """Return numbered snippets of lines most similar to *old_string*'s anchor line."""
    if not old_string or not content:
        return ""
    old_lines = old_string.splitlines()
    content_lines = content.splitlines()
    if not old_lines or not content_lines:
        return ""

    anchor = old_lines[0].strip() or next((line.strip() for line in old_lines if line.strip()), "")
    if not anchor:
        return ""

    scored = sorted(
        (
            (SequenceMatcher(None, anchor, line.strip()).ratio(), i)
            for i, line in enumerate(content_lines)
            if line.strip()
        ),
        key=lambda x: -x[0],
    )
    top = [s for s in scored if s[0] > 0.3][:max_results]
    if not top:
        return ""

    parts: list[str] = []
    seen_ranges: set[tuple[int, int]] = set()
    for _, line_idx in top:
        start = max(0, line_idx - context_lines)
        end = min(len(content_lines), line_idx + len(old_lines) + context_lines)
        if (start, end) in seen_ranges:
            continue
        seen_ranges.add((start, end))
        parts.append(
            "\n".join(f"{start + j + 1:4d}| {content_lines[start + j]}" for j in range(end - start))
        )
    result = "\n---\n".join(parts)

    best_line = content_lines[top[0][1]]
    if best_line.strip() == anchor and best_line != old_lines[0]:
        result += (
            "\n\nWhitespace difference detected (→ = tab, · = space):\n"
            f"  file has: {_visualize_whitespace(best_line)}\n"
            f"  you sent: {_visualize_whitespace(old_lines[0])}\n"
            "Use the exact whitespace shown in 'file has'."
        )
    return result


def format_no_match_hint(
    error: Optional[str], match_count: int, old_string: str, content: str
) -> str:
    """Return a 'Did you mean...' snippet for plain no-match errors, else ''."""
    if match_count != 0 or not error or not error.startswith("Could not find"):
        return ""
    hint = find_closest_lines(old_string, content)
    return "\n\nDid you mean one of these sections?\n" + hint if hint else ""


# ---------------------------------------------------------------------------
# V4A multi-file patch parser & applier
# ---------------------------------------------------------------------------

class PatchShape(Enum):
    """The two edit shapes accepted by the ``patch`` tool."""

    REPLACE = "replace"
    V4A = "patch"


PATCH_SHAPE_ERROR = (
    "patch takes one of two shapes: path + old_string + new_string (find-and-replace), "
    "or patch alone (a V4A '*** Begin Patch' ... '*** End Patch' body). Send one and leave "
    "the other's fields out."
)


def patch_shape(args: Mapping[str, Any]) -> Optional[PatchShape]:
    """Infer whether *args* carries a REPLACE or V4A patch."""
    body = args.get("patch")
    v4a = isinstance(body, str) and bool(body) and not body.isspace()
    replace = bool(args.get("path")) or bool(args.get("old_string"))
    if v4a != replace:
        return PatchShape.V4A if v4a else PatchShape.REPLACE
    if not v4a:
        return None
    mode = args.get("mode")
    return {"replace": PatchShape.REPLACE, "patch": PatchShape.V4A}.get(mode) if isinstance(mode, str) else None


class OperationType(Enum):
    ADD = "add"
    UPDATE = "update"
    DELETE = "delete"
    MOVE = "move"


@dataclass
class HunkLine:
    prefix: str  # ' ', '-', or '+'
    content: str


@dataclass
class Hunk:
    context_hint: Optional[str] = None
    lines: list[HunkLine] = field(default_factory=list)


@dataclass
class PatchOperation:
    operation: OperationType
    file_path: str
    new_path: Optional[str] = None
    hunks: list[Hunk] = field(default_factory=list)


_BEGIN_MARKER = re.compile(r"^\*\*\*\s*Begin\s+Patch\s*$")
_END_MARKER = re.compile(r"^\*\*\*\s*End\s+Patch\s*$")
_OP_MARKERS: list[tuple[OperationType, re.Pattern[str]]] = [
    (OperationType.UPDATE, re.compile(r"\*\*\*\s*Update\s+File:\s*(.+)")),
    (OperationType.ADD, re.compile(r"\*\*\*\s*Add\s+File:\s*(.+)")),
    (OperationType.DELETE, re.compile(r"\*\*\*\s*Delete\s+File:\s*(.+)")),
    (OperationType.MOVE, re.compile(r"\*\*\*\s*Move\s+File:\s*(.+?)\s*->\s*(.+)")),
]
_HINT_RE = re.compile(r"@@\s*(.+?)\s*@@")


def parse_v4a_patch(patch_content: str) -> tuple[list[PatchOperation], Optional[str]]:
    """Parse a V4A patch body into ``(operations, error)``."""
    lines = [ln.removesuffix("\r") for ln in patch_content.split("\n")]
    start_idx = -1
    end_idx = len(lines)
    for i, line in enumerate(lines):
        if _BEGIN_MARKER.match(line):
            start_idx = i
        elif _END_MARKER.match(line):
            end_idx = i
            break
    operations: list[PatchOperation] = []
    current_op: Optional[PatchOperation] = None
    current_hunk: Optional[Hunk] = None

    def _flush_hunk() -> None:
        if current_op and current_hunk and current_hunk.lines:
            current_op.hunks.append(current_hunk)

    def _flush() -> None:
        if current_op:
            _flush_hunk()
            operations.append(current_op)

    for line in lines[start_idx + 1 : end_idx]:
        op_match = next(((kind, m) for kind, rx in _OP_MARKERS if (m := rx.match(line))), None)
        if op_match:
            kind, m = op_match
            _flush()
            current_op = PatchOperation(
                operation=kind,
                file_path=m.group(1).strip(),
                new_path=m.group(2).strip() if kind is OperationType.MOVE else None,
            )
            current_hunk = Hunk() if kind is OperationType.ADD else None
            if kind in (OperationType.DELETE, OperationType.MOVE):
                operations.append(current_op)
                current_op = None
        elif line.startswith("@@"):
            if current_op:
                _flush_hunk()
                hint_match = _HINT_RE.match(line)
                current_hunk = Hunk(context_hint=hint_match.group(1) if hint_match else None)
        elif current_op and line:
            if current_hunk is None:
                current_hunk = Hunk()
            if line[0] in "+- ":
                current_hunk.lines.append(HunkLine(line[0], line[1:]))
            elif line[0] != "\\":
                current_hunk.lines.append(HunkLine(" ", line))
    _flush()

    parse_errors: list[str] = []
    for op in operations:
        if not op.file_path:
            parse_errors.append("Operation with empty file path")
        if op.operation is OperationType.UPDATE and not op.hunks:
            parse_errors.append(f"UPDATE {op.file_path!r}: no hunks found")
        if op.operation is OperationType.MOVE and not op.new_path:
            parse_errors.append(
                f"MOVE {op.file_path!r}: missing destination path (expected 'src -> dst')"
            )
    return ([], "Parse error: " + "; ".join(parse_errors)) if parse_errors else (operations, None)


def _count_occurrences(text: str, pattern: str) -> int:
    return sum(1 for i in range(len(text) + 1) if text.startswith(pattern, i))


def _split_hunk(hunk: Hunk) -> tuple[list[str], list[str]]:
    return (
        [line.content for line in hunk.lines if line.prefix != "+"],
        [line.content for line in hunk.lines if line.prefix != "-"],
    )


def _kept_lines(hunk: Hunk) -> list[Optional[int]]:
    kept: list[Optional[int]] = []
    search_index = 0
    for line in hunk.lines:
        if line.prefix != "-":
            kept.append(search_index if line.prefix == " " else None)
        if line.prefix != "+":
            search_index += 1
    return kept


def _hint_ambiguity(content: str, hint: str, tail: str = "") -> tuple[int, str]:
    n = _count_occurrences(content, hint)
    return n, f"context hint '{hint}' is ambiguous ({n} occurrences){tail}" if n > 1 else ""


def _overlay_key(path: str, file_ops: Any) -> str:
    cwd = getattr(file_ops, "cwd", None)
    cwd = cwd if isinstance(cwd, str) else ""
    path = path.strip()
    expand = getattr(file_ops, "expand_path", None)
    expanded = expand(path) if callable(expand) else None
    path = expanded if isinstance(expanded, str) and expanded else path
    is_win = (sys.platform == "win32" and getattr(file_ops, "is_local", True)) or bool(
        re.match(r"^[A-Za-z]:[\\/]", cwd)
    )
    if is_win:
        tail = "\\" if re.search(r"[\\/]\.?[\\/]*$", path) else ""
        return ntpath.normcase(ntpath.normpath(ntpath.join(cwd, path))) + tail
    raw = posixpath.join(cwd, path) if cwd.startswith("/") else path
    segments = [seg for seg in raw.split("/") if seg not in ("", ".")]
    tail = "/" if segments and raw.split("/")[-1] in ("", ".") else ""
    return ("/" if raw.startswith("/") else "") + "/".join(segments) + tail


def _validate_operations(operations: list[PatchOperation], file_ops: Any) -> list[str]:
    errors: list[str] = []
    real_change_count = 0
    pending_content: dict[str, str] = {}
    removed_paths: set[str] = set()

    def _read_checked(path: str) -> tuple[Optional[str], Optional[str], bool]:
        key = _overlay_key(path, file_ops)
        if key in pending_content:
            return pending_content[key], None, False
        if key in removed_paths:
            return None, "file not found", False
        r = file_ops.read_file_raw(path)
        if r.error:
            return None, r.error, bool(getattr(r, "_too_large", False))
        return r.content, None, False

    def _occupied(path: str) -> Optional[str]:
        key = _overlay_key(path, file_ops)
        if key in pending_content:
            return "exists"
        if key in removed_paths:
            return None
        r = file_ops.read_file_raw(path)
        if not r.error:
            return "exists"
        return None if getattr(r, "not_found", False) else f"could not confirm the path is free — {r.error}"

    def _remove(path: str) -> None:
        key = _overlay_key(path, file_ops)
        removed_paths.add(key)
        pending_content.pop(key, None)

    def _parent_chain_error(path: str) -> Optional[str]:
        """Reject target paths whose ancestor component is a regular file (simulated or on disk)."""
        key = _overlay_key(path, file_ops)
        parts = [seg for seg in key.replace("\\", "/").split("/") if seg]
        prefix_root = "/" if key.startswith("/") else ""
        # Check every ancestor prefix against pending simulated files and host disk.
        for idx in range(1, len(parts)):
            anc_posix = prefix_root + "/".join(parts[:idx])
            anc_key = _overlay_key(anc_posix, file_ops)
            if anc_key in pending_content:
                return f"parent '{anc_posix}' is a regular file (cannot create child path)"
        check_parent_fn = getattr(file_ops, "check_parent_chain", None)
        if callable(check_parent_fn):
            err = check_parent_fn(path)
            if err:
                return str(err)
        elif getattr(file_ops, "is_local", False):
            cwd = getattr(file_ops, "cwd", None)
            cand = path if os.path.isabs(path) or not isinstance(cwd, str) else os.path.normpath(os.path.join(cwd, path))
            cur = os.path.dirname(cand)
            seen: set[str] = set()
            while cur and cur not in seen:
                seen.add(cur)
                cur_key = _overlay_key(cur, file_ops)
                if cur_key not in removed_paths and os.path.isfile(cur):
                    return f"parent '{cur}' is an existing regular file (not a directory)"
                nxt = os.path.dirname(cur)
                if nxt == cur:
                    break
                cur = nxt
        return None

    for op in operations:
        if op.operation == OperationType.UPDATE:
            simulated, read_err, _ = _read_checked(op.file_path)
            if read_err or simulated is None:
                errors.append(f"{op.file_path}: {read_err or 'file content unavailable'}")
                continue
            for hunk_index, hunk in enumerate(op.hunks, start=1):
                search_lines, replace_lines = _split_hunk(hunk)
                if search_lines == replace_lines:
                    real_change_count += int(any(line.prefix in "-+" for line in hunk.lines))
                    continue
                real_change_count += 1
                if not search_lines:
                    if hunk.context_hint:
                        occurrences, ambiguous = _hint_ambiguity(simulated, hunk.context_hint)
                        if occurrences == 0:
                            errors.append(
                                f"{op.file_path}: addition-only hunk context hint "
                                f"'{hunk.context_hint}' not found"
                            )
                            continue
                        elif ambiguous:
                            errors.append(f"{op.file_path}: addition-only hunk {ambiguous}")
                            continue
                    inserted, ins_err = _insert_addition_only(simulated, hunk, replace_lines)
                    if ins_err or inserted is None:
                        errors.append(f"{op.file_path}: {ins_err or 'could not insert addition-only hunk'}")
                    else:
                        simulated = inserted
                    continue
                search_pattern, replacement = "\n".join(search_lines), "\n".join(replace_lines)
                new_simulated, count, _strategy, match_error = fuzzy_find_and_replace(
                    simulated,
                    search_pattern,
                    replacement,
                    replace_all=False,
                    keep_line_endings=True,
                    kept_lines=_kept_lines(hunk),
                )
                if count:
                    simulated = new_simulated
                elif not is_already_applied(simulated or "", search_pattern, replacement):
                    label = f"'{hunk.context_hint}'" if hunk.context_hint else "(no hint)"
                    hint = format_no_match_hint(match_error, 0, search_pattern, simulated)
                    errors.append(
                        f"{op.file_path}: hunk {hunk_index} {label} not found"
                        + (f" — {match_error}" if match_error else "")
                        + hint
                    )
            pending_content[_overlay_key(op.file_path, file_ops)] = simulated
            continue

        real_change_count += 1
        if op.operation == OperationType.DELETE:
            _content, read_err, too_large = _read_checked(op.file_path)
            if read_err and not too_large:
                errors.append(f"{op.file_path}: file not found for deletion")
            else:
                _remove(op.file_path)
        elif op.operation == OperationType.MOVE:
            if not op.new_path:
                errors.append(f"{op.file_path}: MOVE operation missing destination path")
                continue
            src_content, src_err, _ = _read_checked(op.file_path)
            if src_err:
                errors.append(f"{op.file_path}: source file not found for move")
            if p_err := _parent_chain_error(op.new_path):
                errors.append(f"{op.new_path}: {p_err}")
                continue
            dst_taken = _occupied(op.new_path)
            if dst_taken == "exists":
                errors.append(f"{op.new_path}: destination already exists — move would overwrite")
            elif dst_taken:
                errors.append(f"{op.new_path}: {dst_taken}")
            elif not src_err:
                pending_content[_overlay_key(op.new_path, file_ops)] = src_content or ""
                _remove(op.file_path)
        elif op.operation == OperationType.ADD:
            if p_err := _parent_chain_error(op.file_path):
                errors.append(f"{op.file_path}: {p_err}")
                continue
            add_taken = _occupied(op.file_path)
            if add_taken == "exists":
                errors.append(f"{op.file_path}: file already exists — use Update File, not Add File")
            elif add_taken:
                errors.append(f"{op.file_path}: {add_taken}")
            else:
                removed_paths.discard(_overlay_key(op.file_path, file_ops))
                pending_content[_overlay_key(op.file_path, file_ops)] = "\n".join(
                    line.content for hunk in op.hunks for line in hunk.lines if line.prefix == "+"
                )

    if not errors and real_change_count == 0:
        errors.append("Patch contains no changes (only context lines were provided)")
    return errors


class _ApplyResult(NamedTuple):
    ok: bool
    payload: str
    notes: tuple[str, ...] = ()


def _insert_addition_only(
    new_content: str, hunk: Hunk, lines: list[str]
) -> tuple[Optional[str], Optional[str]]:
    if hunk.context_hint:
        occurrences, ambiguous = _hint_ambiguity(
            new_content, hunk.context_hint, " — provide a more unique hint"
        )
        if ambiguous:
            return None, f"Addition-only hunk: {ambiguous}"
        if occurrences == 1:
            hint_at = new_content.find(hunk.context_hint)
            eol = new_content.find("\n", hint_at)
            ending = _ending_of_line_at(new_content, hint_at) or "\n"
            if eol == -1:
                return new_content + ending + ending.join(lines), None
            return (
                new_content[: eol + 1] + ending.join(lines) + ending + new_content[eol + 1 :],
                None,
            )
    ending = _ending_of_line_at(new_content, len(new_content)) or "\n"
    separator = "" if not new_content or new_content.endswith("\n") else ending
    return new_content + separator + ending.join(lines) + ending, None


def _apply_add(op: PatchOperation, file_ops: Any) -> _ApplyResult:
    read_back = file_ops.read_file_raw(op.file_path)
    if not read_back.error:
        return _ApplyResult(False, f"{op.file_path}: file already exists — use Update File, not Add File")
    if not getattr(read_back, "not_found", False):
        return _ApplyResult(False, f"{op.file_path}: could not confirm the path is free — {read_back.error}")
    content_lines = [line.content for hunk in op.hunks for line in hunk.lines if line.prefix == "+"]
    result = file_ops.write_file(op.file_path, "\n".join(content_lines))
    if result.error:
        return _ApplyResult(False, result.error)
    diff = f"--- /dev/null\n+++ b/{op.file_path}\n" + "\n".join(f"+{line}" for line in content_lines)
    return _ApplyResult(True, diff)


def _apply_delete(op: PatchOperation, file_ops: Any) -> _ApplyResult:
    read_result = file_ops.read_file_raw(op.file_path)
    too_large = getattr(read_result, "_too_large", False)
    if read_result.error and not too_large:
        return _ApplyResult(False, f"Cannot delete {op.file_path}: file not found")
    result = file_ops.delete_file(op.file_path)
    if result.error:
        return _ApplyResult(False, result.error)
    diff = (None if too_large else unified_diff(op.file_path, read_result.content or "", None)) or (
        f"# Deleted: {op.file_path}"
    )
    return _ApplyResult(True, diff)


def _apply_move(op: PatchOperation, file_ops: Any) -> _ApplyResult:
    dst = file_ops.read_file_raw(op.new_path)
    if not dst.error:
        return _ApplyResult(False, f"{op.new_path}: destination already exists — move would overwrite")
    if not getattr(dst, "not_found", False):
        return _ApplyResult(False, f"{op.new_path}: could not confirm the destination is free — {dst.error}")
    result = file_ops.move_file(op.file_path, op.new_path)
    if result.error:
        return _ApplyResult(False, result.error)
    return _ApplyResult(True, f"# Moved: {op.file_path} -> {op.new_path}")


def _apply_update(op: PatchOperation, file_ops: Any) -> _ApplyResult:
    read_result = file_ops.read_file_raw(op.file_path)
    if read_result.error or read_result.content is None:
        return _ApplyResult(False, f"Cannot read file: {read_result.error or 'file content unavailable'}")
    current_content: str = read_result.content
    new_content: str = current_content
    notes: list[str] = []
    strategies: list[str] = []
    for hunk in op.hunks:
        search_lines, replace_lines = _split_hunk(hunk)
        if search_lines and search_lines == replace_lines:
            continue
        search_pattern, replacement = "\n".join(search_lines), "\n".join(replace_lines)
        if not search_lines:
            inserted, err = _insert_addition_only(new_content, hunk, replace_lines)
            if err or inserted is None:
                return _ApplyResult(False, err or "Could not insert addition-only hunk")
            new_content = inserted
            continue
        new_content, count, strategy, error = fuzzy_find_and_replace(
            new_content,
            search_pattern,
            replacement,
            replace_all=False,
            correction_notes=notes,
            keep_line_endings=True,
            kept_lines=_kept_lines(hunk),
        )
        if not (error and count == 0):
            if count > 0 and strategy is not None:
                strategies.append(strategy)
            continue
        hint_pos = new_content.find(hunk.context_hint) if hunk.context_hint else -1
        if hint_pos != -1:
            window_start = max(0, hint_pos - 500)
            window_end = min(len(new_content), hint_pos + 2000)
            window_new, count, strategy, error = fuzzy_find_and_replace(
                new_content[window_start:window_end],
                search_pattern,
                replacement,
                replace_all=False,
                correction_notes=notes,
                keep_line_endings=True,
                kept_lines=_kept_lines(hunk),
            )
            if count > 0:
                if strategy is not None:
                    strategies.append(strategy)
                new_content = new_content[:window_start] + window_new + new_content[window_end:]
                error = None
        if error:
            if is_already_applied(new_content, search_pattern, replacement):
                continue
            hint = format_no_match_hint(error, 0, search_pattern, new_content)
            return _ApplyResult(False, f"Could not apply hunk: {error}{hint}")

    write_kwargs: dict[str, Any] = {}
    with contextlib.suppress(TypeError, ValueError):
        params = inspect.signature(file_ops.write_file).parameters
        if "pre_content" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            write_kwargs["pre_content"] = current_content

    write_result = file_ops.write_file(op.file_path, new_content, **write_kwargs)
    if write_result.error:
        return _ApplyResult(False, write_result.error)
    if note := boundary_note(strategies, "the hunk's", f" in {op.file_path}"):
        notes.append(note)
    return _ApplyResult(True, unified_diff(op.file_path, current_content, new_content), tuple(notes))


_APPLY_DISPATCH: dict[OperationType, tuple[Callable[[PatchOperation, Any], _ApplyResult], str, str]] = {
    OperationType.ADD: (_apply_add, "add", "created"),
    OperationType.DELETE: (_apply_delete, "delete", "deleted"),
    OperationType.MOVE: (_apply_move, "move", "modified"),
    OperationType.UPDATE: (_apply_update, "update", "modified"),
}


def apply_v4a_operations(operations: list[PatchOperation], file_ops: Any) -> PatchResult:
    """Two-phase validate-then-apply for V4A patch operations with automatic rollback on failure."""
    def _bullets(errs: list[str]) -> str:
        return "\n".join(f"  • {e}" for e in errs)

    if errors := _validate_operations(operations, file_ops):
        return PatchResult(
            success=False,
            error="Patch validation failed (no files were modified):\n" + _bullets(errors),
        )

    # Snapshot every file touched by this batch BEFORE mutating anything on disk so any
    # apply-phase failure can be rolled back atomically.
    backups: dict[str, tuple[bool, Optional[str]]] = {}
    for op in operations:
        for rel_path in (op.file_path, op.new_path):
            if not rel_path or rel_path in backups:
                continue
            snap = file_ops.read_file_raw(rel_path)
            if not snap.error and snap.content is not None:
                backups[rel_path] = (True, snap.content)
            else:
                backups[rel_path] = (False, None)

    files: dict[str, list[str]] = {"created": [], "deleted": [], "modified": []}
    all_diffs: list[str] = []
    notes: list[str] = []
    apply_errors: list[str] = []
    applied_ops: list[PatchOperation] = []

    for op in operations:
        handler, verb, bucket = _APPLY_DISPATCH[op.operation]
        try:
            res = handler(op, file_ops)
        except Exception as exc:
            apply_errors.append(f"Error processing {op.file_path}: {exc}")
            break
        if not res.ok:
            apply_errors.append(f"Failed to {verb} {op.file_path}: {res.payload}")
            break
        applied_ops.append(op)
        is_move = op.operation is OperationType.MOVE
        files[bucket].append(f"{op.file_path} -> {op.new_path}" if is_move else op.file_path)
        all_diffs.append(res.payload)
        notes.extend(res.notes)

    if apply_errors:
        rollback_errors: list[str] = []
        # Undo applied operations in reverse order, restoring original backups.
        for op in reversed(applied_ops):
            try:
                if op.operation is OperationType.MOVE and op.new_path:
                    existed_dst, dst_orig = backups.get(op.new_path, (False, None))
                    mv = file_ops.move_file(op.new_path, op.file_path)
                    if mv.error:
                        # Fallback: rewrite source from backup and remove dest.
                        existed_src, src_orig = backups.get(op.file_path, (False, None))
                        if existed_src and src_orig is not None:
                            file_ops.write_file(op.file_path, src_orig)
                        if not existed_dst:
                            file_ops.delete_file(op.new_path)
                    elif existed_dst and dst_orig is not None:
                        file_ops.write_file(op.new_path, dst_orig)
                elif op.operation is OperationType.ADD:
                    existed, orig = backups.get(op.file_path, (False, None))
                    if existed and orig is not None:
                        rb = file_ops.write_file(op.file_path, orig)
                    else:
                        rb = file_ops.delete_file(op.file_path)
                    if rb.error:
                        rollback_errors.append(f"rollback {op.file_path}: {rb.error}")
                elif op.operation in (OperationType.UPDATE, OperationType.DELETE):
                    existed, orig = backups.get(op.file_path, (False, None))
                    if existed and orig is not None:
                        rb = file_ops.write_file(op.file_path, orig)
                        if rb.error:
                            rollback_errors.append(f"rollback {op.file_path}: {rb.error}")
            except Exception as exc:
                rollback_errors.append(f"rollback {op.file_path}: {exc}")

        rb_note = (
            "All earlier changes in this patch were rolled back."
            if not rollback_errors
            else "Rollback encountered errors:\n" + _bullets(rollback_errors)
        )
        return PatchResult(
            success=False,
            error=f"Apply phase failed ({rb_note}):\n" + _bullets(apply_errors),
            diff="",
            files_modified=[],
            files_created=[],
            files_deleted=[],
        )

    return PatchResult(
        success=True,
        error=None,
        diff="\n".join(all_diffs),
        files_modified=files["modified"],
        files_created=files["created"],
        files_deleted=files["deleted"],
        note="\n".join(dict.fromkeys(notes)) or None,
    )


__all__ = [
    "AmbiguousEscapeDriftError",
    "GUTTER_NEW_STRING_ERROR",
    "GUTTER_STRIPPED_NOTE",
    "Hunk",
    "HunkLine",
    "IDENTICAL_STRINGS_ERROR",
    "OperationType",
    "PATCH_SHAPE_ERROR",
    "PatchOperation",
    "PatchResult",
    "PatchShape",
    "SIMILARITY_STRATEGIES",
    "STRATEGIES",
    "UNICODE_MAP",
    "apply_v4a_operations",
    "boundary_note",
    "detect_line_ending",
    "find_closest_lines",
    "format_no_match_hint",
    "fuzzy_find_and_replace",
    "is_already_applied",
    "maybe_correct_escape_drift",
    "normalize_line_endings",
    "parse_v4a_patch",
    "patch_shape",
    "strip_bom",
    "unified_diff",
]
