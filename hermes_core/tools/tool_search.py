"""Snowball-stemmed BM25/IDF deferred tool search for large enterprise catalogs.

Faithfully harvested from Hermes's ``tool_search`` / ``deferral`` engine into a
stateless, per-registry module with zero process-global registries or config reads.

Provides progressive tool disclosure:
- Core tools stay directly visible in ``tools[]`` (unless explicitly listed in ``defer_tools``).
- MCP and custom/plugin tools can be deferred behind three lightweight bridge tools:
  ``tool_search``, ``tool_describe``, and ``tool_call``.
- Queries are tokenized, camelCase-split, Snowball-stemmed (English), action-synonym
  expanded, service-anchored, and ranked by IDF-weighted BM25 coverage + field weights.
- Embedded catalog manifests degrade deterministically (``full`` -> ``names`` ->
  ``mixed`` -> ``groups`` -> ``none``) so the request prefix remains byte-stable
  for prompt caching.
"""

from __future__ import annotations

import copy
import functools
import json
import logging
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Optional

from hermes_core._accel import NATIVE as _NATIVE
from hermes_core.tools.registry import ToolRegistry, tool_error
from hermes_core.tools.toolsets import CORE_TOOL_NAMES

logger = logging.getLogger(__name__)

TOOL_SEARCH_NAME = "tool_search"
TOOL_DESCRIBE_NAME = "tool_describe"
TOOL_CALL_NAME = "tool_call"
BRIDGE_TOOL_NAMES: frozenset[str] = frozenset(
    {TOOL_SEARCH_NAME, TOOL_DESCRIBE_NAME, TOOL_CALL_NAME}
)

CHARS_PER_TOKEN = 4.0
_TEXT_WEIGHT, _HINT_WEIGHT, _NAME_WEIGHT = 1, 2, 3
_PARTIAL_COVERAGE, _STRONG_COVERAGE = 0.34, 0.60
_SHORT_QUERY_TERMS = 3
_MAX_QUERIES_PER_CALL = 7
_MAX_DESCRIBE_NAMES_PER_CALL = 10
CATALOG_SUMMARY_MAX_CHARS = 80
_SENTENCE_END_RE = re.compile(r"(?<!\be\.g)(?<!\bi\.e)(?<!\betc)[.!?](?=\s|$)")

SourceKind = Literal["mcp", "custom", "core", "other"]

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TOKEN_RE = re.compile(
    r"[A-Za-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    r"\U00020000-\U0002ee5f\U0002f800-\U0002fa1f\U00030000-\U0003347f]+"
)
_thread_local = threading.local()


def _get_thread_stemmer() -> Any:
    """Create one Snowball stemmer lazily per thread (no import-time side effect)."""
    stemmer = getattr(_thread_local, "stemmer", None)
    if stemmer is None:
        try:
            import snowballstemmer

            stemmer = snowballstemmer.stemmer("english")
        except ImportError:
            stemmer = False
        _thread_local.stemmer = stemmer
    return stemmer


def _fallback_stem(token: str) -> str:
    """Lightweight suffix normalizer used only if ``snowballstemmer`` is not installed."""
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        stem = token[:-3]
        return stem[:-1] if len(stem) >= 3 and stem[-1] == stem[-2] else stem
    if token.endswith("ed") and len(token) > 4:
        stem = token[:-2]
        return stem[:-1] if len(stem) >= 3 and stem[-1] == stem[-2] else stem
    if token.endswith("es") and len(token) > 4 and token[-3] in "sxzho":
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    if token.endswith("e") and len(token) > 4:
        return token[:-1]
    return token


@functools.lru_cache(maxsize=16384)
def _stem(token: str) -> str:
    """Pure, thread-safe Snowball English stemming for one lowercased token."""
    if not token.isascii():
        return token
    if _NATIVE is not None:
        return str(_NATIVE.stem_word_fast(token))
    stemmer = _get_thread_stemmer()
    if stemmer:
        return str(stemmer.stemWord(token))
    return _fallback_stem(token)


def _words_python(text: str) -> list[str]:
    """Index Han characters and adjacent pairs without crossing punctuation or script boundaries."""
    split = _CAMEL.sub(" ", text)
    if text.isascii():
        return _TOKEN_RE.findall(split.lower())
    words: list[str] = []
    for token in _TOKEN_RE.findall(split):
        if token.isascii():
            words.append(token.lower())
        else:
            for i, char in enumerate(token):
                if i:
                    words.append(token[i - 1 : i + 1])
                words.append(char)
    return words


def _words(text: str) -> list[str]:
    if _NATIVE is not None:
        return list(_NATIVE.split_words_fast(text))
    return _words_python(text)


def _tokenize(text: str) -> list[str]:
    if not text:
        return []
    if _NATIVE is not None:
        return list(_NATIVE.tokenize_stem_fast(text))
    return [_stem(word) for word in _words(text)]


_STOP: frozenset[str] = frozenset(
    "a an the my our your this that these those to of for in on at with from by and or me i it is are "
    "be please can how what which into about some via using use need want do does mcp tool tools".split()
)

_ACTION_GROUPS_RAW = (
    "list show enumerate browse",
    "get fetch read retrieve view open info details",
    "find search query lookup",
    "create add new make insert generate compose",
    "update edit modify change patch rename",
    "delete remove trash",
    "send post deliver",
    "run execute exec invoke",
    "download pull export save",
    "upload push import attach",
    "publish host deploy share",
)


@functools.lru_cache(maxsize=1)
def _actions_table() -> dict[str, frozenset[str]]:
    """Build action synonym groups lazily on first search (zero import-time work)."""
    table: dict[str, frozenset[str]] = {}
    for words in _ACTION_GROUPS_RAW:
        group = frozenset(_tokenize(words))
        for word in group:
            table[word] = group
    return table


def _fn(td: dict[str, Any]) -> dict[str, Any]:
    fn = td.get("function")
    return fn if isinstance(fn, dict) else {}


def _first_sentence(description: str) -> str:
    text = " ".join((description or "").split())
    m = _SENTENCE_END_RE.search(text)
    return text[: m.end()] if m else text


def _short_desc(description: str) -> str:
    text = _first_sentence(description)
    if len(text) <= CATALOG_SUMMARY_MAX_CHARS:
        return text
    clipped = text[:CATALOG_SUMMARY_MAX_CHARS]
    clipped = clipped.rsplit(" ", 1)[0] if " " in clipped else clipped
    return clipped.rstrip(",;: ") + "…"


def _listing_group_label(source_name: str) -> str:
    return (source_name or "other").removeprefix("mcp-")


_NAME_SEP_TABLE = str.maketrans("_.:-", "    ")


def _entry_search_text(td: dict[str, Any], source_label: str = "") -> str:
    fn = _fn(td)
    name = str(fn.get("name", "")).removeprefix("mcp__").removeprefix("mcp_")
    name_words = name.translate(_NAME_SEP_TABLE)
    extra = source_label if source_label and source_label not in name_words.split() else ""
    params = fn.get("parameters")
    props = params.get("properties") if isinstance(params, dict) else None
    param_names = " ".join(props) if isinstance(props, dict) else ""
    return f"{name_words} {extra} {fn.get('description', '') or ''} {param_names}"


@dataclass
class CatalogEntry:
    """One searchable tool entry in the deferred catalog."""

    name: str
    description: str
    schema: dict[str, Any]
    source: SourceKind
    source_name: str
    search_hint: str = ""
    display_name: str = ""
    fields: dict[str, int] = field(init=False, repr=False)
    actions: set[str] = field(init=False, repr=False)
    term_freqs: Counter[str] = field(init=False, repr=False)
    doc_len: int = field(init=False, repr=False)

    @property
    def service(self) -> str:
        return self.source_name.removeprefix("mcp-") if self.source == "mcp" else ""

    def __post_init__(self) -> None:
        text = _entry_search_text(self.schema, self.source_name.removeprefix("mcp-"))
        if _NATIVE is not None:
            tf_dict, fields_dict, doc_len = _NATIVE.build_catalog_entry_stats_fast(
                f"{text} {self.display_name}",
                self.search_hint,
                self.name.rsplit("__", 1)[-1],
            )
            self.term_freqs = Counter(tf_dict)
            self.fields = fields_dict
            self.doc_len = doc_len
        else:
            text_tokens = _tokenize(f"{text} {self.display_name}")
            hint_tokens = _tokenize(self.search_hint)
            name_tokens = _tokenize(self.name.rsplit("__", 1)[-1])

            self.term_freqs = Counter(text_tokens)
            for tok in hint_tokens:
                self.term_freqs[tok] += 2
            for tok in name_tokens:
                self.term_freqs[tok] += 3
            self.doc_len = max(1, sum(self.term_freqs.values()))

            self.fields = dict.fromkeys(text_tokens, _TEXT_WEIGHT)
            self.fields.update(dict.fromkeys(hint_tokens, _HINT_WEIGHT))
            self.fields.update(dict.fromkeys(name_tokens, _NAME_WEIGHT))
        actions = _actions_table()
        self.actions = {
            t for t, weight in self.fields.items() if weight > _TEXT_WEIGHT and t in actions
        }


@dataclass(frozen=True)
class Service:
    name: str
    display_name: str = ""
    connected: bool | None = None

    def aliases(self) -> set[tuple[str, ...]]:
        actions = _actions_table()
        aliases: set[tuple[str, ...]] = set()
        for label in (self.name, self.display_name):
            parts = tuple(
                w for w in _words(label) if w not in {"mcp", "bot", "official", "server", "api"}
            )
            joined = "".join(parts)
            if joined and joined not in _STOP and _stem(joined) not in actions:
                aliases.update((parts, (joined,)))
                if joined.endswith("bot") and len(joined) > 4:
                    aliases.add((joined[:-3],))
        return aliases


@dataclass(frozen=True)
class Match:
    entry: CatalogEntry
    tier: Literal["strong", "partial"] = "strong"
    missing: tuple[str, ...] = ()
    coverage: float = 1.0
    relevance: float = 0.0


@dataclass(frozen=True)
class Resolution:
    outcome: Literal["found", "partial", "loaded", "none"]
    hits: tuple[Match, ...] = ()
    loaded: tuple[str, ...] = ()
    unmatched: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Term:
    word: str
    stem: str
    alternatives: frozenset[str]
    weight: float
    idf: float
    known: bool


def _classify_source(name: str, registry: Optional[ToolRegistry]) -> tuple[SourceKind, str]:
    if registry is not None:
        entry = registry.get(name)
        if entry is not None:
            if entry.toolset.startswith("mcp-") or entry.toolset == "mcp":
                return ("mcp", entry.toolset)
            if entry.name in CORE_TOOL_NAMES or entry.is_builtin:
                return ("core", entry.toolset)
            return ("custom", entry.toolset)
    if name.startswith("mcp__"):
        parts = name.split("__", 2)
        server = parts[1] if len(parts) >= 3 else "mcp"
        return ("mcp", f"mcp-{server}")
    if name.startswith("mcp_"):
        parts = name.split("_", 2)
        server = parts[1] if len(parts) >= 3 else "mcp"
        return ("mcp", f"mcp-{server}")
    if name in CORE_TOOL_NAMES:
        return ("core", "core")
    return ("other", "")


def build_catalog(
    tool_defs: list[dict[str, Any]],
    *,
    registry: Optional[ToolRegistry] = None,
) -> list[CatalogEntry]:
    """Build a searchable ``CatalogEntry`` list from OpenAI tool definitions."""
    if _NATIVE is not None and len(tool_defs) >= 8:
        prepared: list[tuple[str, str, dict[str, Any], SourceKind, str, str]] = []
        batch_inputs: list[tuple[str, str, str]] = []
        for td in tool_defs:
            fn = _fn(td)
            name = fn.get("name")
            if not name or not isinstance(name, str):
                continue
            source, source_name = _classify_source(name, registry)
            entry = registry.get(name) if registry is not None else None
            hint = entry.search_hint if entry is not None else ""
            desc = str(fn.get("description") or "")
            prepared.append((name, desc, td, source, source_name, hint))
            text = _entry_search_text(td, source_name.removeprefix("mcp-"))
            batch_inputs.append((text, hint, name.rsplit("__", 1)[-1]))
        if not prepared:
            return []
        stats_list = _NATIVE.build_catalog_batch_stats_fast(batch_inputs)
        actions = _actions_table()
        catalog: list[CatalogEntry] = []
        for (name, desc, td, source, source_name, hint), (tf_dict, fields_dict, doc_len) in zip(
            prepared, stats_list
        ):
            ce = object.__new__(CatalogEntry)
            ce.name = name
            ce.description = desc
            ce.schema = td
            ce.source = source
            ce.source_name = source_name
            ce.search_hint = hint
            ce.display_name = ""
            ce.term_freqs = Counter(tf_dict)
            ce.fields = fields_dict
            ce.doc_len = doc_len
            ce.actions = {t for t, w in fields_dict.items() if w > _TEXT_WEIGHT and t in actions}
            catalog.append(ce)
        return catalog

    catalog = []
    for td in tool_defs:
        fn = _fn(td)
        name = fn.get("name")
        if not name or not isinstance(name, str):
            continue
        source, source_name = _classify_source(name, registry)
        entry = registry.get(name) if registry is not None else None
        hint = entry.search_hint if entry is not None else ""
        catalog.append(
            CatalogEntry(
                name=name,
                description=str(fn.get("description") or ""),
                schema=td,
                source=source,
                source_name=source_name,
                search_hint=hint,
            )
        )
    return catalog


def _anchors(words: set[str], services: set[Service]) -> set[str]:
    actions = _actions_table()
    aliases: dict[tuple[str, ...], set[str]] = {}
    for service in services:
        for parts in service.aliases():
            aliases.setdefault(parts, set()).add(service.name)
    names: set[str] = set()
    candidates = {w for w in words - _STOP if len(w) >= 3 and _stem(w) not in actions}
    for parts, labels in list(aliases.items()):
        if len(parts) == 1:
            for first in candidates:
                second = parts[0].removeprefix(first)
                if second != parts[0] and second in candidates:
                    aliases.setdefault((first, second), set()).update(labels)
    for parts in sorted(aliases, key=lambda p: (-len(p), p)):
        if words.issuperset(parts):
            names.update(aliases[parts])
            words.difference_update(parts)
    return names


def _terms(words: set[str], frequencies: Counter[str], size: int) -> list[_Term]:
    actions = _actions_table()
    terms: dict[frozenset[str], _Term] = {}
    for word in sorted(words - _STOP):
        stem = _stem(word)
        options = actions.get(stem, frozenset({stem}))
        count = max((frequencies[t] for t in options), default=0)
        weight = (
            max(0.25, math.log((size + 1) / (count + 0.5)) / math.log((size + 1) / 1.5))
            if count and size > 1
            else 1.0
        )
        # Standard Okapi BM25 IDF (non-negative floor)
        idf = math.log(1.0 + (size - count + 0.5) / (count + 0.5)) if size > 0 else 1.0
        terms.setdefault(options, _Term(word, stem, options, weight, max(0.1, idf), bool(count)))
    return list(terms.values())


def _score(
    entry: CatalogEntry,
    terms: list[_Term],
    anchored: bool,
    personal: bool,
    avgdl: float,
) -> Match | None:
    actions = _actions_table()
    k1, b = 1.5, 0.75
    score = 0.0
    relevance = 0.0
    missing: list[str] = []
    content = False
    hint_matches = 0

    for term in terms:
        weight = max((entry.fields.get(t, 0) for t in term.alternatives), default=0)
        if not weight or (
            term.stem in actions
            and weight == _TEXT_WEIGHT
            and entry.actions
            and term.alternatives.isdisjoint(entry.actions)
        ):
            missing.append(term.word)
            continue
        content |= term.stem not in actions
        hint_matches += int(entry.fields.get(term.stem) == _HINT_WEIGHT)
        score += term.weight

        tf = max((entry.term_freqs.get(t, 0) for t in term.alternatives), default=0)
        bm25_tf = (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (entry.doc_len / max(1.0, avgdl))))
        exact_stem_boost = 1.0 if term.stem in entry.fields else 0.7
        relevance += term.idf * bm25_tf * weight * exact_stem_boost

    coverage = score / sum(t.weight for t in terms) if terms else 1.0
    if not anchored and (
        coverage < _PARTIAL_COVERAGE
        or (not content and any(t.stem not in actions for t in terms))
    ):
        return None
    strong = coverage >= _STRONG_COVERAGE and all(t.known for t in terms)
    if hint_matches >= 2 and len(missing) == 1 and content:
        strong = True
    if any(_stem(word) in actions for word in missing):
        strong = False
    if not anchored and entry.source == "mcp":
        if personal and not {"my", "mine", "own", "your"}.intersection(entry.fields):
            missing.append("my")
        strong &= not missing
    return Match(entry, "strong" if strong else "partial", tuple(missing), coverage, relevance)


def _corpus_stats(catalog: list[CatalogEntry]) -> Counter[str]:
    return Counter(t for entry in catalog for t in entry.fields)


def _rank(
    pool: list[CatalogEntry],
    words: set[str],
    anchored: bool,
    stats: Counter[str] | None = None,
) -> list[Match]:
    if not pool:
        return []
    terms = _terms(words, stats or _corpus_stats(pool), len(pool))
    if not terms and not anchored:
        return []
    actions = _actions_table()
    list_stems = actions.get(_stem("list"), frozenset())
    personal = "my" in words and any(t.stem in list_stems for t in terms)
    avgdl = sum(e.doc_len for e in pool) / len(pool)
    hits = [hit for entry in pool if (hit := _score(entry, terms, anchored, personal, avgdl))]
    return sorted(
        hits,
        key=lambda h: (
            h.tier != "strong",
            -h.coverage,
            -h.relevance,
            len(h.entry.name),
            h.entry.name,
        ),
    )


def _states_purpose(entry: CatalogEntry, stems: set[str]) -> bool:
    actions = _actions_table()
    own = {token for token, weight in entry.fields.items() if weight > _TEXT_WEIGHT}
    opening = set(_tokenize(_first_sentence(entry.description)))
    return bool(stems & own or (stems - actions.keys()) & opening)


def _exact(entries: list[CatalogEntry], query: str) -> CatalogEntry | None:
    wanted = query.strip().lower()
    if not wanted:
        return None
    tails: list[CatalogEntry] = []
    for entry in entries:
        if entry.name.lower() == wanted:
            return entry
        if entry.name.rsplit("__", 1)[-1].lower() == wanted:
            tails.append(entry)
    return tails[0] if len(tails) == 1 else None


def resolve_search(
    catalog: list[CatalogEntry],
    query: str,
    limit: int,
    *,
    loaded: list[CatalogEntry] | None = None,
    services: set[Service] | None = None,
    stats: Counter[str] | None = None,
) -> Resolution:
    """Resolve one natural-language or tool-name query against *catalog*."""
    loaded_list = loaded or []
    exact = _exact(catalog, query)
    if not exact and (direct := _exact(loaded_list, "_".join(query.split()))):
        return Resolution("loaded", loaded=(direct.name,))

    words = set(_words(query))
    all_services = (services or set()) | {Service(e.service) for e in catalog if e.service}
    anchors = _anchors(words, all_services)
    pool = [e for e in catalog if not anchors or e.service in anchors]

    if anchors and not exact:
        tail = "_".join(w for w in _words(query) if w in words)
        exact = _exact(pool, tail)

    ranked = _rank(pool, words, bool(anchors), None if anchors else stats)
    strong = [h for h in ranked if h.tier == "strong"]
    partial = [h for h in ranked if h.tier == "partial"][:3]

    if not (exact or strong or anchors):
        stems, query_tokens = set(map(_stem, words - _STOP)), set(_tokenize(query))
        direct_hits = [
            h.entry.name
            for h in _rank(loaded_list, words, False)
            if (h.tier == "strong" and _states_purpose(h.entry, stems))
            or set(_tokenize(h.entry.name)) <= query_tokens
        ]
        if direct_hits:
            return Resolution("loaded", loaded=tuple(direct_hits[:2]))

    hits: dict[str, Match] = {exact.name: Match(exact)} if exact else {}
    for hit in strong + partial:
        hits.setdefault(hit.entry.name, hit)
    matches = tuple(hits.values())[:limit]

    if exact or strong:
        return Resolution("found", matches)
    if partial:
        return Resolution("partial", matches, unmatched=partial[0].missing)
    return Resolution("none", unmatched=tuple(sorted(words - _STOP)))


def search_catalog(
    catalog: list[CatalogEntry],
    query: str,
    limit: int = 5,
    *,
    corpus_stats: Counter[str] | None = None,
) -> list[CatalogEntry]:
    """Return top matching ``CatalogEntry`` objects for *query*."""
    if limit <= 0:
        return []
    result = resolve_search(catalog, query, limit, loaded=[], services=set(), stats=corpus_stats)
    if result.outcome == "found":
        return [h.entry for h in result.hits if h.tier == "strong"]
    if not result.hits:
        return []
    tokens = set(_tokenize(query))
    stats = corpus_stats or _corpus_stats(catalog)
    if not tokens <= stats.keys() or len(tokens) > _SHORT_QUERY_TERMS:
        return []
    top_cov = result.hits[0].coverage
    return [h.entry for h in result.hits if h.coverage == top_cov]


# ---------------------------------------------------------------------------
# Deferred assembly, bridge schemas, and validation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolSearchConfig:
    """Configuration for deferred tool search assembly."""

    enabled: Literal["auto", "on", "off"] = "off"
    threshold_pct: float = 5.0
    search_default_limit: int = 5
    max_search_limit: int = 25
    listing: Literal["auto", "on", "off"] = "auto"
    listing_max_tokens: int = 4000
    defer_tools: frozenset[str] = frozenset()


@dataclass
class AssemblyResult:
    """Outcome of assembling model-visible tools with optional deferral."""

    tool_defs: list[dict[str, Any]]
    activated: bool
    deferred_count: int = 0
    deferred_tokens: int = 0
    threshold_tokens: int = 0
    tier: int = 0
    listing_form: str = "none"


def is_bridge_tool(name: str) -> bool:
    return name in BRIDGE_TOOL_NAMES


def is_deferrable_tool_name(
    name: str,
    *,
    registry: Optional[ToolRegistry] = None,
    defer_tools: Optional[Iterable[str]] = None,
) -> bool:
    """True when *name* is eligible to be deferred behind the bridge."""
    if name in BRIDGE_TOOL_NAMES:
        return False
    if defer_tools is not None and name in set(defer_tools):
        return True
    if registry is not None:
        entry = registry.get(name)
        if entry is not None:
            if entry.deferrable is not None:
                return entry.deferrable
            if entry.toolset.startswith("mcp-") or entry.toolset == "mcp":
                return True
            if entry.is_builtin or entry.name in CORE_TOOL_NAMES:
                return False
            return True
    if name in CORE_TOOL_NAMES:
        return False
    return name.startswith("mcp__")


def classify_tools(
    tool_defs: list[dict[str, Any]],
    *,
    registry: Optional[ToolRegistry] = None,
    defer_tools: Optional[Iterable[str]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split *tool_defs* into ``(visible, deferrable)``; bridge defs are stripped."""
    defer_set = frozenset(defer_tools) if defer_tools is not None else None
    visible: list[dict[str, Any]] = []
    deferrable: list[dict[str, Any]] = []
    for td in tool_defs:
        name = str(_fn(td).get("name") or "")
        if not name or name in BRIDGE_TOOL_NAMES:
            continue
        if is_deferrable_tool_name(name, registry=registry, defer_tools=defer_set):
            deferrable.append(td)
        else:
            visible.append(td)
    return visible, deferrable


def estimate_tokens_from_schemas(tool_defs: Iterable[dict[str, Any]]) -> int:
    total_chars = 0
    for td in tool_defs:
        try:
            total_chars += len(json.dumps(td, ensure_ascii=False, separators=(",", ":")))
        except (TypeError, ValueError):
            total_chars += len(str(td))
    return math.ceil(total_chars / CHARS_PER_TOKEN)


def listing_token_budget(config: ToolSearchConfig, context_length: Optional[int]) -> int:
    pct_leg = (
        int(context_length * (config.threshold_pct / 100.0))
        if context_length and context_length > 0
        else 10_000
    )
    return max(0, min(config.listing_max_tokens, pct_leg))


def should_activate(
    config: ToolSearchConfig,
    deferrable_tokens: int,
    context_length: Optional[int] = None,
) -> bool:
    if config.enabled == "off":
        return False
    if config.enabled == "on":
        return deferrable_tokens > 0
    # "auto": activate whenever any deferrable tools are present
    return deferrable_tokens > 0


def build_catalog_listing_with_form(
    deferrable: list[dict[str, Any]],
    *,
    registry: Optional[ToolRegistry] = None,
    max_tokens: int = 4000,
) -> tuple[Optional[str], str]:
    """Render a deterministic, byte-stable deferred catalog manifest within *max_tokens*."""
    groups: dict[str, list[tuple[str, str]]] = {}
    for td in deferrable:
        fn = _fn(td)
        name = str(fn.get("name") or "")
        if not name:
            continue
        _, source_name = _classify_source(name, registry)
        label = _listing_group_label(source_name)
        groups.setdefault(label, []).append((name, _short_desc(str(fn.get("description") or ""))))
    if not groups:
        return None, "none"

    def render_group(label: str, mode: str) -> str:
        tools = sorted(groups[label])
        if mode == "summary":
            return (
                f"{label} ({len(tools)} tools — names not listed; "
                f"discover via `{TOOL_SEARCH_NAME}`)"
            )
        if mode == "full":
            lines = [f"- {name}: {desc}" if desc else f"- {name}" for name, desc in tools]
        else:
            lines = (
                [", ".join(name for name, _ in tools)]
                if len(tools) > 1
                else [f"- {tools[0][0]}"]
            )
        return "\n".join(lines if len(tools) == 1 else [f"{label} tools ({len(tools)}):", *lines])

    header = (
        f"Deferred tool catalog (call schemas via `{TOOL_DESCRIBE_NAME}`, "
        f"invoke via `{TOOL_CALL_NAME}`):"
    )

    def assemble_if_fits(modes: dict[str, str]) -> Optional[str]:
        singles = [
            render_group(label, modes[label])
            for label in sorted(groups)
            if len(groups[label]) == 1 and modes[label] != "summary"
        ]
        blocks = [
            render_group(label, modes[label])
            for label in sorted(groups)
            if len(groups[label]) > 1 or modes[label] == "summary"
        ]
        text = "\n".join([header] + singles + blocks)
        return text if math.ceil(len(text) / CHARS_PER_TOKEN) <= max_tokens else None

    for mode in ("full", "names"):
        text = assemble_if_fits({lbl: mode for lbl in groups})
        if text is not None:
            return text, mode

    summarized: set[str] = set()
    for lbl in sorted(groups, key=lambda label: (-len(render_group(label, "names")), label)):
        summarized.add(lbl)
        for rest in ("full", "names"):
            text = assemble_if_fits({g: "summary" if g in summarized else rest for g in groups})
            if text is not None:
                return text, "groups" if len(summarized) == len(groups) else "mixed"
    return None, "none"


def _bridge_schema(
    name: str, description: str, properties: dict[str, Any], required: list[str]
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


def _search_description(deferred_count: int, listing: Optional[str], listing_form: str) -> str:
    desc = (
        f"Search {deferred_count} additional tools that are loaded on demand. "
        "Send one keyword query per capability you need; returns matching tool names "
        f"and descriptions. Then `{TOOL_DESCRIBE_NAME}` loads schemas and `{TOOL_CALL_NAME}` "
        "invokes. Tools already in your tool list need no search."
    )
    if not listing:
        return desc
    if listing_form == "groups":
        return (
            desc
            + "\n\nThe tool groups below are connected and their tools ARE available "
            "through this bridge. Search here FIRST for any request in these domains.\n\n"
            + listing
        )
    desc += (
        "\n\nEvery tool listed below exists: never call it unavailable, and go straight to "
        f"`{TOOL_DESCRIBE_NAME}` when you see the exact name."
    )
    if listing_form == "mixed":
        desc += (
            " For groups marked 'names not listed', the tools exist too — find them with "
            f"`{TOOL_SEARCH_NAME}` before concluding anything is missing."
        )
    return desc + "\n\n" + listing


def bridge_tool_schemas(
    deferred_count: int,
    listing: Optional[str] = None,
    listing_form: str = "",
) -> list[dict[str, Any]]:
    """Return the three progressive-disclosure bridge tool definitions."""
    return [
        _bridge_schema(
            TOOL_SEARCH_NAME,
            _search_description(deferred_count, listing, listing_form),
            {
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "One query per capability. Include server/domain name if known, plus action and object.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max matches per query (default 5).",
                },
            },
            ["queries"],
        ),
        _bridge_schema(
            TOOL_DESCRIBE_NAME,
            f"Load the full JSON schemas for tools returned by `{TOOL_SEARCH_NAME}`. "
            f"Required before `{TOOL_CALL_NAME}` if a tool's parameters are unknown. "
            "Batch every schema you need into one call.",
            {
                "names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Exact tool names returned by tool_search. A single string is also accepted.",
                },
            },
            ["names"],
        ),
        _bridge_schema(
            TOOL_CALL_NAME,
            "Invoke deferred tools: `calls` is an array of {name, arguments}. Arguments match "
            f"the schema from `{TOOL_DESCRIBE_NAME}`; approvals and hooks apply as usual.",
            {
                "calls": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Exact tool name to invoke."},
                            "arguments": {"type": "object", "description": "Arguments matching the tool schema."},
                        },
                        "required": ["name", "arguments"],
                    },
                    "description": "Deferred tool invocation(s).",
                },
            },
            ["calls"],
        ),
    ]


def assemble_tool_defs(
    tool_defs: list[dict[str, Any]],
    *,
    registry: Optional[ToolRegistry] = None,
    context_length: Optional[int] = None,
    config: Optional[ToolSearchConfig] = None,
) -> AssemblyResult:
    """Replace deferrable tool definitions with the bridge tools when enabled."""
    cfg = config or ToolSearchConfig()
    incoming = [td for td in tool_defs if _fn(td).get("name") not in BRIDGE_TOOL_NAMES]
    visible, deferrable = classify_tools(incoming, registry=registry, defer_tools=cfg.defer_tools)
    if not deferrable:
        return AssemblyResult(tool_defs=incoming, activated=False)

    deferrable_tokens = estimate_tokens_from_schemas(deferrable)
    if not should_activate(cfg, deferrable_tokens, context_length):
        return AssemblyResult(
            tool_defs=incoming,
            activated=False,
            deferred_count=len(deferrable),
            deferred_tokens=deferrable_tokens,
            threshold_tokens=int((context_length or 0) * (cfg.threshold_pct / 100.0)),
            tier=0,
        )

    listing, listing_form = None, "none"
    budget = listing_token_budget(cfg, context_length)
    if cfg.listing != "off":
        listing, listing_form = build_catalog_listing_with_form(
            deferrable, registry=registry, max_tokens=budget
        )
    bridge = bridge_tool_schemas(len(deferrable), listing=listing, listing_form=listing_form)
    tier = 1 if listing_form in ("full", "names", "mixed") else 2
    return AssemblyResult(
        tool_defs=visible + bridge,
        activated=True,
        deferred_count=len(deferrable),
        deferred_tokens=deferrable_tokens,
        threshold_tokens=budget,
        tier=tier,
        listing_form=listing_form,
    )


class SearchLedger:
    """Per-turn tracker preventing endless unproductive tool_search retries."""

    NOTICE_AT = 3
    REFUSE_AT = 6

    def __init__(self) -> None:
        self.shown: set[str] = set()
        self.misses = 0
        self._lock = threading.Lock()

    def refused(self) -> bool:
        with self._lock:
            return self.misses >= self.REFUSE_AT

    def observe(self, group: dict[str, Any]) -> None:
        names = set(group.get("matches", ())) | set(group.get("loaded", ()))
        with self._lock:
            self.misses = 0 if names - self.shown else self.misses + 1
            self.shown.update(names)
            if self.misses >= self.NOTICE_AT:
                group["notice"] = "No new tools. Stop rephrasing this request and use another approach."


def _string_list_arg(
    args: dict[str, Any],
    key: str,
    *,
    dedupe: bool,
    max_items: int,
    retry_hint: str,
) -> tuple[Optional[list[str]], Optional[str]]:
    raw = args.get(key)
    raw = [raw] if isinstance(raw, str) else raw
    if not isinstance(raw, list):
        return None, tool_error(f"{key} is required and must be an array of strings")
    out: list[str] = []
    for item in raw:
        text = str(item or "").strip()
        if text and (not dedupe or text not in out):
            out.append(text)
    if not out:
        return None, tool_error(f"{key} is required and must contain at least one non-empty string")
    if len(out) > max_items:
        return None, tool_error(f"too many {key}: {len(out)} > max {max_items}. {retry_hint}")
    return out, None


def _clip_description(text: str, cap: int = 500) -> str:
    return text if len(text) <= cap else text[:cap] + "…"


def _shared_tool_record(entry: CatalogEntry) -> dict[str, Any]:
    try:
        required = entry.schema["function"]["parameters"]["required"]
    except (TypeError, KeyError, AttributeError):
        required = []
    return {
        "source": entry.source,
        "source_name": entry.source_name,
        "description": _clip_description(entry.description or ""),
        "required": [
            r[:64] for r in (required if isinstance(required, list) else []) if isinstance(r, str)
        ][:32],
    }


def dispatch_tool_search(
    args: dict[str, Any],
    *,
    current_tool_defs: list[dict[str, Any]],
    registry: Optional[ToolRegistry] = None,
    config: Optional[ToolSearchConfig] = None,
    ledger: Optional[SearchLedger] = None,
) -> str:
    """Execute a ``tool_search`` bridge call against *current_tool_defs*."""
    cfg = config or ToolSearchConfig(enabled="on")
    normalized_args = args
    if "queries" not in args and "query" in args:
        normalized_args = {**args, "queries": args["query"]}
    queries, err = _string_list_arg(
        normalized_args,
        "queries",
        dedupe=False,
        max_items=_MAX_QUERIES_PER_CALL,
        retry_hint="Retry with fewer, more targeted queries.",
    )
    if err or queries is None:
        return err or tool_error("queries must be a non-empty list of strings")

    raw_limit = args.get("limit")
    try:
        limit = (
            cfg.search_default_limit
            if raw_limit is None
            else max(1, min(cfg.max_search_limit, int(raw_limit)))
        )
    except (TypeError, ValueError):
        limit = cfg.search_default_limit

    visible, deferred = classify_tools(
        current_tool_defs, registry=registry, defer_tools=cfg.defer_tools
    )
    if ledger is not None and ledger.refused():
        return json.dumps(
            {
                "queries": queries,
                "total_available": len(deferred),
                "tools": {},
                "results": [
                    {
                        "query": q,
                        "outcome": "none",
                        "matches": [],
                        "refused": True,
                        "notice": "Search stopped for this turn. Use another approach.",
                    }
                    for q in queries
                ],
            },
            ensure_ascii=False,
        )

    catalog = build_catalog(deferred, registry=registry)
    loaded = build_catalog(visible, registry=registry)
    stats = _corpus_stats(catalog)

    counts = Counter(_listing_group_label(entry.source_name) for entry in catalog)
    available_sources = [{"name": name, "tool_count": counts[name]} for name in sorted(counts)]

    results: list[dict[str, Any]] = []
    tools_map: dict[str, dict[str, Any]] = {}
    for query in queries:
        res = resolve_search(catalog, query, limit, loaded=loaded, services=set(), stats=stats)
        group: dict[str, Any] = {
            "query": query,
            "outcome": res.outcome,
            "matches": [h.entry.name for h in res.hits],
        }
        if res.loaded:
            group["loaded"] = list(res.loaded)
            group["hint"] = "Already loaded. Call the tool directly."
        elif res.outcome == "none":
            group["hint"] = "No match. Do not rephrase. Try another approach or tell the user."
            if available_sources:
                group["available_sources"] = available_sources
        elif res.outcome == "partial":
            group["hint"] = "Closest tools only. Check their descriptions before use."
        if res.unmatched:
            group["unmatched"] = list(res.unmatched)
        if any(h.tier == "partial" for h in res.hits):
            group["match"] = {
                h.entry.name: {"tier": h.tier, "missing": list(h.missing)} for h in res.hits
            }
        if ledger is not None:
            ledger.observe(group)
        for hit in res.hits:
            tools_map.setdefault(hit.entry.name, _shared_tool_record(hit.entry))
        results.append(group)

    return json.dumps(
        {
            "queries": queries,
            "total_available": len(catalog),
            "results": results,
            "tools": tools_map,
        },
        ensure_ascii=False,
    )


def dispatch_tool_describe(
    args: dict[str, Any],
    *,
    current_tool_defs: list[dict[str, Any]],
    registry: Optional[ToolRegistry] = None,
    config: Optional[ToolSearchConfig] = None,
) -> str:
    """Execute a ``tool_describe`` bridge call returning full JSON schemas."""
    cfg = config or ToolSearchConfig(enabled="on")
    normalized_args = args
    if "names" not in args and "tools" in args:
        normalized_args = {**args, "names": args["tools"]}
    names, err = _string_list_arg(
        normalized_args,
        "names",
        dedupe=True,
        max_items=_MAX_DESCRIBE_NAMES_PER_CALL,
        retry_hint="Retry with fewer names per call.",
    )
    if err or names is None:
        return err or tool_error("names must be a non-empty list of strings")

    visible, deferrable = classify_tools(
        current_tool_defs, registry=registry, defer_tools=cfg.defer_tools
    )
    by_name = {str(_fn(td).get("name")): _fn(td) for td in deferrable if _fn(td).get("name")}
    visible_names = {str(_fn(td).get("name")) for td in visible if _fn(td).get("name")}

    tools: dict[str, dict[str, Any]] = {}
    not_found: list[str] = []
    errors: dict[str, str] = {}
    for name in names:
        fn = by_name.get(name)
        if fn is not None:
            tools[name] = {
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {}),
            }
        elif name in visible_names:
            errors[name] = (
                f"'{name}' is a directly-listed tool, not a deferred one. "
                "Call it directly instead of via tool_call."
            )
        else:
            not_found.append(name)

    payload: dict[str, Any] = {"tools": tools}
    if not_found:
        payload["not_found"] = not_found
        payload["hint"] = "Names in not_found are not currently available. Re-run tool_search."
    if errors:
        payload["errors"] = errors
    return json.dumps(payload, ensure_ascii=False)


def normalize_tool_call_entries(
    args: dict[str, Any],
) -> tuple[list[dict[str, Any]], Optional[str]]:
    """Normalize ``tool_call`` arguments into ``[{"name", "arguments"}, ...]``."""
    raw_calls = args.get("calls")
    if raw_calls is None:
        if not str(args.get("name") or "").strip():
            return [], "tool_call requires 'calls' (an array of {name, arguments})"
        raw_calls = [{"name": args.get("name"), "arguments": args.get("arguments")}]
    if isinstance(raw_calls, str):
        try:
            raw_calls = json.loads(raw_calls, strict=False)
        except json.JSONDecodeError as exc:
            return [], f"tool_call 'calls' is not valid JSON: {exc}"
    if isinstance(raw_calls, dict):
        raw_calls = [raw_calls]
    if not isinstance(raw_calls, list) or not raw_calls:
        return [], "tool_call 'calls' must be a non-empty array of {name, arguments}"

    entries: list[dict[str, Any]] = []
    for pos, raw in enumerate(raw_calls):
        if not isinstance(raw, dict):
            return [], f"tool_call calls[{pos}] must be an object with 'name' and 'arguments'"
        name = str(raw.get("name") or "").strip()
        if not name:
            return [], f"tool_call calls[{pos}] requires a 'name'"
        if name in BRIDGE_TOOL_NAMES:
            return [], f"tool_call cannot invoke '{name}' (it is itself a bridge tool)"
        raw_args = raw.get("arguments")
        if raw_args is None or (isinstance(raw_args, str) and not raw_args.strip()):
            raw_args = {}
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args, strict=False)
            except json.JSONDecodeError as exc:
                return [], f"tool_call calls[{pos}].arguments is not valid JSON: {exc}"
        if not isinstance(raw_args, dict):
            return [], f"tool_call calls[{pos}].arguments must be an object"
        entries.append({"name": name, "arguments": raw_args})
    return entries, None


def validate_deferred_call_args(
    name: str,
    args: dict[str, Any],
    *,
    registry: ToolRegistry,
) -> Optional[str]:
    """Validate required fields (and JSON Schema when ``jsonschema`` is installed)."""
    schema = registry.get_schema(name)
    if not isinstance(schema, dict):
        return None
    params = schema.get("parameters")
    if not isinstance(params, dict):
        return None
    from hermes_core.tools.schemas import unrename_tool_args

    wire_args = unrename_tool_args(params, args) if isinstance(args, dict) else args
    required = params.get("required")
    missing = (
        [r for r in required if isinstance(r, str) and r not in wire_args]
        if isinstance(required, list)
        else []
    )
    if missing:
        return tool_error(
            f"tool_call to '{name}' is missing required argument(s): {', '.join(missing)}. "
            "The tool was NOT invoked.",
            path="arguments",
            constraint="required",
            parameters=copy.deepcopy(params),
            hint="Retry tool_call with 'arguments' matching the parameters schema above.",
        )
    return None


def resolve_underlying_call(
    args: dict[str, Any],
    *,
    current_tool_defs: list[dict[str, Any]],
    registry: Optional[ToolRegistry] = None,
    config: Optional[ToolSearchConfig] = None,
) -> tuple[list[dict[str, Any]], Optional[str]]:
    """Validate and resolve a ``tool_call`` bridge invocation into ``(entries, error)``."""
    cfg = config or ToolSearchConfig(enabled="on")
    entries, err = normalize_tool_call_entries(args)
    if err:
        return [], err

    visible, deferrable = classify_tools(
        current_tool_defs, registry=registry, defer_tools=cfg.defer_tools
    )
    deferrable_names = {str(_fn(td).get("name")) for td in deferrable if _fn(td).get("name")}
    visible_names = {str(_fn(td).get("name")) for td in visible if _fn(td).get("name")}

    from hermes_core.tools.schemas import unrename_tool_args

    for item in entries:
        name = item["name"]
        if name in deferrable_names:
            if registry is not None:
                schema = registry.get_schema(name)
                params = schema.get("parameters") if isinstance(schema, dict) else None
                if isinstance(params, dict) and isinstance(item["arguments"], dict):
                    item["arguments"] = unrename_tool_args(params, item["arguments"])
                val_err = validate_deferred_call_args(name, item["arguments"], registry=registry)
                if val_err is not None:
                    return [], val_err
            continue
        if name in visible_names:
            return [], (
                f"'{name}' is a directly-listed tool, not a deferred one. "
                "Call it directly instead of via tool_call."
            )
        suffix = f"__{name}"
        candidates = sorted(n for n in deferrable_names if n.endswith(suffix))
        hint = (
            f" Did you mean {', '.join(repr(c) for c in candidates)}?"
            if candidates
            else " Use tool_search to find the exact name."
        )
        return [], f"'{name}' is not an available deferred tool.{hint}"

    return entries, None


__all__ = [
    "BRIDGE_TOOL_NAMES",
    "CATALOG_SUMMARY_MAX_CHARS",
    "CHARS_PER_TOKEN",
    "TOOL_CALL_NAME",
    "TOOL_DESCRIBE_NAME",
    "TOOL_SEARCH_NAME",
    "AssemblyResult",
    "CatalogEntry",
    "Match",
    "Resolution",
    "SearchLedger",
    "Service",
    "ToolSearchConfig",
    "assemble_tool_defs",
    "bridge_tool_schemas",
    "build_catalog",
    "build_catalog_listing_with_form",
    "classify_tools",
    "dispatch_tool_describe",
    "dispatch_tool_search",
    "estimate_tokens_from_schemas",
    "is_bridge_tool",
    "is_deferrable_tool_name",
    "listing_token_budget",
    "normalize_tool_call_entries",
    "resolve_search",
    "resolve_underlying_call",
    "search_catalog",
    "should_activate",
    "validate_deferred_call_args",
]
