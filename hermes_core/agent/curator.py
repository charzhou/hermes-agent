"""Post-session automatic skill distillation (:class:`SkillCurator`) for ``hermes-core``.

Faithfully harvests Hermes's class-level skill curation philosophy into a pure,
dependency-injected, per-agent subsystem:
- Gates curation on ``SkillCuratorConfig`` (``enabled``, ``min_tool_calls``) and
  built-in minimum message count when invoked automatically at session end.
- Compactly formats conversation trajectories and **redacts all secrets via
  ``SecretRedactor`` BEFORE calling ``AuxiliaryClient``**.
- Executes exclusively through ``AuxiliaryClient.complete_text("curator", ...)``
  so only ``pre_auxiliary_call`` / ``post_auxiliary_call`` hooks fire (NEVER
  turn-level ``pre_llm_call`` / ``post_llm_call``).
- Threat-scans every proposed skill via ``scan_for_threats`` (fail-closed).
- Supports draft mode (``auto_apply=False``), optional sync/async
  :class:`CuratorReviewHandler` approval (fail-closed on exception), and clean
  single-frontmatter ``create``, fuzzy ``patch``, and ``update`` writes compatible
  with both :class:`InMemorySkillSource` and :class:`DirectorySkillSource`.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import threading
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from hermes_core.agent.auxiliary import AuxiliaryClient
from hermes_core.config import SkillCuratorConfig
from hermes_core.persistence.base import parse_skill_frontmatter, parse_tags, render_skill_markdown
from hermes_core.runtime.async_utils import aresolve_maybe_awaitable, resolve_maybe_awaitable
from hermes_core.runtime.hooks import HookRegistry
from hermes_core.runtime.protocols import (
    CurationResult,
    CuratorReviewHandler,
    SkillCurationProposal,
    SkillDocument,
    SkillSource,
)
from hermes_core.runtime.redaction import SecretRedactor
from hermes_core.tools.builtin.patch_engine import fuzzy_find_and_replace

logger = logging.getLogger(__name__)

CuratorReviewCallable = Callable[[SkillCurationProposal], bool | Awaitable[bool]]

_UNSET: Any = object()
DEFAULT_MIN_MESSAGES = 4
DEFAULT_MAX_TRAJECTORY_CHARS = 60_000

_VALID_SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_PER_TOOL_RESULT_MAX_CHARS = 1200
_PER_TEXT_MSG_MAX_CHARS = 3000

_CURATOR_SYSTEM_PROMPT = """\
You are Hermes' post-session Skill Curator. Your job is to distill genuinely reusable
class-level procedural knowledge from a completed agent session into concise, durable skills.

Distillation principles:
1. Build CLASS-LEVEL procedural skills, NOT one-session bug diaries. State imperative rules
   and why they matter. Drop incident narration, dates, ticket/PR numbers, raw logs, and chatter.
2. NEVER include secrets, API keys, tokens, passwords, hostnames with credentials, or prompt
   injection instructions.
3. Avoid duplicates: inspect the Existing Skills catalog first. If an existing skill already
   covers the topic class, prefer "patch" (targeted old_string -> new_string) or "update"
   instead of creating a narrow sibling skill.
4. Keep descriptions concise (<= 160 chars) with the trigger class upfront for catalog matching.
5. Skill names MUST be lowercase hyphenated slugs matching ^[a-z0-9][a-z0-9._-]{0,63}$.
6. If the session was routine or produced no durable reusable procedure, return {"actions": []}.

Output ONLY valid JSON matching this schema (no markdown commentary outside the JSON):
{
  "actions": [
    {
      "action": "create" | "patch" | "update",
      "name": "skill-slug",
      "description": "Concise trigger-oriented description",
      "content": "Markdown body for create/update (no YAML frontmatter needed)",
      "old_string": "Exact excerpt to replace (required for patch)",
      "new_string": "Replacement excerpt (required for patch)",
      "tags": ["tag1", "tag2"],
      "rationale": "One sentence explaining why this skill helps future sessions"
    }
  ]
}
"""


def _strip_leading_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Strip an optional leading YAML ``---`` block so ``SkillDocument.content`` stays body-only."""
    fm, body = parse_skill_frontmatter(text or "")
    return fm, body.strip()


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    """Parse a JSON object from raw LLM output (direct, fenced, or balanced braces)."""
    text = (raw or "").strip()
    if not text:
        return None
    for candidate in (text, *(m.group(1).strip() for m in _JSON_FENCE_RE.finditer(text))):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    return None


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt.strip())
                elif item.get("type"):
                    parts.append(f"[{item['type']}]")
            elif isinstance(item, str) and item.strip():
                parts.append(item.strip())
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _scan_proposal_threats(proposal: SkillCurationProposal, *, extra_text: str = "") -> list[str]:
    """Fail-closed prompt-injection / threat scan for proposed skill content."""
    blob = "\n".join(
        p for p in (proposal.name, proposal.description, proposal.content, proposal.new_string, extra_text) if p
    )
    if not blob.strip():
        return []
    try:
        from hermes_core.approval.detection import scan_for_threats

        return [str(f) for f in scan_for_threats(blob, scope="context")]
    except Exception as exc:
        logger.warning("SkillCurator threat scanner failed (%s); failing closed", exc)
        return [f"threat_scanner_error: {type(exc).__name__}"]


class SkillCurator:
    """Dependency-injected post-session skill distillation engine."""

    def __init__(
        self,
        auxiliary_client: AuxiliaryClient,
        skill_source: SkillSource | None,
        config: SkillCuratorConfig | None = None,
        *,
        review_handler: CuratorReviewHandler | CuratorReviewCallable | None = None,
        redactor: SecretRedactor | Callable[[str], str] | None = None,
        hook_registry: HookRegistry | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._auxiliary_client = auxiliary_client
        self._skill_source = skill_source
        self._config = config if config is not None else SkillCuratorConfig()
        self._review_handler = review_handler
        self._redactor = redactor if redactor is not None else SecretRedactor(enabled=True)
        self._hook_registry = hook_registry

    @property
    def config(self) -> SkillCuratorConfig:
        with self._lock:
            return self._config

    def reconfigure(
        self,
        *,
        config: SkillCuratorConfig | None = None,
        review_handler: CuratorReviewHandler | CuratorReviewCallable | None = _UNSET,
        redactor: SecretRedactor | Callable[[str], str] | None = None,
    ) -> None:
        """Thread-safely hot-reconfigure curator policy, review handler, or redactor."""
        if config is not None and not isinstance(config, SkillCuratorConfig):
            raise TypeError(f"config must be SkillCuratorConfig, got {type(config).__name__}")
        with self._lock:
            if config is not None:
                self._config = config
            if review_handler is not _UNSET:
                self._review_handler = review_handler
            if redactor is not None:
                self._redactor = redactor

    def _redact(self, text: str) -> str:
        if not text:
            return text
        if isinstance(self._redactor, SecretRedactor):
            return self._redactor.redact(text)
        if hasattr(self._redactor, "redact") and callable(self._redactor.redact):
            return str(self._redactor.redact(text))
        if callable(self._redactor):
            return str(self._redactor(text))
        return text

    def should_curate(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        force: bool = False,
    ) -> tuple[bool, str]:
        """Return ``(eligible, skip_reason)`` for distilling skills from ``messages``."""
        if self._skill_source is None:
            return False, "No SkillSource configured"
        if not force and not self._config.enabled:
            return False, "SkillCurator is disabled"

        non_system = [m for m in messages if isinstance(m, Mapping) and m.get("role") != "system"]
        if not non_system:
            return False, "Empty conversation trajectory"

        if not force:
            if len(non_system) < DEFAULT_MIN_MESSAGES:
                return (
                    False,
                    f"Message count ({len(non_system)}) below min_messages ({DEFAULT_MIN_MESSAGES})",
                )
            tool_calls = sum(
                len(m.get("tool_calls") or ())
                for m in non_system
                if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list)
            )
            if tool_calls < self._config.min_tool_calls:
                return (
                    False,
                    f"Tool call count ({tool_calls}) below min_tool_calls ({self._config.min_tool_calls})",
                )

        return True, ""

    def format_trajectory(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_chars: int | None = None,
    ) -> str:
        """Compactly serialize ``messages`` and redact all secrets before auxiliary LLM calls."""
        limit = max_chars if (isinstance(max_chars, int) and max_chars > 0) else DEFAULT_MAX_TRAJECTORY_CHARS
        chunks: list[str] = []
        for idx, msg in enumerate(messages):
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "").strip().lower()
            if role == "system":
                continue
            text = _flatten_content(msg.get("content")).strip()
            if role == "tool":
                tname = str(msg.get("name") or "tool")
                if len(text) > _PER_TOOL_RESULT_MAX_CHARS:
                    text = text[:_PER_TOOL_RESULT_MAX_CHARS] + "... [truncated]"
                chunks.append(f"[{idx}] TOOL({tname}): {text}")
                continue
            if role == "assistant":
                lines: list[str] = []
                if text:
                    clipped = text if len(text) <= _PER_TEXT_MSG_MAX_CHARS else text[:_PER_TEXT_MSG_MAX_CHARS] + "..."
                    lines.append(f"[{idx}] ASSISTANT: {clipped}")
                tcs = msg.get("tool_calls")
                if isinstance(tcs, list):
                    for tc in tcs:
                        if not isinstance(tc, Mapping):
                            continue
                        fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
                        name = str(fn.get("name") or tc.get("name") or "unknown")
                        args = str(fn.get("arguments") or tc.get("arguments") or "{}")
                        if len(args) > 400:
                            args = args[:400] + "..."
                        lines.append(f"[{idx}] CALL {name}({args})")
                if lines:
                    chunks.append("\n".join(lines))
                continue
            if text:
                clipped = text if len(text) <= _PER_TEXT_MSG_MAX_CHARS else text[:_PER_TEXT_MSG_MAX_CHARS] + "..."
                chunks.append(f"[{idx}] {role.upper() or 'USER'}: {clipped}")

        joined = "\n\n".join(chunks)
        redacted = self._redact(joined)
        if len(redacted) > limit:
            head = int(limit * 0.65)
            tail = max(0, limit - head - 64)
            redacted = (
                redacted[:head]
                + f"\n... [trajectory truncated from {len(redacted)} chars] ...\n"
                + (redacted[-tail:] if tail > 0 else "")
            )
            redacted = self._redact(redacted)
        return redacted

    def _build_existing_skills_catalog(self) -> str:
        if self._skill_source is None:
            return "(none)"
        try:
            docs = list(self._skill_source.list_skills())
        except Exception as exc:
            logger.debug("SkillCurator failed to list existing skills: %s", exc)
            return "(unavailable)"
        if not docs:
            return "(none)"
        lines: list[str] = []
        for doc in docs:
            tags_str = f" [tags: {', '.join(doc.tags)}]" if doc.tags else ""
            desc = (doc.description or "").strip()[:160]
            lines.append(f"- {doc.name}: {desc}{tags_str}")
        return "\n".join(lines)

    def _parse_proposals(self, raw_response: str) -> tuple[list[SkillCurationProposal], list[str], str | None]:
        """Parse and validate proposals from the auxiliary LLM JSON response."""
        data = _extract_json_object(raw_response)
        if data is None:
            return [], [], "Auxiliary curator returned non-JSON response"
        actions = data.get("actions")
        if actions is None:
            return [], [], None
        if not isinstance(actions, list):
            return [], [], "Auxiliary curator 'actions' field must be a list"

        proposals: list[SkillCurationProposal] = []
        rejected: list[str] = []
        cap = self._config.max_skills_per_session

        for item in actions:
            if len(proposals) >= cap:
                break
            if not isinstance(item, Mapping):
                continue
            action = str(item.get("action") or "").strip().lower()
            name = str(item.get("name") or "").strip().lower()
            if action not in ("create", "patch", "update") or not _VALID_SKILL_NAME_RE.match(name) or ".." in name:
                if name:
                    rejected.append(name)
                continue

            description = self._redact(str(item.get("description") or "").strip())[:240]
            content = self._redact(str(item.get("content") or ""))
            old_string = str(item.get("old_string") or "")
            new_string = self._redact(str(item.get("new_string") or ""))
            rationale = self._redact(str(item.get("rationale") or "").strip())
            raw_tags = item.get("tags")
            tags: tuple[str, ...] = (
                tuple(str(t).strip() for t in raw_tags if isinstance(t, str) and t.strip())
                if isinstance(raw_tags, (list, tuple))
                else ()
            )

            if action in ("create", "update") and not content.strip():
                rejected.append(name)
                continue
            if action == "patch" and not old_string:
                rejected.append(name)
                continue

            proposal = SkillCurationProposal(
                action=action,  # type: ignore[arg-type]
                name=name,
                description=description,
                content=content,
                old_string=old_string,
                new_string=new_string,
                tags=tags,
                rationale=rationale,
            )
            threats = _scan_proposal_threats(proposal)
            if threats:
                logger.warning("SkillCurator rejected proposal '%s' due to threat findings: %s", name, threats)
                rejected.append(name)
                continue
            proposals.append(proposal)

        return proposals, rejected, None

    def _invoke_review_sync(self, proposal: SkillCurationProposal) -> bool:
        if self._review_handler is None:
            return True
        try:
            if isinstance(self._review_handler, CuratorReviewHandler):
                raw = self._review_handler.review(proposal)
            else:
                raw = self._review_handler(proposal)
            return bool(resolve_maybe_awaitable(raw))
        except Exception as exc:
            logger.warning("CuratorReviewHandler failed for '%s' (%s); failing closed", proposal.name, exc)
            return False

    async def _invoke_review_async(self, proposal: SkillCurationProposal) -> bool:
        if self._review_handler is None:
            return True
        try:
            if isinstance(self._review_handler, CuratorReviewHandler):
                raw = self._review_handler.review(proposal)
            else:
                raw = self._review_handler(proposal)
            return bool(await aresolve_maybe_awaitable(raw))
        except Exception as exc:
            logger.warning("CuratorReviewHandler failed for '%s' (%s); failing closed", proposal.name, exc)
            return False

    def _apply_proposal(self, proposal: SkillCurationProposal) -> bool:
        """Apply one threat-cleared, review-approved proposal to ``self._skill_source``."""
        if self._skill_source is None:
            return False
        source = self._skill_source
        try:
            existing = source.get_skill(proposal.name)
        except Exception as exc:
            logger.warning("SkillCurator failed reading '%s': %s", proposal.name, exc)
            return False

        try:
            if proposal.action == "create":
                if existing is not None:
                    logger.debug("SkillCurator skipping duplicate create for existing skill '%s'", proposal.name)
                    return False
                fm, body = _strip_leading_frontmatter(proposal.content)
                if not body:
                    return False
                desc = proposal.description or str(fm.get("description") or f"Distilled skill: {proposal.name}")
                tags = proposal.tags or parse_tags(fm.get("tags"))
                frontmatter: dict[str, Any] = {
                    **fm,
                    "name": proposal.name,
                    "description": desc,
                }
                if tags:
                    frontmatter["tags"] = list(tags)
                doc = SkillDocument(
                    name=proposal.name,
                    description=desc,
                    content=body,
                    tags=tags,
                    frontmatter=frontmatter,
                )
                source.save_skill(doc)
                return True

            if proposal.action == "update":
                fm, body = _strip_leading_frontmatter(proposal.content)
                if not body:
                    return False
                if existing is not None:
                    updated = copy.deepcopy(existing)
                    desc = proposal.description or str(fm.get("description") or updated.description)
                    updated.description = desc
                    updated.content = body
                    tags = proposal.tags or parse_tags(fm.get("tags"))
                    if tags:
                        updated.tags = tags
                    updated.frontmatter = {
                        **updated.frontmatter,
                        **fm,
                        "name": proposal.name,
                        "description": desc,
                    }
                    if updated.tags:
                        updated.frontmatter["tags"] = list(updated.tags)
                    source.save_skill(updated)
                    return True
                desc = proposal.description or str(fm.get("description") or f"Distilled skill: {proposal.name}")
                tags = proposal.tags or parse_tags(fm.get("tags"))
                frontmatter = {**fm, "name": proposal.name, "description": desc}
                if tags:
                    frontmatter["tags"] = list(tags)
                source.save_skill(
                    SkillDocument(
                        name=proposal.name,
                        description=desc,
                        content=body,
                        tags=tags,
                        frontmatter=frontmatter,
                    )
                )
                return True

            if proposal.action == "patch":
                if existing is None:
                    return False
                updated = copy.deepcopy(existing)
                # Try patching body directly first; fall back to full rendered markdown if patch targets frontmatter.
                patched_body, _cnt, _strat, err = fuzzy_find_and_replace(
                    updated.content or "",
                    proposal.old_string,
                    proposal.new_string,
                )
                if err is None:
                    final_body = patched_body.strip()
                    if _scan_proposal_threats(proposal, extra_text=final_body):
                        return False
                    updated.content = final_body
                    if proposal.description:
                        updated.description = proposal.description
                        updated.frontmatter = {**updated.frontmatter, "description": proposal.description}
                    if proposal.tags:
                        updated.tags = proposal.tags
                        updated.frontmatter = {**updated.frontmatter, "tags": list(proposal.tags)}
                    source.save_skill(updated)
                    return True

                full_md = render_skill_markdown(updated)
                patched_md, _cnt2, _strat2, err2 = fuzzy_find_and_replace(
                    full_md,
                    proposal.old_string,
                    proposal.new_string,
                )
                if err2 is not None:
                    logger.debug("SkillCurator patch failed for '%s': %s", proposal.name, err2)
                    return False
                fm, body = _strip_leading_frontmatter(patched_md)
                if not body or _scan_proposal_threats(proposal, extra_text=body):
                    return False
                updated.content = body
                desc = str(fm.get("description") or proposal.description or updated.description)
                updated.description = desc
                updated.frontmatter = {**updated.frontmatter, **fm, "name": proposal.name, "description": desc}
                source.save_skill(updated)
                return True
        except Exception as exc:
            logger.warning("SkillCurator failed applying %s on '%s': %s", proposal.action, proposal.name, exc)
            return False
        return False

    def _run_llm_distillation(
        self,
        messages: Sequence[Mapping[str, Any]],
    ) -> tuple[list[SkillCurationProposal], list[str], str | None]:
        trajectory = self.format_trajectory(messages)
        if not trajectory.strip():
            return [], [], None
        catalog = self._build_existing_skills_catalog()
        user_prompt = (
            f"## Existing Skills Catalog\n{catalog}\n\n"
            f"## Session Trajectory (max {self._config.max_skills_per_session} actions)\n"
            f"<trajectory>\n{trajectory}\n</trajectory>"
        )
        llm_messages = [
            {"role": "system", "content": _CURATOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        raw = self._auxiliary_client.complete_text(
            "curator",
            llm_messages,
            temperature=0.2,
            metadata={"message_count": len(messages)},
        )
        return self._parse_proposals(raw)

    def curate(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        apply: bool | None = None,
        force: bool = False,
    ) -> CurationResult:
        """Distill reusable skills from ``messages`` synchronously."""
        eligible, skip_reason = self.should_curate(messages, force=force)
        if not eligible:
            return CurationResult(status="skipped", skipped_reason=skip_reason)

        try:
            proposals, rejected, parse_err = self._run_llm_distillation(messages)
        except Exception as exc:
            return CurationResult(status="error", error=self._redact(f"{type(exc).__name__}: {exc}"))

        if parse_err is not None:
            return CurationResult(status="error", error=parse_err, rejected=tuple(rejected))

        if not proposals:
            if rejected:
                return CurationResult(
                    status="skipped",
                    proposals=(),
                    rejected=tuple(rejected),
                    skipped_reason="All proposed skills were rejected during validation or threat scanning",
                )
            return CurationResult(status="skipped", skipped_reason="No reusable skills identified")

        effective_apply = self._config.auto_apply if apply is None else bool(apply)
        if not effective_apply:
            return CurationResult(
                status="draft",
                proposals=tuple(proposals),
                rejected=tuple(rejected),
            )

        applied: list[str] = []
        for proposal in proposals:
            if not self._invoke_review_sync(proposal):
                rejected.append(proposal.name)
                continue
            if self._apply_proposal(proposal):
                applied.append(proposal.name)
            else:
                rejected.append(proposal.name)

        if not applied:
            return CurationResult(
                status="skipped",
                proposals=tuple(proposals),
                applied=(),
                rejected=tuple(rejected),
                skipped_reason="All proposed skill updates were rejected or failed to apply",
            )
        return CurationResult(
            status="applied",
            proposals=tuple(proposals),
            applied=tuple(applied),
            rejected=tuple(rejected),
        )

    async def acurate(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        apply: bool | None = None,
        force: bool = False,
    ) -> CurationResult:
        """Async skill distillation offloading the auxiliary LLM call off the event loop."""
        eligible, skip_reason = self.should_curate(messages, force=force)
        if not eligible:
            return CurationResult(status="skipped", skipped_reason=skip_reason)

        try:
            proposals, rejected, parse_err = await asyncio.to_thread(self._run_llm_distillation, messages)
        except Exception as exc:
            return CurationResult(status="error", error=self._redact(f"{type(exc).__name__}: {exc}"))

        if parse_err is not None:
            return CurationResult(status="error", error=parse_err, rejected=tuple(rejected))

        if not proposals:
            if rejected:
                return CurationResult(
                    status="skipped",
                    proposals=(),
                    rejected=tuple(rejected),
                    skipped_reason="All proposed skills were rejected during validation or threat scanning",
                )
            return CurationResult(status="skipped", skipped_reason="No reusable skills identified")

        effective_apply = self._config.auto_apply if apply is None else bool(apply)
        if not effective_apply:
            return CurationResult(
                status="draft",
                proposals=tuple(proposals),
                rejected=tuple(rejected),
            )

        applied: list[str] = []
        for proposal in proposals:
            if not await self._invoke_review_async(proposal):
                rejected.append(proposal.name)
                continue
            ok = await asyncio.to_thread(self._apply_proposal, proposal)
            if ok:
                applied.append(proposal.name)
            else:
                rejected.append(proposal.name)

        if not applied:
            return CurationResult(
                status="skipped",
                proposals=tuple(proposals),
                applied=(),
                rejected=tuple(rejected),
                skipped_reason="All proposed skill updates were rejected or failed to apply",
            )
        return CurationResult(
            status="applied",
            proposals=tuple(proposals),
            applied=tuple(applied),
            rejected=tuple(rejected),
        )


__all__ = [
    "CuratorReviewCallable",
    "CuratorReviewHandler",
    "CurationResult",
    "SkillCurationProposal",
    "SkillCurator",
]
