"""Skills tools (``skills_list``, ``skill_view``, ``skill_manage``) wired strictly to ``SkillSource``.

Preserves Hermes's core skill invariants:
- Progressive disclosure: ``skills_list`` returns compact name/description metadata;
  ``skill_view`` returns the FULL instructional document (STRICTLY NO ``offset``/``limit``
  pagination on instructional skill views!).
- ``skill_manage`` supports creating, patching (with Hermes's fuzzy matcher), editing,
  attaching/removing supporting files, and deleting skills via ``SkillSource.save_skill``
  and ``SkillSource.delete_skill``.
- Zero ``~/.hermes`` access, zero ``os.environ`` reads, zero module-global caches.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any, Optional

from hermes_core.runtime.protocols import SkillDocument, SkillSource
from hermes_core.tools.builtin.patch_engine import format_no_match_hint, fuzzy_find_and_replace
from hermes_core.tools.registry import ToolExecutionContext, ToolRegistry, tool_error

MAX_NAME_LENGTH = 64
MAX_DESCRIPTION_LENGTH = 1024
MAX_SKILL_CONTENT_CHARS = 100_000
MAX_SKILL_FILE_BYTES = 1_048_576
VALID_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
ALLOWED_SUBDIRS: frozenset[str] = frozenset({"references", "templates", "scripts", "assets"})
_FRONTMATTER_END_RE = re.compile(r"\n---\s*\n")


def _has_traversal(path_str: str) -> bool:
    normalized = path_str.replace("\\", "/")
    return ".." in normalized.split("/")


def _validate_lookup_name(name: Any) -> Optional[str]:
    if not isinstance(name, str) or not name.strip():
        return "Skill name must be a non-empty string."
    candidate = name.strip()
    win = PureWindowsPath(candidate)
    if PurePosixPath(candidate).is_absolute() or win.is_absolute() or win.drive:
        return "Skill name must be a relative identifier, not an absolute path."
    if _has_traversal(candidate):
        return "Skill name cannot contain '..' path traversal components."
    return None


def _validate_skill_identifier(name: str, label: str = "Skill name") -> Optional[str]:
    if not name:
        return f"{label} is required."
    if len(name) > MAX_NAME_LENGTH:
        return f"{label} exceeds {MAX_NAME_LENGTH} characters."
    if not VALID_NAME_RE.match(name):
        return (
            f"Invalid {label.lower()} '{name}'. Use lowercase letters, numbers, "
            "hyphens, dots, and underscores; must start with a letter or digit."
        )
    return None


def _validate_category(category: Optional[str]) -> Optional[str]:
    if category is None or (isinstance(category, str) and not category.strip()):
        return None
    if not isinstance(category, str):
        return "Category must be a string."
    cleaned = category.strip()
    if "/" in cleaned or "\\" in cleaned:
        return f"Invalid category '{cleaned}'. Categories must be a single directory name."
    return _validate_skill_identifier(cleaned, label="Category")


def _validate_supporting_file_path(file_path: str) -> Optional[str]:
    if not isinstance(file_path, str) or not file_path.strip():
        return "file_path is required."
    cleaned = file_path.strip().replace("\\", "/")
    if PurePosixPath(cleaned).is_absolute() or PureWindowsPath(file_path).drive:
        return "file_path must be relative to the skill directory."
    if _has_traversal(cleaned):
        return "Path traversal ('..') is not allowed in file_path."
    parts = [p for p in cleaned.split("/") if p]
    if not parts or parts[0] not in ALLOWED_SUBDIRS:
        allowed = ", ".join(sorted(ALLOWED_SUBDIRS))
        return f"Supporting file must be under one of: {allowed}. Got: '{file_path}'"
    if len(parts) < 2:
        return f"Provide a file path, not just a directory. Example: '{parts[0]}/guide.md'"
    return None


def _parse_yaml_frontmatter(content: str) -> tuple[dict[str, Any], str, Optional[str]]:
    """Parse YAML frontmatter from SKILL.md content -> ``(frontmatter, body, error)``."""
    if not isinstance(content, str) or not content.strip():
        return {}, "", "Content cannot be empty."
    text = content.lstrip("\ufeff")
    if not text.startswith("---"):
        return {}, text, "SKILL.md must start with YAML frontmatter ('---')."
    end_match = _FRONTMATTER_END_RE.search(text[3:])
    if not end_match:
        return {}, text, "SKILL.md frontmatter is not closed with a closing '---' line."
    raw_yaml = text[3 : end_match.start() + 3]
    body = text[end_match.end() + 3 :]
    if not body.strip():
        return {}, body, "SKILL.md must have instructional content after the frontmatter."

    parsed: Any = None
    try:
        from ruamel.yaml import YAML

        loader = YAML(typ="safe")
        parsed = loader.load(raw_yaml)
    except ImportError:
        try:
            import yaml  # type: ignore[import-untyped]

            parsed = yaml.safe_load(raw_yaml)
        except ImportError:
            parsed = _fallback_parse_frontmatter(raw_yaml)
        except Exception as exc:
            return {}, body, f"YAML frontmatter parse error: {exc}"
    except Exception as exc:
        return {}, body, f"YAML frontmatter parse error: {exc}"

    if not isinstance(parsed, dict):
        return {}, body, "Frontmatter must be a YAML mapping (key: value pairs)."
    for required in ("name", "description"):
        if not parsed.get(required):
            return parsed, body, f"Frontmatter must include '{required}'."
    desc = str(parsed["description"])
    if len(desc) > MAX_DESCRIPTION_LENGTH:
        return parsed, body, f"Description exceeds {MAX_DESCRIPTION_LENGTH} characters."
    return parsed, body, None


def _fallback_parse_frontmatter(raw_yaml: str) -> dict[str, Any]:
    """Minimal key: value fallback parser when no YAML library is installed."""
    out: dict[str, Any] = {}
    for line in raw_yaml.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        k, _, v = stripped.partition(":")
        val = v.strip().strip("\"'")
        if val.startswith("[") and val.endswith("]"):
            out[k.strip()] = [
                item.strip().strip("\"'") for item in val[1:-1].split(",") if item.strip()
            ]
        else:
            out[k.strip()] = val
    return out


def _group_linked_files(files: dict[str, str]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for rel_path in sorted(files):
        top = rel_path.split("/", 1)[0] if "/" in rel_path else "other"
        grouped.setdefault(top, []).append(rel_path)
    return grouped


def _extract_tags(frontmatter: dict[str, Any]) -> tuple[str, ...]:
    raw = frontmatter.get("tags")
    if isinstance(raw, (list, tuple)):
        return tuple(str(t).strip() for t in raw if str(t).strip())
    if isinstance(raw, str) and raw.strip():
        cleaned = raw.strip().strip("[]")
        return tuple(t.strip().strip("\"'") for t in cleaned.split(",") if t.strip())
    return ()


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def skills_list_tool(
    *,
    source: Optional[SkillSource],
    category: Optional[str] = None,
) -> str:
    """List available skills (name, description, category, tags)."""
    if source is None:
        return tool_error("SkillSource is not configured in this execution context.", success=False)
    try:
        docs = source.list_skills(category=category)
    except Exception as exc:
        return tool_error(f"Failed to list skills: {exc}", success=False)

    items = sorted(
        [
            {
                "name": doc.name,
                "description": doc.description,
                "category": doc.category or None,
                "tags": list(doc.tags) if doc.tags else [],
            }
            for doc in docs
        ],
        key=lambda s: (s.get("category") or "", s["name"]),
    )
    categories = sorted({str(s["category"]) for s in items if s.get("category")})
    if not items:
        return json.dumps(
            {
                "success": True,
                "skills": [],
                "categories": [],
                "count": 0,
                "message": "No skills available.",
            },
            ensure_ascii=False,
        )
    return json.dumps(
        {
            "success": True,
            "skills": items,
            "categories": categories,
            "count": len(items),
            "hint": "Use skill_view(name) to load a skill's complete instructions and linked files.",
        },
        ensure_ascii=False,
    )


def skill_view_tool(
    *,
    source: Optional[SkillSource],
    name: str,
    file_path: Optional[str] = None,
) -> str:
    """Load a skill's complete content or one of its supporting files (never paginated)."""
    if source is None:
        return tool_error("SkillSource is not configured in this execution context.", success=False)
    if err := _validate_lookup_name(name):
        return tool_error(err, success=False)

    skill_name = name.strip()
    try:
        doc = source.get_skill(skill_name)
    except Exception as exc:
        return tool_error(f"Failed to read skill '{skill_name}': {exc}", success=False)

    if doc is None:
        try:
            available = [d.name for d in source.list_skills()[:20]]
        except Exception:
            available = []
        return tool_error(
            f"Skill '{skill_name}' not found.",
            success=False,
            available_skills=available,
            hint="Use skills_list to see available skills.",
        )

    if file_path is not None and str(file_path).strip():
        rel = str(file_path).strip().replace("\\", "/").lstrip("/")
        if _has_traversal(rel) or PurePosixPath(rel).is_absolute():
            return tool_error("file_path must be a relative path within the skill.", success=False)
        file_content = source.get_skill_file(doc.name, rel)
        if file_content is None:
            return tool_error(
                f"File '{rel}' not found in skill '{doc.name}'.",
                success=False,
                available_files=sorted(doc.files.keys()),
            )
        return json.dumps(
            {
                "success": True,
                "name": doc.name,
                "file_path": rel,
                "content": file_content,
            },
            ensure_ascii=False,
        )

    linked = _group_linked_files(doc.files) if doc.files else None
    payload: dict[str, Any] = {
        "success": True,
        "name": doc.name,
        "description": doc.description,
        "category": doc.category or None,
        "tags": list(doc.tags),
        "content": doc.content,
        "linked_files": linked,
    }
    if linked:
        payload["usage_hint"] = (
            "To view a linked file, call skill_view(name, file_path) with one of the paths in linked_files."
        )
    if doc.metadata:
        payload["metadata"] = dict(doc.metadata)
    return json.dumps(payload, ensure_ascii=False)


def _reconstruct_full_skill_markdown(doc: SkillDocument) -> str:
    """Return full SKILL.md text with YAML frontmatter for editing/patching regardless of backend."""
    raw = doc.content or ""
    stripped = raw.lstrip("\ufeff")
    if stripped.startswith("---\n") or stripped.startswith("---\r\n"):
        return raw
    from hermes_core.persistence.base import render_skill_markdown

    return render_skill_markdown(doc)


def _apply_skill_op(source: SkillSource, op: dict[str, Any]) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    action = str(op.get("action") or "").strip().lower()
    name = str(op.get("name") or "").strip()
    if err := _validate_lookup_name(name):
        return None, err

    if action == "create":
        if err := _validate_skill_identifier(name):
            return None, err
        category = op.get("category")
        if err := _validate_category(category):
            return None, err
        content = op.get("content")
        if not isinstance(content, str):
            return None, "'content' is required for create."
        if len(content) > MAX_SKILL_CONTENT_CHARS:
            return None, f"SKILL.md content exceeds {MAX_SKILL_CONTENT_CHARS:,} characters."
        frontmatter, body, fm_err = _parse_yaml_frontmatter(content)
        if fm_err:
            return None, fm_err
        if source.get_skill(name) is not None:
            return None, f"Skill '{name}' already exists."
        doc = SkillDocument(
            name=name,
            description=str(frontmatter.get("description", "")),
            content=body.lstrip("\r\n"),
            category=str(category or "").strip(),
            tags=_extract_tags(frontmatter),
            frontmatter=frontmatter,
        )
        source.save_skill(doc)
        return {"action": "create", "name": name, "message": f"Skill '{name}' created."}, None

    if action in ("edit", "patch"):
        existing = source.get_skill(name)
        if existing is None:
            return None, f"Skill '{name}' not found."
        content = op.get("content")
        old_string = op.get("old_string")
        new_string = op.get("new_string")
        file_path = op.get("file_path")

        if action == "edit" or (content and old_string is None and new_string is None):
            if not isinstance(content, str):
                return None, "'content' is required for full rewrite."
            if len(content) > MAX_SKILL_CONTENT_CHARS:
                return None, f"SKILL.md content exceeds {MAX_SKILL_CONTENT_CHARS:,} characters."
            frontmatter, body, fm_err = _parse_yaml_frontmatter(content)
            if fm_err:
                return None, fm_err
            updated = copy.deepcopy(existing)
            updated.content = body.lstrip("\r\n")
            updated.description = str(frontmatter.get("description", existing.description))
            updated.frontmatter = frontmatter
            updated.tags = _extract_tags(frontmatter) or existing.tags
            source.save_skill(updated)
            return {"action": action, "name": name, "message": f"Skill '{name}' updated."}, None

        if not isinstance(old_string, str) or not old_string:
            return None, "'old_string' is required for targeted patch."
        if not isinstance(new_string, str):
            return None, "'new_string' is required for targeted patch."

        updated = copy.deepcopy(existing)
        if file_path:
            if err := _validate_supporting_file_path(str(file_path)):
                return None, err
            rel = str(file_path).strip().replace("\\", "/").lstrip("/")
            if rel not in updated.files:
                return None, f"Supporting file '{rel}' not found in skill '{name}'."
            target_text = updated.files[rel]
        else:
            rel = "SKILL.md"
            target_text = _reconstruct_full_skill_markdown(updated)

        notes: list[str] = []
        patched, count, _strategy, match_err = fuzzy_find_and_replace(
            target_text,
            old_string,
            new_string,
            replace_all=bool(op.get("replace_all", False)),
            correction_notes=notes,
        )
        if match_err:
            hint = format_no_match_hint(match_err, count, old_string, target_text)
            return None, match_err + hint
        if len(patched) > MAX_SKILL_CONTENT_CHARS:
            return None, f"{rel} exceeds {MAX_SKILL_CONTENT_CHARS:,} characters after patch."

        if file_path:
            updated.files[rel] = patched
        else:
            frontmatter, body, fm_err = _parse_yaml_frontmatter(patched)
            if fm_err:
                return None, f"Patch would break SKILL.md frontmatter: {fm_err}"
            updated.content = body.lstrip("\r\n")
            updated.description = str(frontmatter.get("description", updated.description))
            updated.frontmatter = frontmatter
            updated.tags = _extract_tags(frontmatter) or updated.tags

        source.save_skill(updated)
        out: dict[str, Any] = {
            "action": "patch",
            "name": name,
            "file_path": rel,
            "replacements": count,
            "message": f"Patched {rel} in skill '{name}'.",
        }
        if notes:
            out["note"] = "\n".join(notes)
        return out, None

    if action == "write_file":
        file_path = str(op.get("file_path") or "").strip()
        if err := _validate_supporting_file_path(file_path):
            return None, err
        file_content = op.get("file_content")
        if not isinstance(file_content, str):
            return None, "'file_content' is required for write_file."
        if len(file_content.encode("utf-8")) > MAX_SKILL_FILE_BYTES:
            return None, f"Supporting file exceeds {MAX_SKILL_FILE_BYTES:,} bytes."
        existing = source.get_skill(name)
        if existing is None:
            return None, f"Skill '{name}' not found. Create it first."
        rel = file_path.replace("\\", "/").lstrip("/")
        updated = copy.deepcopy(existing)
        updated.files[rel] = file_content
        source.save_skill(updated)
        return {
            "action": "write_file",
            "name": name,
            "file_path": rel,
            "message": f"Wrote '{rel}' to skill '{name}'.",
        }, None

    if action == "remove_file":
        file_path = str(op.get("file_path") or "").strip()
        if err := _validate_supporting_file_path(file_path):
            return None, err
        existing = source.get_skill(name)
        if existing is None:
            return None, f"Skill '{name}' not found."
        rel = file_path.replace("\\", "/").lstrip("/")
        remove = getattr(source, "remove_skill_file", None)
        if callable(remove):
            if not remove(name, rel):
                return None, f"Writable file '{rel}' not found in skill '{name}'."
        else:
            if rel not in existing.files:
                return None, f"File '{rel}' not found in skill '{name}'."
            updated = copy.deepcopy(existing)
            del updated.files[rel]
            source.save_skill(updated)
            if source.get_skill_file(name, rel) is not None:
                return None, f"Skill source did not remove '{rel}' from '{name}'."
        return {
            "action": "remove_file",
            "name": name,
            "file_path": rel,
            "message": f"Removed '{rel}' from skill '{name}'.",
        }, None

    if action == "delete":
        deleted = source.delete_skill(name)
        if not deleted:
            return None, f"Skill '{name}' not found."
        return {"action": "delete", "name": name, "message": f"Skill '{name}' deleted."}, None

    return None, f"Unknown skill_manage action '{action}'. Use: create, patch, edit, write_file, remove_file, delete."


def skill_manage_tool(
    *,
    source: Optional[SkillSource],
    operations: Optional[list[dict[str, Any]]] = None,
    action: Optional[str] = None,
    name: Optional[str] = None,
    content: Optional[str] = None,
    category: Optional[str] = None,
    file_path: Optional[str] = None,
    file_content: Optional[str] = None,
    old_string: Optional[str] = None,
    new_string: Optional[str] = None,
    replace_all: bool = False,
) -> str:
    """Create, patch, update supporting files, or delete skills via *source*."""
    if source is None:
        return tool_error("SkillSource is not configured in this execution context.", success=False)

    ops_list: list[dict[str, Any]]
    if operations is not None:
        if not isinstance(operations, list) or not operations:
            return tool_error("operations must be a non-empty list of operation objects.", success=False)
        ops_list = []
        for idx, item in enumerate(operations):
            if not isinstance(item, dict):
                return tool_error(f"operations[{idx}] must be an object.", success=False)
            merged = dict(item)
            if not merged.get("name") and name:
                merged["name"] = name
            ops_list.append(merged)
    else:
        if not action:
            return tool_error(
                "Missing required parameter 'operations' (or top-level 'action' and 'name').",
                success=False,
            )
        ops_list = [
            {
                "action": action,
                "name": name or "",
                "content": content,
                "category": category,
                "file_path": file_path,
                "file_content": file_content,
                "old_string": old_string,
                "new_string": new_string,
                "replace_all": replace_all,
            }
        ]

    applied: list[dict[str, Any]] = []
    try:
        for idx, op in enumerate(ops_list, start=1):
            res, err = _apply_skill_op(source, op)
            if err:
                return tool_error(f"Operation {idx} failed: {err}", success=False, applied=applied)
            if res is not None:
                applied.append(res)
    except PermissionError as exc:
        return tool_error(f"Skill source is read-only: {exc}", success=False)
    except Exception as exc:
        return tool_error(f"Skill operation failed: {exc}", success=False)

    if len(applied) == 1:
        return json.dumps({"success": True, **applied[0]}, ensure_ascii=False)
    return json.dumps({"success": True, "applied": applied, "count": len(applied)}, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Schemas & registration
# ---------------------------------------------------------------------------

SKILLS_LIST_SCHEMA: dict[str, Any] = {
    "name": "skills_list",
    "description": "List available skills (name and compact description metadata).",
    "parameters": {
        "type": "object",
        "properties": {
            "category": {
                "type": "string",
                "description": "Optional category filter to narrow results.",
            }
        },
        "required": [],
    },
}

# Strictly NO offset/limit parameters on instructional skill views (Hermes invariant).
SKILL_VIEW_SCHEMA: dict[str, Any] = {
    "name": "skill_view",
    "description": (
        "Load a skill's complete SKILL.md instructions, or one of its linked references, "
        "templates, scripts, or assets. Always returns the full document without pagination."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "The skill name (use skills_list to see available skills).",
            },
            "file_path": {
                "type": "string",
                "description": (
                    "Optional relative path to a linked file inside the skill "
                    "(e.g. 'references/api.md', 'templates/config.yaml'). Omit for SKILL.md."
                ),
            },
        },
        "required": ["name"],
    },
}

SKILL_MANAGE_SCHEMA: dict[str, Any] = {
    "name": "skill_manage",
    "description": (
        "Create, update, attach or remove supporting files, or delete reusable procedural skills. "
        "Pass an 'operations' array of actions ('create', 'patch', 'edit', 'write_file', "
        "'remove_file', 'delete')."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "operations": {
                "type": "array",
                "description": "Ordered list of skill operations (a single edit is a one-item list).",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Skill identifier (lowercase, max 64 chars)."},
                        "action": {
                            "type": "string",
                            "enum": ["create", "patch", "edit", "write_file", "remove_file", "delete"],
                        },
                        "content": {
                            "type": "string",
                            "description": "Full SKILL.md content (YAML frontmatter + markdown body) for create/edit.",
                        },
                        "category": {
                            "type": "string",
                            "description": "Optional single-segment category name for create.",
                        },
                        "old_string": {
                            "type": "string",
                            "description": "Text to find and replace for targeted patch.",
                        },
                        "new_string": {
                            "type": "string",
                            "description": "Replacement text for targeted patch.",
                        },
                        "replace_all": {
                            "type": "boolean",
                            "description": "Replace all occurrences during patch.",
                            "default": False,
                        },
                        "file_path": {
                            "type": "string",
                            "description": "Relative supporting file path under references/, templates/, scripts/, or assets/.",
                        },
                        "file_content": {
                            "type": "string",
                            "description": "Full text for write_file.",
                        },
                    },
                    "required": ["name", "action"],
                },
            },
        },
        "required": ["operations"],
    },
}


def _check_skills(ctx: Optional[ToolExecutionContext] = None) -> bool:
    return ctx is None or ctx.skill_source is not None


def _handle_skills_list(args: dict[str, Any], ctx: Optional[ToolExecutionContext] = None) -> str:
    return skills_list_tool(
        source=ctx.skill_source if ctx is not None else None,
        category=args.get("category"),
    )


def _handle_skill_view(args: dict[str, Any], ctx: Optional[ToolExecutionContext] = None) -> str:
    return skill_view_tool(
        source=ctx.skill_source if ctx is not None else None,
        name=args.get("name", ""),
        file_path=args.get("file_path"),
    )


def _handle_skill_manage(args: dict[str, Any], ctx: Optional[ToolExecutionContext] = None) -> str:
    return skill_manage_tool(
        source=ctx.skill_source if ctx is not None else None,
        operations=args.get("operations"),
        action=args.get("action"),
        name=args.get("name"),
        content=args.get("content"),
        category=args.get("category"),
        file_path=args.get("file_path"),
        file_content=args.get("file_content"),
        old_string=args.get("old_string"),
        new_string=args.get("new_string"),
        replace_all=bool(args.get("replace_all", False)),
    )


def register_skills_tools(registry: ToolRegistry) -> None:
    """Register ``skills_list``, ``skill_view``, and ``skill_manage`` into *registry*."""
    registry.register(
        name="skills_list",
        toolset="skills",
        schema=SKILLS_LIST_SCHEMA,
        handler=_handle_skills_list,
        check_fn=_check_skills,
        emoji="📚",
        is_builtin=True,
    )
    registry.register(
        name="skill_view",
        toolset="skills",
        schema=SKILL_VIEW_SCHEMA,
        handler=_handle_skill_view,
        check_fn=_check_skills,
        emoji="📚",
        is_builtin=True,
    )
    registry.register(
        name="skill_manage",
        toolset="skills",
        schema=SKILL_MANAGE_SCHEMA,
        handler=_handle_skill_manage,
        check_fn=_check_skills,
        emoji="📝",
        compat_args=(
            "action",
            "name",
            "content",
            "category",
            "file_path",
            "file_content",
            "old_string",
            "new_string",
            "replace_all",
        ),
        is_builtin=True,
    )


__all__ = [
    "ALLOWED_SUBDIRS",
    "MAX_DESCRIPTION_LENGTH",
    "MAX_NAME_LENGTH",
    "MAX_SKILL_CONTENT_CHARS",
    "SKILLS_LIST_SCHEMA",
    "SKILL_MANAGE_SCHEMA",
    "SKILL_VIEW_SCHEMA",
    "register_skills_tools",
    "skill_manage_tool",
    "skill_view_tool",
    "skills_list_tool",
]
