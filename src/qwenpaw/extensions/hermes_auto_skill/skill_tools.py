# -*- coding: utf-8 -*-
# flake8: noqa: E501
# pylint: disable=line-too-long
"""Workspace skill tools: skills_list, skill_view, skill_manage.

These operate on the current agent workspace ``skills/`` directory and
``skill.json`` manifest. Persistence logic lives in
``workspace_skill_store`` (no dependency on :class:`~qwenpaw.agents.skills_manager.SkillService`).
Skill tools use explicit JSON schemas (``SKILLS_LIST_JSON_SCHEMA``,
``SKILL_VIEW_JSON_SCHEMA``, ``SKILL_MANAGE_JSON_SCHEMA``) aligned with Hermes
Agent so optional string fields are not advertised with ``default: null`` /
``anyOf`` (AgentScope auto-schema from ``str | None`` encourages models to
emit explicit null).
"""

import json
import logging
import os
import re
import tempfile
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Literal

import yaml
from agentscope.message import TextBlock
from agentscope.tool import ToolResponse

from .fuzzy_match import format_no_match_hint, fuzzy_find_and_replace
from .skills_guard import SkillScanBlocked
from .workspace_skill_store import (
    create_workspace_skill,
    delete_workspace_skill,
    disable_workspace_skill,
    ensure_skill_dir_exists,
    is_workspace_builtin,
    list_skill_summaries,
    normalize_skill_dir_name,
    read_text_file_with_encoding_fallback,
    resolve_skills_dir,
    save_skill_skill_md,
    scan_skill_dir_or_raise,
    workspace_dir_for_tools,
)

logger = logging.getLogger(__name__)

# Set to True when skill_manage mutates workspace skills (for post-run reload).
skill_workspace_mutation_occurred: ContextVar[bool] = ContextVar(
    "skill_workspace_mutation_occurred",
    default=False,
)

_MAX_SKILL_MD_CHARS = 100_000
_MAX_DESCRIPTION_LENGTH = 1024
_MAX_SUPPORTING_FILE_BYTES = 1_048_576
_ALLOWED_SUBDIRS = frozenset({"references", "templates", "scripts", "assets"})
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")

def _workspace_dir() -> Path:
    return workspace_dir_for_tools()


def _json_tool_response(payload: dict[str, Any]) -> ToolResponse:
    return ToolResponse(
        content=[
            TextBlock(
                type="text",
                text=json.dumps(payload, ensure_ascii=False),
            ),
        ],
    )


def _validate_skill_name(name: str) -> str | None:
    if not name or not name.strip():
        return "Skill name is required."
    n = name.strip()
    if len(n) > 64:
        return "Skill name exceeds 64 characters."
    if not _NAME_RE.match(n):
        return (
            "Invalid skill name. Use lowercase letters, numbers, "
            "hyphens, dots, and underscores; must start with a letter or digit."
        )
    return None


def _validate_support_path(rel: str) -> str | None:
    if not rel or not str(rel).strip():
        return "file_path is required."
    normalized = str(rel).replace("\\", "/").strip()
    if ".." in normalized or normalized.startswith("/"):
        return "Invalid path."
    parts = Path(normalized).parts
    if not parts or parts[0] not in _ALLOWED_SUBDIRS:
        allowed = ", ".join(sorted(_ALLOWED_SUBDIRS))
        return f"Path must start with one of: {allowed}"
    if len(parts) < 2:
        return "Provide a file path under a subdirectory, e.g. references/notes.md"
    return None


def _resolve_under_skill(skill_dir: Path, rel: str) -> tuple[Path | None, str | None]:
    err = _validate_support_path(rel)
    if err:
        return None, err
    normalized = rel.replace("\\", "/").strip()
    target = (skill_dir / normalized).resolve()
    root = skill_dir.resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return None, "Path escapes skill directory."
    return target, None


def _validate_category(category: str | None) -> str | None:
    if category is None:
        return None
    if not isinstance(category, str):
        return "Category must be a string."
    cat = category.strip()
    if not cat:
        return None
    if "/" in cat or "\\" in cat:
        return (
            f"Invalid category '{cat}'. Use lowercase letters, numbers, "
            "hyphens, dots, and underscores. Categories must be a single segment."
        )
    if len(cat) > 64:
        return "Category exceeds 64 characters."
    if not _NAME_RE.match(cat):
        return (
            f"Invalid category '{cat}'. Use lowercase letters, numbers, "
            "hyphens, dots, and underscores."
        )
    return None


def _validate_frontmatter(content: str) -> str | None:
    if not content.strip():
        return "Content cannot be empty."
    if not content.startswith("---"):
        return (
            "SKILL.md must start with YAML frontmatter (---). "
            "See existing skills for format."
        )
    end_match = re.search(r"\n---\s*\n", content[3:])
    if not end_match:
        return "SKILL.md frontmatter is not closed. Ensure you have a closing '---' line."
    yaml_content = content[3 : end_match.start() + 3]
    try:
        parsed = yaml.safe_load(yaml_content)
    except yaml.YAMLError as exc:
        return f"YAML frontmatter parse error: {exc}"
    if not isinstance(parsed, dict):
        return "Frontmatter must be a YAML mapping (key: value pairs)."
    if "name" not in parsed:
        return "Frontmatter must include 'name' field."
    if "description" not in parsed:
        return "Frontmatter must include 'description' field."
    if len(str(parsed["description"])) > _MAX_DESCRIPTION_LENGTH:
        return f"Description exceeds {_MAX_DESCRIPTION_LENGTH} characters."
    body = content[end_match.end() + 3 :].strip()
    if not body:
        return (
            "SKILL.md must have content after the frontmatter "
            "(instructions, procedures, etc.)."
        )
    return None


def _validate_content_size(content: str, label: str = "SKILL.md") -> str | None:
    if len(content) > _MAX_SKILL_MD_CHARS:
        return (
            f"{label} content is {len(content):,} characters "
            f"(limit: {_MAX_SKILL_MD_CHARS:,}). "
            "Consider splitting into supporting files under references/ or templates/."
        )
    return None


def _atomic_write_text(
    file_path: Path,
    content: str,
    encoding: str = "utf-8",
) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(
        dir=str(file_path.parent),
        prefix=f".{file_path.name}.tmp.",
        suffix="",
    )
    try:
        with os.fdopen(fd, "w", encoding=encoding) as handle:
            handle.write(content)
        os.replace(temp_path, file_path)
    except Exception:
        try:
            os.unlink(temp_path)
        except OSError:
            logger.error(
                "Failed to remove temporary file %s during atomic write",
                temp_path,
                exc_info=True,
            )
        raise


def _workspace_skill_dir(ws: Path, skill_key: str) -> Path | None:
    """Canonical workspace path: ``<workspace>/skills/<skill_key>/`` (flat layout)."""
    return ensure_skill_dir_exists(ws, skill_key)


def _skill_dir_display(ws: Path, skill_dir: Path) -> str:
    try:
        return str(skill_dir.relative_to(ws))
    except ValueError:
        return str(skill_dir)


def _is_builtin_skill(ws: Path, name: str) -> bool:
    return is_workspace_builtin(ws, name)


def _parse_frontmatter_dict(content: str) -> dict[str, Any]:
    if not content.strip().startswith("---"):
        return {}
    end_match = re.search(r"\n---\s*\n", content[3:])
    if not end_match:
        return {}
    yaml_content = content[3 : end_match.start() + 3]
    try:
        parsed = yaml.safe_load(yaml_content)
    except yaml.YAMLError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _parse_tags(tags_value: Any) -> list[str]:
    if not tags_value:
        return []
    if isinstance(tags_value, list):
        return [str(t).strip() for t in tags_value if t]
    tags_value = str(tags_value).strip()
    if tags_value.startswith("[") and tags_value.endswith("]"):
        tags_value = tags_value[1:-1]
    return [
        t.strip().strip("\"'")
        for t in tags_value.split(",")
        if t.strip()
    ]


def _collect_linked_files(skill_dir: Path) -> dict[str, list[str]]:
    linked: dict[str, list[str]] = {}
    references_dir = skill_dir / "references"
    if references_dir.exists():
        linked["references"] = sorted(
            str(f.relative_to(skill_dir))
            for f in references_dir.glob("*.md")
        )

    templates_dir = skill_dir / "templates"
    if templates_dir.exists():
        template_files: list[str] = []
        for ext in ("*.md", "*.py", "*.yaml", "*.yml", "*.json", "*.tex", "*.sh"):
            template_files.extend(
                str(f.relative_to(skill_dir)) for f in templates_dir.rglob(ext)
            )
        if template_files:
            linked["templates"] = sorted(set(template_files))

    assets_dir = skill_dir / "assets"
    if assets_dir.exists():
        asset_files = sorted(
            str(f.relative_to(skill_dir))
            for f in assets_dir.rglob("*")
            if f.is_file()
        )
        if asset_files:
            linked["assets"] = asset_files

    scripts_dir = skill_dir / "scripts"
    if scripts_dir.exists():
        script_files: list[str] = []
        for ext in ("*.py", "*.sh", "*.bash", "*.js", "*.ts", "*.rb"):
            script_files.extend(
                str(f.relative_to(skill_dir)) for f in scripts_dir.glob(ext)
            )
        if script_files:
            linked["scripts"] = sorted(set(script_files))

    return linked


def _group_available_files(skill_dir: Path) -> dict[str, list[str]]:
    available: dict[str, list[str]] = {
        "references": [],
        "templates": [],
        "assets": [],
        "scripts": [],
        "other": [],
    }
    for found in skill_dir.rglob("*"):
        if not found.is_file() or found.name == "SKILL.md":
            continue
        rel = str(found.relative_to(skill_dir))
        if rel.startswith("references/"):
            available["references"].append(rel)
        elif rel.startswith("templates/"):
            available["templates"].append(rel)
        elif rel.startswith("assets/"):
            available["assets"].append(rel)
        elif rel.startswith("scripts/"):
            available["scripts"].append(rel)
        elif found.suffix in {
            ".md",
            ".py",
            ".yaml",
            ".yml",
            ".json",
            ".tex",
            ".sh",
        }:
            available["other"].append(rel)
    return {k: v for k, v in available.items() if v}


async def skills_list(category: str | None = None) -> ToolResponse:
    """List available workspace skills (progressive disclosure tier 1 — minimal metadata).

    Returns name, description, category, and source. Use skill_view(name) to load
    full content. Use skill_manage to create or update skills.

    Args:
        category (`str`, optional):
            Optional category filter to narrow results (exact match). Omit to
            list all skills in this workspace.
    """
    try:
        ws = _workspace_dir()
        rows: list[dict[str, Any]] = list_skill_summaries(ws)
        if category and str(category).strip():
            cat = str(category).strip()
            rows = [r for r in rows if r.get("category") == cat]
        rows.sort(key=lambda r: (r.get("category") or "", r.get("name") or ""))
        categories = sorted({r.get("category") for r in rows if r.get("category")})
        return _json_tool_response(
            {
                "success": True,
                "skills": rows,
                "categories": categories,
                "count": len(rows),
                "hint": (
                    "Use skill_view(name) for full SKILL.md, linked files, and tags; "
                    "skill_manage to edit."
                ),
            },
        )
    except Exception as exc:
        logger.warning("skills_list failed: %s", exc, exc_info=True)
        return _json_tool_response({"success": False, "error": str(exc)})


async def skill_view(
    name: str,
    file_path: str | None = None,
) -> ToolResponse:
    """Load skill instructions, workflows, scripts, and templates from this workspace.

    Skills allow loading information about specific tasks and workflows, as well
    as scripts and templates. The first call (no file_path) returns SKILL.md
    content plus a linked_files dict listing references/, templates/, scripts/,
    and assets/, along with tags and related_skills. Call again with file_path
    to load a linked file on demand.

    Args:
        name (`str`):
            The skill name (use skills_list to see available skills). Must exist
            under this workspace's skills/ directory.
        file_path (`str`, optional):
            Path to a linked file within the skill, e.g. references/api.md,
            templates/config.yaml, or scripts/validate.py. Omit to get the main
            SKILL.md content.
    """
    try:
        err = _validate_skill_name(name or "")
        if err:
            return _json_tool_response({"success": False, "error": err})
        try:
            skill_key = normalize_skill_dir_name(name.strip())
        except ValueError as exc:
            return _json_tool_response({"success": False, "error": str(exc)})
        ws = _workspace_dir()
        root = resolve_skills_dir(ws) / skill_key
        skill_md = root / "SKILL.md"
        if not skill_md.is_file():
            return _json_tool_response(
                {
                    "success": False,
                    "error": f"Skill '{skill_key}' not found in this workspace.",
                },
            )
        if not file_path:
            text = read_text_file_with_encoding_fallback(skill_md)
            frontmatter = _parse_frontmatter_dict(text)
            metadata = frontmatter.get("metadata")
            hermes_meta: dict[str, Any] = {}
            if isinstance(metadata, dict):
                hermes_meta = metadata.get("hermes") or {}
                if not isinstance(hermes_meta, dict):
                    hermes_meta = {}
            tags = _parse_tags(
                hermes_meta.get("tags") or frontmatter.get("tags", ""),
            )
            related_skills = _parse_tags(
                hermes_meta.get("related_skills")
                or frontmatter.get("related_skills", ""),
            )
            linked_files = _collect_linked_files(root)
            result: dict[str, Any] = {
                "success": True,
                "name": skill_key,
                "description": str(frontmatter.get("description", "") or ""),
                "tags": tags,
                "related_skills": related_skills,
                "content": text,
                "skill_md": str(skill_md),
                "path": str(skill_md.relative_to(ws)),
            }
            if linked_files:
                result["linked_files"] = linked_files
                result["usage_hint"] = (
                    "To view linked files, call skill_view(name, file_path) where "
                    "file_path is e.g. 'references/api.md' or 'assets/config.yaml'"
                )
            return _json_tool_response(result)
        target, perr = _resolve_under_skill(root, file_path)
        if perr or target is None:
            return _json_tool_response({"success": False, "error": perr or "path error"})
        if not target.is_file():
            available_files = _group_available_files(root)
            return _json_tool_response(
                {
                    "success": False,
                    "error": f"File '{file_path}' not found in skill '{skill_key}'.",
                    "available_files": available_files if available_files else None,
                    "hint": "Use one of the available file paths listed above",
                },
            )
        raw = target.read_bytes()
        if len(raw) > _MAX_SUPPORTING_FILE_BYTES:
            return _json_tool_response(
                {
                    "success": False,
                    "error": f"File too large ({len(raw)} bytes; max {_MAX_SUPPORTING_FILE_BYTES}).",
                },
            )
        text = read_text_file_with_encoding_fallback(target)
        return _json_tool_response(
            {
                "success": True,
                "name": skill_key,
                "file_path": file_path,
                "file": file_path,
                "content": text,
                "file_type": target.suffix,
            },
        )
    except Exception as exc:
        logger.warning("skill_view failed: %s", exc, exc_info=True)
        return _json_tool_response({"success": False, "error": str(exc)})


def _skill_manage_create(
    ws: Path,
    skill_key: str,
    content: str,
    category: str | None,
) -> dict[str, Any]:
    cerr = _validate_category(category)
    if cerr:
        return {"success": False, "error": cerr}
    ferr = _validate_frontmatter(content)
    if ferr:
        return {"success": False, "error": ferr}
    serr = _validate_content_size(content)
    if serr:
        return {"success": False, "error": serr}

    existing = _workspace_skill_dir(ws, skill_key)
    if existing:
        return {
            "success": False,
            "error": (
                f"A skill named '{skill_key}' already exists at "
                f"{_skill_dir_display(ws, existing)}."
            ),
        }

    created = create_workspace_skill(
        ws,
        skill_key,
        content,
        enable=True,
        category=str(category).strip() if category and str(category).strip() else None,
    )
    if not created:
        return {
            "success": False,
            "error": f"Skill '{skill_key}' already exists or could not be created.",
        }

    skill_root = resolve_skills_dir(ws)
    skill_dir = skill_root / skill_key
    out: dict[str, Any] = {
        "success": True,
        "message": f"Skill '{created}' created.",
        "name": created,
        "path": str(skill_dir.relative_to(ws)),
        "skill_md": str(skill_dir / "SKILL.md"),
    }
    if category and str(category).strip():
        out["category"] = str(category).strip()
        out["layout_note"] = (
            "Workspace skills use a flat directory layout under skills/ "
            f"(this skill lives at skills/{skill_key}/; category is metadata only)."
        )
    out["hint"] = (
        "To add reference files or templates, use skill_manage(action='write_file', "
        f"name='{skill_key}', file_path='references/example.md', "
        "file_content='...')"
    )
    return out


def _skill_manage_edit(
    ws: Path,
    skill_key: str,
    content: str,
) -> dict[str, Any]:
    ferr = _validate_frontmatter(content)
    if ferr:
        return {"success": False, "error": ferr}
    serr = _validate_content_size(content)
    if serr:
        return {"success": False, "error": serr}

    root = _workspace_skill_dir(ws, skill_key)
    if not root:
        return {
            "success": False,
            "error": (
                f"Skill '{skill_key}' not found in this workspace. "
                "Use skills_list()."
            ),
        }

    result = save_skill_skill_md(ws, skill_key, content)
    if not result.get("success"):
        return {"success": False, "error": result.get("reason", "save_failed")}
    return {
        "success": True,
        "message": f"Skill '{skill_key}' updated.",
        "mode": result.get("mode"),
        "path": _skill_dir_display(ws, root),
    }


def _skill_manage_patch(
    ws: Path,
    skill_key: str,
    old_string: str,
    new_string: str,
    file_path: str | None,
    replace_all: bool,
) -> dict[str, Any]:
    root = _workspace_skill_dir(ws, skill_key)
    if not root:
        return {"success": False, "error": f"Skill '{skill_key}' not found."}

    if file_path:
        perr = _validate_support_path(file_path)
        if perr:
            return {"success": False, "error": perr}
        target, res_err = _resolve_under_skill(root, file_path)
        if res_err or target is None:
            return {"success": False, "error": res_err or "path"}
    else:
        target = root / "SKILL.md"

    if not target.is_file():
        rel = "SKILL.md" if not file_path else file_path
        return {"success": False, "error": f"File not found: {rel}"}

    text = read_text_file_with_encoding_fallback(target)
    new_content, match_count, strategy, match_error = fuzzy_find_and_replace(
        text,
        old_string,
        new_string,
        replace_all,
    )
    if match_error:
        preview = text[:500] + ("..." if len(text) > 500 else "")
        err_msg = match_error
        try:
            err_msg += format_no_match_hint(match_error, match_count, old_string, text)
        except Exception:
            pass
        out: dict[str, Any] = {
            "success": False,
            "error": err_msg,
            "file_preview": preview,
        }
        return out

    label = "SKILL.md" if not file_path else file_path
    err = _validate_content_size(new_content, label=label)
    if err:
        return {"success": False, "error": err}

    if file_path:
        nbytes = len(new_content.encode("utf-8"))
        if nbytes > _MAX_SUPPORTING_FILE_BYTES:
            return {
                "success": False,
                "error": (
                    f"Patched file would be {nbytes:,} bytes "
                    f"(limit: {_MAX_SUPPORTING_FILE_BYTES:,})."
                ),
            }

    if not file_path:
        ferr = _validate_frontmatter(new_content)
        if ferr:
            return {
                "success": False,
                "error": f"Patch would break SKILL.md structure: {ferr}",
            }
        result = save_skill_skill_md(ws, skill_key, new_content)
        if not result.get("success"):
            return {"success": False, "error": result.get("reason", "patch_failed")}
        strat = f", strategy: {strategy}" if strategy else ""
        return {
            "success": True,
            "message": (
                f"Patched SKILL.md in '{skill_key}' ("
                f"{match_count} replacement{'s' if match_count > 1 else ''}{strat})."
            ),
            "strategy": strategy,
        }

    original = text
    try:
        _atomic_write_text(target, new_content)
        scan_skill_dir_or_raise(root, skill_key)
    except SkillScanBlocked:
        _atomic_write_text(target, original)
        raise

    return {
        "success": True,
        "message": (
            f"Patched {file_path} in '{skill_key}' ("
            f"{match_count} replacement{'s' if match_count > 1 else ''})."
        ),
        "strategy": strategy,
    }


def _skill_manage_write_file(
    ws: Path,
    skill_key: str,
    file_path: str,
    file_content: str,
) -> dict[str, Any]:
    perr = _validate_support_path(file_path)
    if perr:
        return {"success": False, "error": perr}

    content_bytes = len(file_content.encode("utf-8"))
    if content_bytes > _MAX_SUPPORTING_FILE_BYTES:
        return {
            "success": False,
            "error": (
                f"File content is {content_bytes:,} bytes "
                f"(limit: {_MAX_SUPPORTING_FILE_BYTES:,} bytes / 1 MiB)."
            ),
        }
    cerr = _validate_content_size(file_content, label=file_path)
    if cerr:
        return {"success": False, "error": cerr}

    root = _workspace_skill_dir(ws, skill_key)
    if not root:
        return {
            "success": False,
            "error": (
                f"Skill '{skill_key}' not found. "
                "Create it first with action='create'."
            ),
        }

    target, res_err = _resolve_under_skill(root, file_path)
    if res_err or target is None:
        return {"success": False, "error": res_err or "path"}

    original = (
        read_text_file_with_encoding_fallback(target)
        if target.exists()
        else None
    )
    try:
        _atomic_write_text(target, file_content)
        scan_skill_dir_or_raise(root, skill_key)
    except SkillScanBlocked:
        if original is not None:
            _atomic_write_text(target, original)
        else:
            target.unlink(missing_ok=True)
        raise

    return {
        "success": True,
        "message": f"File '{file_path}' written to skill '{skill_key}'.",
        "path": str(target),
    }


def _skill_manage_remove_file(
    ws: Path,
    skill_key: str,
    file_path: str,
) -> dict[str, Any]:
    perr = _validate_support_path(file_path)
    if perr:
        return {"success": False, "error": perr}

    root = _workspace_skill_dir(ws, skill_key)
    if not root:
        return {"success": False, "error": f"Skill '{skill_key}' not found."}

    target, res_err = _resolve_under_skill(root, file_path)
    if res_err or target is None:
        return {"success": False, "error": res_err or "path"}

    if not target.is_file():
        available_files = _group_available_files(root)
        return {
            "success": False,
            "error": f"File '{file_path}' not found in skill '{skill_key}'.",
            "available_files": available_files if available_files else None,
        }

    target.unlink()
    parent = target.parent
    if parent != root and parent.exists() and not any(parent.iterdir()):
        parent.rmdir()

    scan_skill_dir_or_raise(root, skill_key)

    return {
        "success": True,
        "message": f"File '{file_path}' removed from skill '{skill_key}'.",
    }


def _mark_mutation() -> None:
    skill_workspace_mutation_occurred.set(True)


def _skill_manage_delete(
    ws: Path,
    skill_key: str,
    absorbed_into: str | None,
) -> dict[str, Any]:
    if _is_builtin_skill(ws, skill_key):
        return {"success": False, "error": "Cannot delete builtin skills."}

    if not _workspace_skill_dir(ws, skill_key):
        return {"success": False, "error": f"Skill '{skill_key}' not found."}

    if absorbed_into is not None and isinstance(absorbed_into, str) and absorbed_into.strip():
        target_name = absorbed_into.strip()
        if target_name == skill_key:
            return {
                "success": False,
                "error": (
                    f"absorbed_into='{target_name}' cannot equal "
                    "the skill being deleted."
                ),
            }
        try:
            target_key = normalize_skill_dir_name(target_name)
        except ValueError as exc:
            return {"success": False, "error": str(exc)}
        if not _workspace_skill_dir(ws, target_key):
            return {
                "success": False,
                "error": (
                    f"absorbed_into='{target_name}' does not exist. "
                    "Create or patch the umbrella skill first, then retry the delete."
                ),
            }

    disable_workspace_skill(ws, skill_key)
    ok = delete_workspace_skill(ws, skill_key)
    if not ok:
        return {
            "success": False,
            "error": (
                f"Could not delete '{skill_key}' "
                "(missing or still enabled)."
            ),
        }

    message = f"Skill '{skill_key}' deleted."
    if absorbed_into is not None and isinstance(absorbed_into, str) and absorbed_into.strip():
        message += f" Content absorbed into '{absorbed_into.strip()}'."
    return {"success": True, "message": message}


# OpenAI-style schemas without ``anyOf``/``default: null`` on optional strings.
# Vendored from Hermes Agent ``tools/skills_tool.py`` (SKILLS_LIST_SCHEMA,
# SKILL_VIEW_SCHEMA), adapted for workspace-only skills and AgentScope format.
SKILLS_LIST_JSON_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "skills_list",
        "description": (
            "List available workspace skills (name + description + category + "
            "source). Use skill_view(name) to load full content."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": (
                        "Optional category filter to narrow results "
                        "(exact match). Omit to list all skills."
                    ),
                },
            },
            "required": [],
        },
    },
}

SKILL_VIEW_JSON_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "skill_view",
        "description": (
            "Skills allow for loading information about specific tasks and "
            "workflows, as well as scripts and templates. Load a workspace "
            "skill's full content or access its linked files (references, "
            "templates, scripts, assets). First call returns SKILL.md content "
            "plus a 'linked_files' dict showing available "
            "references/templates/scripts/assets. To access those, call again "
            "with file_path parameter."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": (
                        "The skill name (use skills_list to see available "
                        "skills). Must exist under this workspace's skills/ "
                        "directory."
                    ),
                },
                "file_path": {
                    "type": "string",
                    "description": (
                        "OPTIONAL: Path to a linked file within the skill "
                        "(e.g., 'references/api.md', 'templates/config.yaml', "
                        "'scripts/validate.py'). Omit to get the main "
                        "SKILL.md content."
                    ),
                },
            },
            "required": ["name"],
        },
    },
}

SKILL_MANAGE_JSON_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "skill_manage",
        "description": (
            "Manage workspace skills (create, update, delete). Skills are "
            "procedural memory — reusable approaches for recurring task types. "
            "New skills go to this workspace's skills/ directory (flat layout: "
            "skills/<name>/SKILL.md, tracked in skill.json).\n\n"
            "Actions: create (full SKILL.md + optional category), "
            "patch (old_string/new_string — preferred for fixes), "
            "edit (full SKILL.md rewrite — major overhauls only), "
            "delete, write_file, remove_file.\n\n"
            "For create and edit you MUST pass the full SKILL.md text in the "
            "``content`` parameter (YAML frontmatter + markdown body). Do not "
            "put SKILL.md only in assistant text — it must be in ``content``.\n\n"
            "On delete, pass absorbed_into when merging this skill's content "
            "into another skill, or absorbed_into=\"\" when you're pruning it "
            "with no forwarding target. This lets downstream consumers "
            "(cron jobs that reference the old skill name, etc.) tell "
            "consolidation from pruning without guessing. The umbrella skill "
            "named in absorbed_into must already exist — create/patch the "
            "umbrella first, then delete.\n\n"
            "Create when: complex task succeeded (5+ calls), errors overcome, "
            "user-corrected approach worked, non-trivial workflow discovered, "
            "or user asks you to remember a procedure.\n"
            "Update when: instructions stale/wrong, OS-specific failures, "
            "missing steps or pitfalls found during use. "
            "If you used a skill and hit issues not covered by it, patch it "
            "immediately.\n\n"
            "After difficult/iterative tasks, offer to save as a skill. "
            "Skip for simple one-offs. Confirm with user before "
            "creating/deleting.\n\n"
            "Good skills: trigger conditions, numbered steps with exact "
            "commands, pitfalls section, verification steps. Use skill_view() "
            "to see format examples.\n\n"
            "Builtin skills (source=builtin in skill.json) are protected — "
            "skill_manage cannot patch, edit, delete, or add/remove files for "
            "them. Create workspace-local skills instead."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "create",
                        "patch",
                        "edit",
                        "delete",
                        "write_file",
                        "remove_file",
                    ],
                    "description": "The action to perform.",
                },
                "name": {
                    "type": "string",
                    "description": (
                        "Skill name (lowercase, hyphens/underscores/dots, "
                        "max 64 chars). Must match an existing skill for "
                        "patch, edit, delete, write_file, and remove_file."
                    ),
                },
                "content": {
                    "type": "string",
                    "description": (
                        "Full SKILL.md content (YAML frontmatter + markdown "
                        "body). Required for 'create' and 'edit'. For 'edit', "
                        "read the skill first with skill_view() and provide "
                        "the complete updated text."
                    ),
                },
                "old_string": {
                    "type": "string",
                    "description": (
                        "Text to find in the file (required for 'patch'). Must "
                        "be unique unless replace_all=true. Include enough "
                        "surrounding context to ensure uniqueness. Uses "
                        "multi-strategy fuzzy matching."
                    ),
                },
                "new_string": {
                    "type": "string",
                    "description": (
                        "Replacement text (required for 'patch'). Can be empty "
                        "string to delete the matched text."
                    ),
                },
                "replace_all": {
                    "type": "boolean",
                    "description": (
                        "For 'patch': replace all occurrences instead of "
                        "requiring a unique match (default: false)."
                    ),
                },
                "category": {
                    "type": "string",
                    "description": (
                        "Optional category/domain for organizing the skill "
                        "(e.g., 'devops', 'data-science', 'mlops'). Stored as "
                        "metadata in skill.json; directory layout stays flat "
                        "at skills/<name>/. Only used with 'create'."
                    ),
                },
                "file_path": {
                    "type": "string",
                    "description": (
                        "Path to a supporting file within the skill directory. "
                        "For 'write_file'/'remove_file': required, must be "
                        "under references/, templates/, scripts/, or assets/. "
                        "For 'patch': optional, defaults to SKILL.md if omitted."
                    ),
                },
                "file_content": {
                    "type": "string",
                    "description": (
                        "Content for the file. Required for 'write_file'."
                    ),
                },
                "absorbed_into": {
                    "type": "string",
                    "description": (
                        "For 'delete' only — declares intent so downstream "
                        "consumers can tell consolidation from pruning without "
                        "guessing. Pass the umbrella skill name when this "
                        "skill's content was merged into another (the target "
                        "must already exist). Pass an empty string when the "
                        "skill is truly stale and being pruned with no "
                        "forwarding target. Omitting the arg on delete is "
                        "supported for backward compatibility but downstream "
                        "tooling (e.g. cron-job skill reference rewriting) will "
                        "have to guess at intent."
                    ),
                },
            },
            "required": ["action", "name"],
        },
    },
}


def _optional_skill_text(value: str | None) -> str | None:
    """Treat None, empty, and whitespace-only strings as missing."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_patch_new_string(value: str | None) -> str | None:
    """Preserve explicit empty string (delete matched text); only None is missing."""
    if value is None:
        return None
    return str(value)


def _normalize_absorbed_into(value: str | None) -> str | None:
    """None = omitted; '' = explicit prune; non-empty = consolidation target."""
    if value is None:
        return None
    stripped = str(value).strip()
    return stripped if stripped else ""


async def skill_manage(
    action: Literal[
        "create",
        "patch",
        "edit",
        "delete",
        "write_file",
        "remove_file",
    ],
    name: str,
    content: str | None = None,
    category: str | None = None,
    file_path: str | None = None,
    file_content: str | None = None,
    old_string: str | None = None,
    new_string: str | None = None,
    replace_all: bool = False,
    absorbed_into: str | None = None,
) -> ToolResponse:
    """Manage workspace skills (create, update, delete). Skills are procedural memory.

    New skills go to this workspace's skills/ directory (flat layout:
    skills/<name>/SKILL.md, tracked in skill.json).

    Actions: create (full SKILL.md + optional category), patch
    (old_string/new_string — preferred for fixes), edit (full SKILL.md rewrite
    for major overhauls only), delete, write_file, remove_file.

    For create and edit, pass the full SKILL.md text in the content parameter
    (YAML frontmatter + markdown body) — do not put it only in assistant text.

    On delete, pass absorbed_into when merging this skill's content into another
    skill, or absorbed_into="" when pruning with no forwarding target. The
    umbrella skill named in absorbed_into must already exist — create or patch it
    first, then delete.

    Create when: complex task succeeded (5+ tool calls), errors were overcome,
    a user-corrected approach worked, a non-trivial workflow was discovered, or
    the user asks you to remember a procedure. Update when instructions are
    stale or wrong, OS-specific failures, or steps/pitfalls were found during
    use — patch immediately if a skill did not cover an issue you hit. After
    difficult tasks, offer to save as a skill; skip simple one-offs. Confirm with
    the user before creating or deleting.

    Good skills include trigger conditions, numbered steps with exact commands,
    a pitfalls section, and verification steps. Use skill_view() for format
    examples. Builtin skills (source=builtin in skill.json) are protected —
    skill_manage cannot patch, edit, delete, or add/remove files for them.

    Args:
        action (`str`):
            One of: create, patch, edit, delete, write_file, remove_file.
        name (`str`):
            Skill name (lowercase, hyphens/underscores/dots, max 64 chars).
            Must match an existing skill for patch, edit, delete, write_file,
            and remove_file.
        content (`str`, optional):
            Full SKILL.md content (YAML frontmatter + markdown body). Required
            for create and edit. For edit, read the skill first with
            skill_view() and provide the complete updated text.
        category (`str`, optional):
            Optional category/domain label (e.g. devops, mlops). Stored as
            metadata in skill.json; directory layout stays flat at
            skills/<name>/. Only used with create.
        file_path (`str`, optional):
            Path to a supporting file within the skill directory. Required for
            write_file and remove_file (must be under references/, templates/,
            scripts/, or assets/). For patch, optional; defaults to SKILL.md
            when omitted.
        file_content (`str`, optional):
            Content for the file. Required for write_file.
        old_string (`str`, optional):
            Text to find in the file (required for patch). Must be unique unless
            replace_all is true. Include enough surrounding context to ensure
            uniqueness. Uses multi-strategy fuzzy matching.
        new_string (`str`, optional):
            Replacement text (required for patch). Can be an empty string to
            delete the matched text.
        replace_all (`bool`, defaults to `False`):
            For patch: replace all occurrences instead of requiring a unique
            match.
        absorbed_into (`str`, optional):
            For delete only — declares intent for consolidation vs pruning.
            Pass the umbrella skill name when this skill's content was merged
            into another (the target must already exist). Pass an empty string
            when the skill is truly stale and being pruned with no forwarding
            target. Omitting on delete is supported but intent will be unclear
            to downstream consumers.
    """
    act = (action or "").strip().lower()
    err = _validate_skill_name((name or "").strip())
    if err:
        return _json_tool_response({"success": False, "error": err})
    try:
        skill_key = normalize_skill_dir_name(name.strip() if name else "")
    except ValueError as exc:
        return _json_tool_response({"success": False, "error": str(exc)})

    ws = _workspace_dir()

    try:
        content = _optional_skill_text(content)
        category = _optional_skill_text(category)
        file_path = _optional_skill_text(file_path)
        patch_new_string = _normalize_patch_new_string(new_string)
        delete_absorbed_into = _normalize_absorbed_into(absorbed_into)
        old_string = _optional_skill_text(old_string)
        # file_content: allow explicit empty string for empty files
        write_file_content = (
            str(file_content) if file_content is not None else None
        )

        if act == "create":
            if not content:
                return _json_tool_response(
                    {
                        "success": False,
                        "error": (
                            "content is required for create. "
                            "Pass the full SKILL.md text (YAML frontmatter + "
                            "markdown body) in the tool call's content "
                            "argument — do not leave it null or only describe "
                            "it in assistant text."
                        ),
                    },
                )
            result = _skill_manage_create(ws, skill_key, content, category)
            if not result.get("success"):
                return _json_tool_response(result)
            _mark_mutation()
            return _json_tool_response(result)

        if act == "edit":
            if not content:
                return _json_tool_response(
                    {
                        "success": False,
                        "error": (
                            "content is required for edit. "
                            "Read the skill with skill_view() first, then "
                            "pass the complete updated SKILL.md in the "
                            "content argument."
                        ),
                    },
                )
            if _is_builtin_skill(ws, skill_key):
                return _json_tool_response(
                    {
                        "success": False,
                        "error": "Cannot replace SKILL.md for builtin skills.",
                    },
                )
            result = _skill_manage_edit(ws, skill_key, content)
            if not result.get("success"):
                return _json_tool_response(result)
            _mark_mutation()
            return _json_tool_response(result)

        if act == "patch":
            if old_string is None or str(old_string) == "":
                return _json_tool_response(
                    {
                        "success": False,
                        "error": "old_string is required for patch.",
                    },
                )
            if patch_new_string is None:
                return _json_tool_response(
                    {
                        "success": False,
                        "error": (
                            "new_string is required for patch "
                            "(use empty string to delete matched text)."
                        ),
                    },
                )
            if _is_builtin_skill(ws, skill_key):
                return _json_tool_response(
                    {
                        "success": False,
                        "error": "Cannot patch builtin skills.",
                    },
                )
            result = _skill_manage_patch(
                ws,
                skill_key,
                old_string,
                patch_new_string,
                file_path,
                replace_all,
            )
            if not result.get("success"):
                return _json_tool_response(result)
            _mark_mutation()
            return _json_tool_response(result)

        if act == "delete":
            result = _skill_manage_delete(ws, skill_key, delete_absorbed_into)
            if not result.get("success"):
                return _json_tool_response(result)
            _mark_mutation()
            return _json_tool_response(result)

        if act == "write_file":
            if not file_path:
                return _json_tool_response(
                    {
                        "success": False,
                        "error": (
                            "file_path is required for write_file. "
                            "Example: 'references/api-guide.md'"
                        ),
                    },
                )
            if write_file_content is None:
                return _json_tool_response(
                    {
                        "success": False,
                        "error": "file_content is required for write_file.",
                    },
                )
            if _is_builtin_skill(ws, skill_key):
                return _json_tool_response(
                    {
                        "success": False,
                        "error": "Cannot add files to builtin skills.",
                    },
                )
            result = _skill_manage_write_file(
                ws,
                skill_key,
                file_path,
                write_file_content,
            )
            if not result.get("success"):
                return _json_tool_response(result)
            _mark_mutation()
            return _json_tool_response(result)

        if act == "remove_file":
            if not file_path:
                return _json_tool_response(
                    {
                        "success": False,
                        "error": "file_path is required for remove_file.",
                    },
                )
            if _is_builtin_skill(ws, skill_key):
                return _json_tool_response(
                    {
                        "success": False,
                        "error": "Cannot remove files from builtin skills.",
                    },
                )
            result = _skill_manage_remove_file(ws, skill_key, file_path)
            if not result.get("success"):
                return _json_tool_response(result)
            _mark_mutation()
            return _json_tool_response(result)

        return _json_tool_response(
            {
                "success": False,
                "error": (
                    f"Unknown action '{action}'. "
                    "Use: create, edit, patch, delete, write_file, remove_file."
                ),
            },
        )
    except SkillScanBlocked as exc:
        return _json_tool_response({"success": False, "error": str(exc)})
    except Exception as exc:
        logger.warning("skill_manage failed: %s", exc, exc_info=True)
        return _json_tool_response({"success": False, "error": str(exc)})
