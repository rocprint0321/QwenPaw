# -*- coding: utf-8 -*-
"""Synthetic ToolGuard findings for ``skill_manage`` create/delete."""

from __future__ import annotations

import uuid
from typing import Any

from qwenpaw.security.tool_guard.models import (
    GuardFinding,
    GuardSeverity,
    GuardThreatCategory,
    ToolGuardResult,
)

_HIGH_RISK_ACTIONS = frozenset({"create", "edit", "patch", "delete", "write_file", "remove_file"})


def is_skill_manage_high_risk_action(tool_input: dict[str, Any]) -> bool:
    action = str(tool_input.get("action") or "").strip().lower()
    return action in _HIGH_RISK_ACTIONS


def build_skill_manage_approval_result(
    tool_name: str,
    tool_input: dict[str, Any],
) -> ToolGuardResult:
    action = str(tool_input.get("action") or "").strip().lower()
    skill_name = str(tool_input.get("name") or "").strip()
    title = f"Workspace skill {action} requires approval"
    description = (
        f"skill_manage(action='{action}', name='{skill_name}') modifies "
        "workspace skills during skill auto-evolution. User confirmation is "
        "required before proceeding."
    )
    finding = GuardFinding(
        id=f"skill-manage-{uuid.uuid4().hex[:12]}",
        rule_id="hermes_skill_manage_high_risk",
        category=GuardThreatCategory.SENSITIVE_FILE_ACCESS,
        severity=GuardSeverity.HIGH,
        title=title,
        description=description,
        tool_name=tool_name,
        param_name="action",
        matched_value=action,
        guardian="hermes_auto_skill",
        metadata={
            "custom_hint": {
                "messages": [
                    "Creating or deleting workspace skills is irreversible "
                    "without backups. Review the skill name and content "
                    "before approving.",
                    "创建或删除 workspace 技能可能难以恢复，批准前请确认技能名称与内容。",
                ],
            },
        },
    )
    return ToolGuardResult(
        tool_name=tool_name,
        params=dict(tool_input),
        findings=[finding],
        guardians_used=["hermes_auto_skill"],
    )
