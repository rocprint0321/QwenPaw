# -*- coding: utf-8 -*-
# flake8: noqa: E501
"""Extra system prompt fragments for workspace skill tools (Hermes parity)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from qwenpaw.config.config import AgentProfileConfig

SKILLS_GUIDANCE = """\
# Skill Evolution
After completing a complex task (5+ tool calls), fixing a tricky error, 
or discovering a non-trivial workflow, save the approach as a 
skill with skill_manage so you can reuse it next time.\n
When using a skill and finding it outdated, incomplete, or wrong, 
patch it immediately with skill_manage(action='patch') — don't wait to be asked. 
Skills that aren't maintained become liabilities.

"""

SKILL_EVOLUTION_GATE_USER = (
    "[Internal skill-evolution review — not a user message.]\n\n"
    "## Step 1: User task completion (mandatory)\n"
    "Review the conversation above. Has the assistant fully finished "
    "answering the user's latest request?\n"
    "If NOT complete (promised follow-up work not done, partial delivery, "
    "mid-workflow, main task still awaiting tools/approval/user input, or "
    "the last assistant turn only plans next steps), you MUST NOT save or "
    "update any skill. Reply in one short sentence that the prior turn is "
    "incomplete and skill evolution is skipped. Do not call any tools.\n\n"
    "## Step 2: Skill evolution (only if Step 1 passes)\n"
    "Consider saving or updating a skill if a non-trivial, reusable approach "
    "was used (trial-and-error, or user expected a repeatable procedure).\n"
    "You may use skills_list, skill_view, skill_manage (create, edit, patch, "
    "delete, write_file, remove_file). For create/edit, pass full SKILL.md in "
    "skill_manage content (not null, not only in reply text). Prefer patch for "
    "small fixes. On delete, pass absorbed_into when merging or "
    'absorbed_into="" when pruning. Do not modify builtin skills. If nothing '
    "to save, reply briefly and avoid calling tools."
)

SKILL_EVOLUTION_STATUS_EN = (
    "The user-facing task has finished streaming. Reviewing whether this "
    "conversation is worth saving as a reusable skill… "
    "(create/delete require /approve.)"
)

SKILL_EVOLUTION_STATUS_ZH = (
    "用户任务回答已结束。正在审阅本次对话是否值得沉淀为可复用技能…"
    "（create/delete 需 /approve 审批。）"
)


def skill_evolution_status_text(agent_config: "AgentProfileConfig | Any") -> str:
    """User-visible status line for the post-response skill evolution segment."""
    raw_lang = getattr(agent_config, "language", None)
    lang = (raw_lang or "").strip().lower()
    if lang == "zh":
        return SKILL_EVOLUTION_STATUS_ZH
    return SKILL_EVOLUTION_STATUS_EN
