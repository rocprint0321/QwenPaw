# -*- coding: utf-8 -*-
# flake8: noqa: E501
"""Extra system prompt fragments for workspace skill tools (Hermes parity)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from qwenpaw.config.config import AgentProfileConfig

SKILLS_GUIDANCE_EN = """\
# Skill Evolution
After completing a complex task (10+ tool calls), fixing a tricky error, 
or discovering a non-trivial workflow, save the approach as a 
skill with skill_manage so you can reuse it next time.\n
When using a skill and finding it outdated, incomplete, or wrong, 
patch it immediately with skill_manage(action='patch') — don't wait to be asked. 
Skills that aren't maintained become liabilities.
"""

SKILLS_GUIDANCE_ZH = """\
# 技能进化
在完成一个复杂任务（10+ 次工具调用）、解决一个棘手错误或发现一个非平凡的工作流程后，将方法保存为技能，使用 skill_manage 工具，以便下次重用。\n
在使用技能时，如果发现技能过时、不完整或错误，请立即使用 skill_manage(action='patch') 进行修补，不要等待被询问。\n
未维护的技能会成为负担。
"""

SKILL_EVOLUTION_GATE_ASSISTANT_EN = (
    "[Internal skill-evolution self-review.]\n\n"
    "## Step 1: User task completion (mandatory)\n"
    "Review the conversation above. Has the assistant fully finished "
    "answering the user's latest request?\n"
    "If NOT complete (promised follow-up work not done, partial delivery, "
    "mid-workflow, main task still awaiting tools/approval/user input, or "
    "the last assistant turn only plans next steps), you MUST NOT save or "
    "update any skill. Reply in one short sentence that the prior turn is "
    "incomplete and skill evolution is skipped. Directly reply: skill evolution skipped.\n\n"
    "## Step 2: Skill evolution (only if Step 1 passes)\n"
    "Consider saving or updating a skill if a non-trivial, reusable approach "
    "was used (trial-and-error, or user expected a repeatable procedure).\n"
    "You may use skills_list, skill_view, skill_manage (create, edit, patch, "
    "delete, write_file, remove_file). For create/edit, pass full SKILL.md in "
    "skill_manage content (not null, not only in reply text). Prefer patch for "
    "small fixes. On delete, pass absorbed_into when merging or "
    'absorbed_into="" when pruning. Do not modify builtin skills. If nothing '
    "to save, directly reply: skill evolution skipped."
)

SKILL_EVOLUTION_GATE_ASSISTANT_ZH = (
    "[内部技能进化自检。]\n\n"
    "## 步骤 1: 用户任务完成（必选）\n"
    "审查上面的对话。助手是否完全完成了回答用户的最新请求？\n"
    "如果未完成（承诺的后续工作未完成，部分交付，中流程，主任务仍等待工具/审批/用户输入，或最后一次助手回合仅计划下一步），您必须不能保存或更新任何技能，直接回复: 技能进化跳过。\n\n"
    "## 步骤 2: 技能进化（仅在步骤 1 通过时）\n"
    "考虑保存或更新一个技能，如果一个非平凡的、可重用的方法被使用（试错，或用户期望一个可重复的流程）。\n"
    "您可以使用 skills_list, skill_view, skill_manage (create, edit, patch, delete, write_file, remove_file)。对于 create/edit，在 skill_manage 的 content 参数中传递完整的 SKILL.md（不要为空，不要只写在回复文本中）。对于 patch，优先选择小修复。在 delete 时，传递 absorbed_into 当合并时，或 absorbed_into="" 当修剪时。不要修改内置技能。如果没有要保存的，直接回复: 技能进化跳过。"
)

def skill_evolution_gate_assistant_text(
    agent_config: "AgentProfileConfig | Any",
) -> str:
    raw_lang = getattr(agent_config, "language", None)
    lang = (raw_lang or "").strip().lower()
    if lang == "zh":
        return SKILL_EVOLUTION_GATE_ASSISTANT_ZH
    return SKILL_EVOLUTION_GATE_ASSISTANT_EN

