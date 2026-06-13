# -*- coding: utf-8 -*-
"""Subclass ``QwenPawAgent`` with config-gated workspace skill tools."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Literal, Optional

from agentscope.tool import Toolkit

from qwenpaw.agents.react_agent import QwenPawAgent

# from qwenpaw.extensions.hermes_auto_skill.prompt_extra import SKILLS_GUIDANCE_ZH
from qwenpaw.extensions.hermes_auto_skill.skill_tools import (
    SKILL_MANAGE_JSON_SCHEMA,
    SKILLS_LIST_JSON_SCHEMA,
    SKILL_VIEW_JSON_SCHEMA,
    skill_manage,
    skill_view,
    skills_list,
)

_SKILL_TOOL_JSON_SCHEMAS: dict[str, dict[str, Any]] = {
    "skills_list": SKILLS_LIST_JSON_SCHEMA,
    "skill_view": SKILL_VIEW_JSON_SCHEMA,
    "skill_manage": SKILL_MANAGE_JSON_SCHEMA,
}

if TYPE_CHECKING:
    from qwenpaw.agents.memory import BaseMemoryManager
    from qwenpaw.config.config import AgentProfileConfig

logger = logging.getLogger(__name__)

NamesakeStrategy = Literal["override", "skip", "raise", "rename"]


class HermesSkillQwenPawAgent(QwenPawAgent):
    """Main agent with Hermes skill tools when ``skill_auto_evolution_enabled``."""

    def __init__(
        self,
        agent_config: "AgentProfileConfig",
        env_context: Optional[str] = None,
        enable_memory_manager: bool = True,
        mcp_clients: Optional[List[Any]] = None,
        memory_manager: "BaseMemoryManager | None" = None,
        request_context: Optional[dict[str, str]] = None,
        namesake_strategy: NamesakeStrategy = "skip",
        workspace_dir: Path | None = None,
        task_tracker: Any | None = None,
    ) -> None:
        super().__init__(
            agent_config=agent_config,
            env_context=env_context,
            enable_memory_manager=enable_memory_manager,
            mcp_clients=mcp_clients,
            memory_manager=memory_manager,
            request_context=request_context,
            namesake_strategy=namesake_strategy,
            workspace_dir=workspace_dir,
            task_tracker=task_tracker,
        )

    def _skill_auto_evolution_enabled(self) -> bool:
        return bool(
            getattr(
                self._agent_config.running,
                "skill_auto_evolution_enabled",
                False,
            ),
        )

    # def _build_sys_prompt(self) -> str:
    #     if not self._skill_auto_evolution_enabled():
    #         return super()._build_sys_prompt()
    #     saved_ctx = self._env_context
    #     self._env_context = None
    #     try:
    #         core = super()._build_sys_prompt()
    #     finally:
    #         self._env_context = saved_ctx
    #     core = core + "\n\n" + SKILLS_GUIDANCE_ZH
    #     if saved_ctx is not None:
    #         core = core + "\n\n" + saved_ctx
    #     return core

    async def _decide_guard_action(self, tool_call: dict[str, Any]):
        from qwenpaw.agents.tool_guard_mixin import _GuardAction
        from qwenpaw.extensions.hermes_auto_skill.skill_tool_guard import (
            build_skill_manage_approval_result,
            is_skill_manage_high_risk_action,
        )

        if not self._skill_auto_evolution_enabled():
            return await super()._decide_guard_action(tool_call)

        tool_name = str(tool_call.get("name", ""))
        tool_input = tool_call.get("input", {})
        if not isinstance(tool_input, dict):
            tool_input = {}

        if tool_name != "skill_manage":
            return await super()._decide_guard_action(tool_call)

        if not is_skill_manage_high_risk_action(
            tool_input,
        ):
            return None

        if await self._consume_preapproval(tool_name, tool_input):
            self._tool_guard_pending_info = None
            await self._cleanup_tool_guard_denied_messages(
                include_denial_response=True,
            )
            return _GuardAction("preapproved", tool_name, tool_input)

        guard_result = build_skill_manage_approval_result(
            tool_name,
            tool_input,
        )
        if guard_result is not None and guard_result.findings:
            from qwenpaw.security.tool_guard.utils import log_findings

            log_findings(tool_name, guard_result)
            if self._should_require_approval():
                return _GuardAction(
                    "needs_approval",
                    tool_name,
                    tool_input,
                    guard_result=guard_result,
                )
        return None

    def _create_toolkit(
        self,
        namesake_strategy: NamesakeStrategy = "skip",
    ) -> Toolkit:
        toolkit = super()._create_toolkit(namesake_strategy=namesake_strategy)
        if not self._skill_auto_evolution_enabled():
            return toolkit

        for tool_name, tool_func in (
            ("skills_list", skills_list),
            ("skill_view", skill_view),
            ("skill_manage", skill_manage),
        ):
            register_kwargs: dict[str, Any] = {
                "namesake_strategy": namesake_strategy,
                "json_schema": _SKILL_TOOL_JSON_SCHEMAS[tool_name],
            }
            toolkit.register_tool_function(tool_func, **register_kwargs)
            logger.debug("Registered Hermes skill tool: %s", tool_name)

        return toolkit
