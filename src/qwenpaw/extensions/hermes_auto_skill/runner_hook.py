# -*- coding: utf-8 -*-
"""Post-turn stash + skill evolution phase on the main agent (with tool-guard approval)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, AsyncIterator

if TYPE_CHECKING:
    from agentscope.message import Msg

    from qwenpaw.config.config import AgentProfileConfig

logger = logging.getLogger(__name__)


@dataclass
class SkillEvolutionPending:
    """Context for the post-completed skill evolution stream."""

    agent: Any
    agent_config: "AgentProfileConfig"
    session_id: str
    user_id: str
    agent_id: str
    manager: Any | None
    reload_after_mutation: bool


def _count_tool_calls(messages: list[Any]) -> int:
    count = 0
    for msg in messages:
        msg_content = getattr(msg, "content", None)
        if isinstance(msg_content, list):
            for block in msg_content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    count += 1
    return count


def _has_unpaired_tool_calls(messages: list[Any]) -> bool:
    """True when tool_use blocks lack matching tool_result IDs in history."""
    from qwenpaw.agents.utils.tool_message_utils import extract_tool_ids

    use_ids: set[str] = set()
    result_ids: set[str] = set()
    for msg in messages:
        uses, results = extract_tool_ids(msg)
        use_ids |= uses
        result_ids |= results
    return use_ids != result_ids


def _snapshot_message_ids(agent: Any) -> set[str]:
    content = getattr(getattr(agent, "memory", None), "content", None)
    if not content:
        return set()
    return {msg.id for msg, _ in content}


async def _cleanup_skill_evolution_memory(
    agent: Any,
    pre_msg_ids: set[str],
    *,
    session_id: str,
    mutated: bool,
) -> None:
    """Drop evolution-turn messages when nothing was saved and no approval pending."""
    from agentscope.agent._react_agent import _MemoryMark

    memory = getattr(agent, "memory", None)
    if memory is None:
        return

    try:
        await memory.delete_by_mark(_MemoryMark.HINT)
    except Exception:
        logger.debug("skill evolution: delete_by_mark(HINT) failed", exc_info=True)

    if mutated:
        return
    if await _has_pending_tool_approval(session_id):
        return

    ids_to_remove = [
        msg.id
        for msg, _ in memory.content
        if msg.id not in pre_msg_ids
    ]
    if ids_to_remove:
        try:
            removed = await memory.delete(ids_to_remove)
            logger.debug(
                "skill evolution: cleaned up %d ephemeral message(s)",
                removed,
            )
        except Exception:
            logger.warning(
                "skill evolution: memory cleanup failed",
                exc_info=True,
            )


async def _has_pending_tool_approval(session_id: str) -> bool:
    if not session_id:
        return False
    try:
        from qwenpaw.app.approvals import get_approval_service

        pending = await get_approval_service().get_pending_by_session(session_id)
        return pending is not None
    except Exception:
        logger.debug("skill evolution: approval check failed", exc_info=True)
        return False


async def should_run_skill_evolution(
    agent: Any,
    *,
    session_id: str,
) -> tuple[bool, str | None]:
    """Return whether evolution may run after a completed main-agent turn."""
    if await _has_pending_tool_approval(session_id):
        return False, "pending tool approval"

    hist = await agent.memory.get_memory()
    if _has_unpaired_tool_calls(hist):
        return False, "unpaired tool messages"

    return True, None


async def stash_skill_evolution_turn(
    runner: Any,
    agent: Any,
    agent_config: "AgentProfileConfig",
    *,
    session_id: str,
    user_id: str,
) -> None:
    """Record main-agent context for evolution after ``response.completed``."""
    running = agent_config.running
    if not getattr(running, "skill_auto_evolution_enabled", False):
        return

    ok, skip_reason = await should_run_skill_evolution(
        agent,
        session_id=session_id,
    )
    if not ok:
        logger.debug("skip skill_auto_evolution: %s", skip_reason)
        return

    hist = await agent.memory.get_memory()
    min_tool_calls = max(
        0,
        int(getattr(running, "skill_auto_evolution_min_tool_calls", 0)),
    )
    if min_tool_calls > 0:
        tool_call_count = _count_tool_calls(hist)
        if tool_call_count < min_tool_calls:
            logger.debug(
                "skip skill_auto_evolution: tool calls %s < %s",
                tool_call_count,
                min_tool_calls,
            )
            return

    runner._hermes_skill_evolution_pending = SkillEvolutionPending(
        agent=agent,
        agent_config=agent_config,
        session_id=session_id,
        user_id=user_id,
        agent_id=getattr(runner, "agent_id", "default"),
        manager=getattr(runner, "_manager", None),
        reload_after_mutation=getattr(
            running,
            "skill_auto_evolution_reload",
            True,
        ),
    )


def clear_skill_evolution_pending(runner: Any) -> None:
    if hasattr(runner, "_hermes_skill_evolution_pending"):
        delattr(runner, "_hermes_skill_evolution_pending")


def get_skill_evolution_pending(runner: Any) -> SkillEvolutionPending | None:
    return getattr(runner, "_hermes_skill_evolution_pending", None)


async def iter_skill_evolution_messages(
    runner: Any,
    pending: SkillEvolutionPending,
) -> AsyncIterator[tuple["Msg", bool]]:
    """Stream gate + evolution ReAct on the main agent memory (tool-guard on)."""
    from agentscope.agent._react_agent import _MemoryMark
    from agentscope.message import Msg, TextBlock
    from agentscope.pipeline import stream_printing_messages

    from qwenpaw.config.context import (
        set_current_recent_max_bytes,
        set_current_workspace_dir,
    )
    from qwenpaw.constant import WORKING_DIR
    from qwenpaw.extensions.hermes_auto_skill.prompt_extra import (
        SKILL_EVOLUTION_GATE_USER,
        skill_evolution_status_text,
    )
    from qwenpaw.extensions.hermes_auto_skill.skill_tools import (
        skill_workspace_mutation_occurred,
    )

    agent = pending.agent
    agent_config = pending.agent_config
    running = agent_config.running

    from pathlib import Path

    workspace = Path(getattr(agent, "_workspace_dir", None) or WORKING_DIR)
    workspace = workspace.expanduser()
    set_current_workspace_dir(workspace)
    set_current_recent_max_bytes(
        running.tool_result_compact.recent_max_bytes,
    )

    req_ctx = getattr(agent, "_request_context", None)
    if not isinstance(req_ctx, dict):
        req_ctx = {}
        agent._request_context = req_ctx

    prev_headless = req_ctx.get("_headless_tool_guard")
    prev_evolution = req_ctx.get("_skill_evolution_phase")
    # ``_headless_tool_guard=false`` bypasses the guard; force it on so
    # ``skill_manage`` create/delete goes through the approval flow.
    req_ctx["_headless_tool_guard"] = "true"
    req_ctx["_skill_evolution_phase"] = "true"
    if pending.session_id:
        req_ctx.setdefault("session_id", pending.session_id)

    token = skill_workspace_mutation_occurred.set(False)
    prev_iters = agent.max_iters
    agent.max_iters = int(getattr(running, "skill_auto_evolution_max_iters", 8))
    mutated = False
    pre_msg_ids = _snapshot_message_ids(agent)

    try:
        status_text = skill_evolution_status_text(agent_config)
        status_msg = Msg(
            name=getattr(agent, "name", "assistant"),
            role="assistant",
            content=[TextBlock(type="text", text=status_text)],
            metadata={"skill_evolution": True},
        )
        await agent.print(status_msg)
        yield status_msg, False

        gate_msg = Msg(
            name="user",
            role="user",
            content=SKILL_EVOLUTION_GATE_USER,
        )
        await agent.memory.add(
            gate_msg, 
            marks=_MemoryMark.HINT
        )

        async for msg, last in stream_printing_messages(
            agents=[agent],
            coroutine_task=agent.reply(None),
        ):
            yield msg, last
    finally:
        if prev_headless is None:
            req_ctx.pop("_headless_tool_guard", None)
        else:
            req_ctx["_headless_tool_guard"] = prev_headless
        if prev_evolution is None:
            req_ctx.pop("_skill_evolution_phase", None)
        else:
            req_ctx["_skill_evolution_phase"] = prev_evolution

        agent.max_iters = prev_iters
        mutated = skill_workspace_mutation_occurred.get()
        skill_workspace_mutation_occurred.reset(token)

        await _cleanup_skill_evolution_memory(
            agent,
            pre_msg_ids,
            session_id=pending.session_id,
            mutated=mutated,
        )

    try:
        if hasattr(runner, "session") and runner.session is not None:
            await runner.session.save_session_state(
                session_id=pending.session_id,
                user_id=pending.user_id,
                agent=agent,
            )
    except Exception:
        logger.warning(
            "skill evolution: save_session_state failed",
            exc_info=True,
        )

    if mutated and pending.reload_after_mutation and pending.manager is not None:
        try:
            await pending.manager.reload_agent(pending.agent_id)
        except Exception as exc:
            logger.warning(
                "Skill evolution: reload_agent failed for %s: %s",
                pending.agent_id,
                exc,
                exc_info=True,
            )
