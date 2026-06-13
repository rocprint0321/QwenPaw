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

SKILL_EVOLUTION_SKIP_MARKERS = (
    "skill evolution skipped",
    "技能进化跳过",
)


def _message_has_tool_use(msg: Any) -> bool:
    content = getattr(msg, "content", None)
    if isinstance(content, list):
        return any(
            isinstance(block, dict) and block.get("type") == "tool_use"
            for block in content
        )
    return False


def _message_text_content(msg: Any) -> str:
    if hasattr(msg, "get_text_content"):
        return (msg.get_text_content() or "").strip().lower()
    content = getattr(msg, "content", None)
    if isinstance(content, str):
        return content.strip().lower()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return " ".join(parts).strip().lower()
    return ""


def is_skill_evolution_skip_message(msg: Any) -> bool:
    """True when the assistant replies with a skill-evolution skip phrase."""
    text = _message_text_content(msg)
    if not text:
        return False
    return any(marker in text for marker in SKILL_EVOLUTION_SKIP_MARKERS)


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
    """Drop messages added during the evolution phase."""
    if mutated:
        return
    if await _has_pending_tool_approval(session_id):
        return

    memory = getattr(agent, "memory", None)
    if memory is None:
        return

    ids_to_remove = [
        msg.id
        for msg, _ in memory.content
        if msg is not None and msg.id not in pre_msg_ids
    ]
    if not ids_to_remove:
        return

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
    try:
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
    except Exception:
        logger.warning(
            "skill evolution: stash failed",
            exc_info=True,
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
    from agentscope.message import Msg
    from agentscope.pipeline import stream_printing_messages

    from qwenpaw.config.context import (
        set_current_recent_max_bytes,
        set_current_workspace_dir,
    )
    from qwenpaw.constant import WORKING_DIR
    from qwenpaw.extensions.hermes_auto_skill.prompt_extra import (
        skill_evolution_gate_assistant_text,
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
    skipped = False
    evolved = False
    pending_messages: list[tuple["Msg", bool]] = []
    pre_msg_ids = _snapshot_message_ids(agent)

    try:
        gate_msg = Msg(
            name=agent.name,
            role="assistant",
            content=skill_evolution_gate_assistant_text(agent_config),
        )
        await agent.memory.add(
            gate_msg, 
            marks=_MemoryMark.HINT
        )

        async for msg, last in stream_printing_messages(
            agents=[agent],
            coroutine_task=agent.reply(None),
        ):
            if evolved:
                yield msg, last
                continue

            pending_messages.append((msg, last))
            if _message_has_tool_use(msg):
                evolved = True
                for buffered_msg, buffered_last in pending_messages:
                    yield buffered_msg, buffered_last
                pending_messages.clear()

        if not evolved:
            skipped = True
    except Exception:
        logger.warning(
            "skill evolution: react phase failed",
            exc_info=True,
        )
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

        if skipped or not mutated:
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
