# -*- coding: utf-8 -*-
"""Wrap ``Runner.stream_query`` to run skill evolution in the same response."""

from __future__ import annotations

import logging
import traceback
from typing import TYPE_CHECKING, Any, AsyncGenerator, Union

from agentscope_runtime.engine.schemas.agent_schemas import (
    AgentRequest,
    AgentResponse,
    RunStatus,
    SequenceNumberGenerator,
)

from qwenpaw.extensions.hermes_auto_skill.runner_hook import (
    clear_skill_evolution_pending,
    get_skill_evolution_pending,
    iter_skill_evolution_messages,
)

if TYPE_CHECKING:
    from agentscope_runtime.engine.schemas.agent_schemas import Event

logger = logging.getLogger(__name__)


def _extract_response_from_event(event: Any) -> AgentResponse | None:
    resp = event
    if getattr(event, "data", None) is not None:
        resp = event.data
    elif getattr(event, "response", None) is not None:
        resp = event.response
    if getattr(resp, "object", None) == "response":
        return resp
    return None


def _response_event_completed(event: Any) -> bool:
    resp = _extract_response_from_event(event)
    if resp is None:
        return False
    status = getattr(resp, "status", None)
    err = getattr(resp, "error", None)
    return status == RunStatus.Completed and not err


async def _stream_skill_evolution_into_response(
    runner: Any,
    pending: Any,
    response: AgentResponse,
    seq_gen: SequenceNumberGenerator,
) -> AsyncGenerator[Any, None]:
    """Append skill-evolution events to an existing in-flight response."""
    from agentscope_runtime.adapters.agentscope.stream import (
        adapt_agentscope_message_stream,
    )

    try:
        async for event in adapt_agentscope_message_stream(
            source_stream=iter_skill_evolution_messages(runner, pending),
            type_converters=getattr(runner, "out_type_converters", None),
        ):
            if (
                event.status == RunStatus.Completed
                and event.object == "message"
            ):
                response.add_new_message(event)
            yield seq_gen.yield_with_sequence(event)
    except Exception:
        logger.error(
            "skill evolution stream failed: %s",
            traceback.format_exc(),
        )

    try:
        if response.output:
            response.usage = response.output[-1].usage
    except IndexError:
        pass

    yield seq_gen.yield_with_sequence(response.completed())


async def hermes_wrapped_stream_query(
    self: Any,
    request: Union[AgentRequest, dict],
    original_stream_query: Any,
    **kwargs: Any,
) -> AsyncGenerator["Event", None]:
    """Run skill evolution in the same response after intercepting completed."""
    held_completed: Any | None = None
    async for event in original_stream_query(self, request, **kwargs):
        if _response_event_completed(event):
            held_completed = event
            continue
        yield event

    if held_completed is None:
        clear_skill_evolution_pending(self)
        return

    pending = get_skill_evolution_pending(self)
    if pending is None:
        yield held_completed
        return

    try:
        if isinstance(request, dict):
            request = AgentRequest(**request)

        response = _extract_response_from_event(held_completed)
        if response is None:
            yield held_completed
            return

        last_seq = getattr(held_completed, "sequence_number", None)
        seq_start = (last_seq + 1) if isinstance(last_seq, int) else 0
        seq_gen = SequenceNumberGenerator(start=seq_start)

        async for event in _stream_skill_evolution_into_response(
            self,
            pending,
            response,
            seq_gen,
        ):
            yield event
    except Exception:
        logger.error(
            "skill evolution: outer stream failed",
            exc_info=True,
        )
        yield held_completed
    finally:
        clear_skill_evolution_pending(self)


def patch_runner_stream_query() -> None:
    """Monkey-patch ``Runner.stream_query`` once."""
    from agentscope_runtime.engine.runner import Runner

    if getattr(Runner.stream_query, "_hermes_patched", False):
        return

    original_stream_query = Runner.stream_query

    async def _patched_stream_query(
        self: Any,
        request: Union[AgentRequest, dict],
        **kwargs: Any,
    ) -> AsyncGenerator[Any, None]:
        async for event in hermes_wrapped_stream_query(
            self,
            request,
            original_stream_query,
            **kwargs,
        ):
            yield event

    _patched_stream_query._hermes_patched = True  # type: ignore[attr-defined]
    Runner.stream_query = _patched_stream_query  # type: ignore[method-assign]
