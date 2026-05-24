# -*- coding: utf-8 -*-
"""Wrap ``Runner.stream_query`` to run skill evolution after ``response.completed``."""

from __future__ import annotations

import logging
import traceback
from typing import TYPE_CHECKING, Any, AsyncGenerator, Union

from agentscope_runtime.engine.schemas.agent_schemas import (
    AgentRequest,
    AgentResponse,
    Error,
    RunStatus,
    SequenceNumberGenerator,
)
from agentscope_runtime.engine.schemas.exception import (
    AppBaseException,
    UnknownAgentException,
)

from qwenpaw.extensions.hermes_auto_skill.runner_hook import (
    clear_skill_evolution_pending,
    get_skill_evolution_pending,
    iter_skill_evolution_messages,
)

if TYPE_CHECKING:
    from agentscope_runtime.engine.schemas.agent_schemas import Event

logger = logging.getLogger(__name__)

_ORIGINAL_STREAM_QUERY = None


def _response_event_completed(event: Any) -> bool:
    resp = event
    if getattr(event, "data", None) is not None:
        resp = event.data
    elif getattr(event, "response", None) is not None:
        resp = event.response
    obj = getattr(resp, "object", None)
    status = getattr(resp, "status", None)
    err = getattr(resp, "error", None)
    return (
        obj == "response"
        and status == RunStatus.Completed
        and not err
    )


async def _stream_skill_evolution_phase(
    runner: Any,
    request: AgentRequest,
    seq_gen: SequenceNumberGenerator,
) -> AsyncGenerator[Any, None]:
    pending = get_skill_evolution_pending(runner)
    if pending is None:
        return

    from agentscope_runtime.adapters.agentscope.stream import (
        adapt_agentscope_message_stream,
    )

    response2 = AgentResponse(id=f"{request.id}-skill-evolution")
    response2.session_id = request.session_id
    yield seq_gen.yield_with_sequence(response2)

    response2.in_progress()
    yield seq_gen.yield_with_sequence(response2)

    error = None
    try:
        async for event in adapt_agentscope_message_stream(
            source_stream=iter_skill_evolution_messages(runner, pending),
            type_converters=getattr(runner, "out_type_converters", None),
        ):
            if (
                event.status == RunStatus.Completed
                and event.object == "message"
            ):
                response2.add_new_message(event)
            yield seq_gen.yield_with_sequence(event)
    except Exception as exc:
        if not isinstance(exc, AppBaseException):
            exc = UnknownAgentException(original_exception=exc)
        error = Error(code=exc.code, message=exc.message)
        logger.error(
            "skill evolution stream failed: %s",
            traceback.format_exc(),
        )

    try:
        if response2.output:
            response2.usage = response2.output[-1].usage
    except IndexError:
        pass

    if error:
        yield seq_gen.yield_with_sequence(response2.failed(error))
    else:
        yield seq_gen.yield_with_sequence(response2.completed())


async def hermes_wrapped_stream_query(
    self: Any,
    request: Union[AgentRequest, dict],
    **kwargs: Any,
) -> AsyncGenerator["Event", None]:
    """Run the original stream, then a second SSE segment for skill evolution."""
    assert _ORIGINAL_STREAM_QUERY is not None

    first_completed = False
    async for event in _ORIGINAL_STREAM_QUERY(self, request, **kwargs):
        yield event
        if _response_event_completed(event):
            first_completed = True

    if not first_completed:
        clear_skill_evolution_pending(self)
        return

    pending = get_skill_evolution_pending(self)
    if pending is None:
        return

    if isinstance(request, dict):
        request = AgentRequest(**request)

    seq_gen = SequenceNumberGenerator()
    try:
        async for event in _stream_skill_evolution_phase(
            self,
            request,
            seq_gen,
        ):
            yield event
    finally:
        clear_skill_evolution_pending(self)


def patch_runner_stream_query() -> None:
    """Monkey-patch ``Runner.stream_query`` once."""
    global _ORIGINAL_STREAM_QUERY

    from agentscope_runtime.engine.runner import Runner

    if getattr(Runner.stream_query, "_hermes_patched", False):
        return

    _ORIGINAL_STREAM_QUERY = Runner.stream_query

    async def _patched_stream_query(
        self: Any,
        request: Union[AgentRequest, dict],
        **kwargs: Any,
    ) -> AsyncGenerator[Any, None]:
        async for event in hermes_wrapped_stream_query(
            self,
            request,
            **kwargs,
        ):
            yield event

    _patched_stream_query._hermes_patched = True  # type: ignore[attr-defined]
    Runner.stream_query = _patched_stream_query  # type: ignore[method-assign]
