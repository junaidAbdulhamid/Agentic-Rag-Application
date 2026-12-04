"""Model usage capture via a LangChain configure hook.

`with track_usage() as usage:` makes every LangChain chat model invoked
inside the block (in this context, including inside LangGraph nodes)
report to `usage`, without passing callbacks through application code.
Production code is untouched: outside the block the hook is inactive.

Token counts come only from provider usage metadata on the returned
AIMessage. A call without metadata is counted in `calls_without_usage`,
which makes the totals "unknown" rather than silently low.
"""

import threading
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, Optional

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.tracers.context import register_configure_hook

_usage_handler: ContextVar[Optional["UsageTracker"]] = ContextVar(
    "rag_eval_usage_tracker", default=None
)
# Registered once per process (the hook reads the ContextVar at call time).
register_configure_hook(_usage_handler, inheritable=True)


class UsageTracker(BaseCallbackHandler):

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self.calls = 0
        self.calls_without_usage = 0
        self.by_model: Dict[str, Dict[str, int]] = {}

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        usage = None
        model = "unknown"
        try:
            generation = response.generations[0][0]
        except IndexError:
            generation = None
        if isinstance(generation, ChatGeneration) and isinstance(
            generation.message, AIMessage
        ):
            usage = generation.message.usage_metadata
            model = generation.message.response_metadata.get(
                "model_name", model
            ) or model
        with self._lock:
            self.calls += 1
            if not usage:
                self.calls_without_usage += 1
                return
            totals = self.by_model.setdefault(
                model, {"calls": 0, "input_tokens": 0, "output_tokens": 0}
            )
            totals["calls"] += 1
            totals["input_tokens"] += int(usage.get("input_tokens", 0))
            totals["output_tokens"] += int(usage.get("output_tokens", 0))

    def totals(self, expected_calls: Optional[int] = None) -> Dict[str, Any]:
        """Token totals, or None when any call's usage is unknown.

        expected_calls: the application-level number of calls. If the
        tracker observed fewer (e.g. a call bypassed LangChain or was
        mocked), usage is incomplete and totals are unknown.
        """
        complete = self.calls_without_usage == 0 and (
            expected_calls is None or self.calls == expected_calls
        )
        if expected_calls == 0 and self.calls == 0:
            complete = True
        input_tokens = sum(m["input_tokens"] for m in self.by_model.values())
        output_tokens = sum(m["output_tokens"] for m in self.by_model.values())
        return {
            "observed_calls": self.calls,
            "usage_complete": complete,
            "input_tokens": input_tokens if complete else None,
            "output_tokens": output_tokens if complete else None,
            "by_model": {k: dict(v) for k, v in self.by_model.items()},
        }


@contextmanager
def track_usage() -> Iterator[UsageTracker]:
    tracker = UsageTracker()
    token = _usage_handler.set(tracker)
    try:
        yield tracker
    finally:
        _usage_handler.reset(token)
