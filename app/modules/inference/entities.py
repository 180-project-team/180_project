"""Records written to forward_history after one agent invocation."""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol

ForwardError = Literal["agent_failed", "agent_timeout"]


class AgentExecutionFailed(Exception):
    """The adapter did not complete successfully."""


class AgentTimedOut(Exception):
    """The adapter raised a typed timeout."""


class IncompatibleVersion(Exception):
    """The deployed infrastructure cannot reproduce the saved launch settings."""


@dataclass(frozen=True)
class ForwardCall:
    call_id: str
    owner_id: str
    version_id: str
    question: str
    answer: str | None
    duration_ms: float
    status: Literal["ok", "error"]
    error: ForwardError | None
    created_at: datetime


class ForwardStore(Protocol):
    def save_call(self, call: ForwardCall) -> None:
        """Commit a forward_history row in its own short-lived session.

        A repeated write with the same call_id must be idempotent. Raise
        ExperimentUnavailable when storage cannot commit the row.
        """
        ...
