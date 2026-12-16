"""Stored inference calls, history pages, and latency aggregates."""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol

ForwardError = Literal["agent_failed", "agent_timeout"]
ForwardStatus = Literal["ok", "error"]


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
    status: ForwardStatus
    error: ForwardError | None
    created_at: datetime


@dataclass(frozen=True)
class ForwardPage:
    items: tuple[ForwardCall, ...]
    total: int


@dataclass(frozen=True)
class ForwardStats:
    count: int
    success_count: int
    error_count: int
    mean_ms: float | None
    p50_ms: float | None
    p90_ms: float | None
    p95_ms: float | None
    p99_ms: float | None


class ForwardStore(Protocol):
    """Return detached results and close the database session per operation.

    Raise ExperimentUnavailable when storage cannot complete an operation.
    """

    def save_call(self, call: ForwardCall) -> None:
        """Commit a forward_history row in its own short-lived session.

        A repeated write with the same call_id must be idempotent.
        """
        ...

    def list_calls(
        self,
        owner_id: str,
        *,
        version_id: str | None,
        status: ForwardStatus | None,
        skip: int,
        limit: int,
    ) -> ForwardPage:
        """Filter by owner, version and status in storage.

        Order by created_at DESC, call_id DESC. Return a page and the total
        matching count before pagination, from the same snapshot.
        """
        ...

    def get_stats(self, owner_id: str) -> ForwardStats:
        """Count all owned calls and aggregate only successful durations.

        Use the saved duration_ms with continuous percentiles (percentile_cont).
        Durations must be finite, or all None when no successful calls exist.
        """
        ...

    def delete_calls(self, owner_id: str) -> int:
        """Delete only the owner's existing history in one transaction.

        Return the committed delete count. A subsequent write can add a new call.
        """
        ...
