"""Implementations of the common start / ask / stop protocol."""

from app.modules.runner.adapters.base import AgentAdapter, CallableAdapter
from app.modules.runner.adapters.skim import SkimSearchAdapter
from app.modules.runner.adapters.subprocess import SubprocessJSONLAdapter

__all__ = ["AgentAdapter", "CallableAdapter", "SkimSearchAdapter", "SubprocessJSONLAdapter"]
