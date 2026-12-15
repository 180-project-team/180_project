"""Diagnostic result values shared by Diagnostics and Optimizer."""

from enum import Enum


class DiagnosisStatus(str, Enum):
    FAILURE_FOUND = "FAILURE_FOUND"
    NO_FAILURE_DETECTED = "NO_FAILURE_DETECTED"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    DIAGNOSTIC_ERROR = "DIAGNOSTIC_ERROR"


class SuggestedScope(str, Enum):
    PROMPT = "PROMPT"
    STRUCTURAL = "STRUCTURAL"
    CODE = "CODE"
    UNKNOWN = "UNKNOWN"
