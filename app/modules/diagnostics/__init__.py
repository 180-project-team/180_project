"""Public diagnostics interface."""

from app.common.enums import DiagnosisStatus, SuggestedScope
from app.modules.diagnostics.core import diagnose, diagnose_case
from app.modules.diagnostics.artifacts import diagnose_run, load_diagnostic_cases
from app.modules.diagnostics.classifier import Classification, FailureClassifier, LLMClassifier
from app.modules.diagnostics.normalizer import normalize_trace
from app.modules.diagnostics.quality import QualityThresholds
from app.modules.diagnostics.rules import check_rules
from app.modules.diagnostics.entities import (
    Confidence, DiagnosisBatchResult, DiagnosisReport,
    EvidenceRef, FailureType, TraceEvent, TraceEventType,
    DiagnosticSignal, SignalLevel,
    BehaviorPattern, ClassifierAttempt, DiagnosisSummary, Hypothesis,
)

__all__ = [
    "diagnose", "diagnose_case", "diagnose_run", "load_diagnostic_cases",
    "Confidence", "DiagnosisBatchResult", "DiagnosisReport",
    "DiagnosisStatus", "EvidenceRef", "FailureType", "SuggestedScope",
    "normalize_trace", "TraceEvent", "TraceEventType",
    "check_rules", "DiagnosticSignal", "SignalLevel",
    "BehaviorPattern", "DiagnosisSummary",
    "Hypothesis", "QualityThresholds",
    "Classification", "ClassifierAttempt", "FailureClassifier", "LLMClassifier",
]
