"""External, agent-independent, trace-guided prompt optimization."""

from app.modules.optimizer.diagnostic_report import load_diagnosis_reports, prompt_hypotheses
from app.modules.optimizer.evaluation_report import EvaluationReport, load_evaluation_report
from app.modules.optimizer.generator import LLMPatchGenerator, PromptModelPort
from app.modules.optimizer.entities import PromptComponent, PromptLesson, PromptPatch, PromptState, digest
from app.modules.optimizer.optimizer import propose_candidate
from app.modules.optimizer.policy import PromptGuard, SelectionConfig, SelectionPolicy
from app.modules.optimizer.renderer import PromptRenderer, RenderedPromptBundle
from app.modules.optimizer.service import OptimizationResult, PromptOptimizer
from app.modules.optimizer.source_generator import LLMSourcePatchGenerator, SourcePatchGenerator
from app.modules.optimizer.source_patch import SourcePromptPatch

__all__ = [
    "load_diagnosis_reports", "prompt_hypotheses", "PromptOptimizer", "OptimizationResult",
    "LLMSourcePatchGenerator", "SourcePatchGenerator", "SourcePromptPatch",
    "EvaluationReport", "load_evaluation_report",
    "LLMPatchGenerator", "PromptModelPort",
    "PromptComponent", "PromptLesson", "PromptPatch", "PromptState", "digest",
    "propose_candidate", "PromptGuard", "SelectionConfig", "SelectionPolicy",
    "PromptRenderer", "RenderedPromptBundle",
]
