"""Public metadata shared by the system endpoint and OpenAPI."""

from app.modules.experiments.entities import StoppingMode

SERVICE_NAME = "Project 180"
SERVICE_DESCRIPTION = (
    "Сервис автоматической диагностики и оптимизации промптов LLM-агентов."
)
SERVICE_VERSION = "0.1.0"
AVAILABLE_STOPPING_MODES: tuple[StoppingMode, ...] = ("max_iterations",)
