"""Field names shared by evaluation, diagnostics and orchestration."""

METRIC_NAMES = (
    "fact_recall",
    "fact_precision",
    "retrieval_fact_recall",
    "faithfulness",
)

EXECUTION_METRIC_NAMES = (
    "duration_ms",
    "tool_calls_count",
    "successful_tool_calls_count",
    "failed_tool_calls_count",
)
