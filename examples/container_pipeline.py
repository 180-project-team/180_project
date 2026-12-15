"""Run one optimization iteration on a mounted 2Wiki dataset using the service settings."""

import argparse
import logging
import os
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from app.common.llm import LLMService
from app.modules.optimization_pipeline import PROJECT_ROOT, run_pipeline
from app.modules.orchestrator import ExperimentConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-questions", type=int, default=4)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-workers", type=int, default=1)
    args = parser.parse_args()
    if args.max_workers > 1 and args.batch_size is None:
        parser.error("--max-workers > 1 requires --batch-size")

    data = Path(os.environ["DATA_ROOT"])
    work = Path(os.environ["ARTIFACT_ROOT"]) / uuid4().hex
    for filename in ("selected_documents.jsonl", "selected_questions_expanded.jsonl"):
        if not (data / filename).is_file():
            parser.error(
                f"Missing {data / filename}. Check HOST_DATA_DIR and its 2wiki/ folder."
            )
    config = ExperimentConfig.from_json(
        PROJECT_ROOT / "data/optimization_config_example.json",
        PROJECT_ROOT,
    )
    config = replace(
        config,
        agent_path=Path(os.environ["AGENT_ROOT"]),
        skim_python=Path(os.environ["SKIM_PYTHON"]),
        index_dir=Path(os.environ["INDEX_ROOT"]) / "2wiki",
        corpus_path=data / "selected_documents.jsonl",
        evaluation_dataset_path=data / "selected_questions_expanded.jsonl",
        sample_size=args.num_questions,
        batch_size=args.batch_size,
        max_workers=args.max_workers,
        stopping_mode="max_iterations",
        max_iterations=1,
        improvement_threshold=None,
    )
    logging.basicConfig(format="%(asctime)s %(message)s")
    for module in (
        "app.modules.evaluator",
        "app.modules.orchestrator",
        "app.common.llm",
    ):
        logging.getLogger(module).setLevel(logging.INFO)
    with LLMService(
        model=os.environ["LLM_MODEL"],
        base_url=os.environ["LLM_BASE_URL"],
        api_key=os.environ["LLM_API_KEY"],
        request_timeout=float(os.environ["LLM_TIMEOUT_SECONDS"]),
    ) as llm:
        print(f"Report: {work / 'experiment.json'}", flush=True)
        state = run_pipeline(llm, config=config, work_dir=work)
    print(f"{state.status}, {state.stop_reason}. Final agent: {work / 'final_agent'}")


if __name__ == "__main__":
    main()
