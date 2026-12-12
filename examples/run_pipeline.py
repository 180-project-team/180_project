"""One local optimization attempt on four different types of 2Wiki questions."""

import argparse
import json
import logging
import math
import shutil
from dataclasses import replace
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

from app.llm import LLMService
from app.orchestrator.models import ExperimentConfig
from app.orchestrator.optimization_pipeline import PROJECT_ROOT, run_pipeline


def prepare_pilot(archive: Path, inputs: Path) -> tuple[Path, Path]:
    """Use the original rows for selection only. Scoring uses expanded answers."""
    with ZipFile(archive) as data:
        selected = {}
        for line in data.open("selected_questions.jsonl"):
            row = json.loads(line)
            selected.setdefault(row["type"], row)
        if len(selected) != 4:
            raise ValueError("Ожидалось четыре типа вопросов 2Wiki")
        references = {}
        for line in data.open("selected_questions_expanded.jsonl"):
            row = json.loads(line)
            if row["id"] in references:
                raise ValueError(f"Повтор id {row['id']}")
            references[row["id"]] = row

        items = []
        for original in selected.values():
            item = references[original["id"]]
            answer = item.get("reference_answer")
            if item["question"] != original["question"] or not isinstance(answer, str) or not answer.strip():
                raise ValueError(f"Проверьте разметку {original['id']}")
            items.append(item)

        inputs.mkdir(parents=True, exist_ok=False)
        corpus = inputs / "documents.jsonl"
        questions = inputs / "questions.jsonl"
        with data.open("selected_documents.jsonl") as src, corpus.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        questions.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    return corpus, questions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?")
    parser.add_argument("--from-baseline", type=Path, help="Папка experiment с ответами Runner")
    parser.add_argument("--timeout", type=float, default=180, help="Таймаут запроса к LLM в секундах")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "data/optimization_config_example.json")
    args = parser.parse_args()
    if (args.archive is None) == (args.from_baseline is None):
        parser.error("Укажите либо ZIP, либо --from-baseline с папкой эксперимента")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Таймаут должен быть положительным")
    logging.basicConfig(format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for module in ("app.evaluator", "app.orchestrator"):
        logging.getLogger(module).setLevel(logging.INFO)
    config = ExperimentConfig.from_json(args.config, PROJECT_ROOT)
    agent = args.from_baseline / "baseline/agent" if args.from_baseline else config.agent_path
    for path in (agent / "agent_search/__init__.py", config.skim_python):
        if path is not None and not path.is_file():
            parser.error(f"Уточните путь в конфигурации: {path}")
    root = PROJECT_ROOT / "runs" / f"pilot_{uuid4().hex[:12]}"
    with LLMService(model=args.model, base_url=args.base_url, request_timeout=args.timeout) as llm:
        if args.archive is not None:
            corpus, questions = prepare_pilot(args.archive, root / "data")
            config = replace(config, corpus_path=corpus, evaluation_dataset_path=questions, sample_size=4)
        config = replace(
            config,
            stopping_mode="max_iterations", max_iterations=1, improvement_threshold=None,
        )
        work = root / "experiment"
        print(f"Результаты: {work / 'experiment.json'}", flush=True)
        state = run_pipeline(llm, config=config, work_dir=work, reuse_baseline=args.from_baseline)
        print(f"Завершение: {state.status}, {state.stop_reason}")
        print(f"{config.target_metric}: {state.baseline.target_metric_value} → {state.final.target_metric_value}")
        print(f"Итоговая версия: {state.final.final_agent_dir}")


if __name__ == "__main__":
    main()
