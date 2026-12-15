"""One local optimization attempt on four different types of 2Wiki questions."""

import argparse
import json
import logging
import math
import os
from urllib.parse import urlparse
import shutil
from dataclasses import replace
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

from app.common.llm import LLMService
from app.modules.orchestrator.models import ExperimentConfig
from app.modules.optimization_pipeline import PROJECT_ROOT, run_pipeline


def prepare_pilot(archive: Path, inputs: Path, num_questions: int = 4) -> tuple[Path, Path]:
    """Use the original rows for selection only. Scoring uses expanded answers."""
    with ZipFile(archive) as data:
        selected = {}
        all_questions = []
        for line in data.open("selected_questions.jsonl"):
            row = json.loads(line)
            all_questions.append(row)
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
        if num_questions > len(all_questions):
            raise ValueError("Недостаточно вопросов в архиве")
        chosen = list(selected.values()) if num_questions == 4 else all_questions[:num_questions]
        for original in chosen:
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
    parser.add_argument("--num-questions", type=int, default=4)
    parser.add_argument("--batch-size", type=int, help="Максимальное число вопросов в батче")
    parser.add_argument("--max-workers", type=int, help="Максимальное число одновременно выполняемых батчей")
    args = parser.parse_args()
    if args.num_questions <= 0:
        parser.error("Количество вопросов должно быть положительным")
    api_key = "EMPTY"
    if urlparse(args.base_url).hostname == "openrouter.ai":
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            parser.error("Не задан OPENROUTER_API_KEY")
    if (args.archive is None) == (args.from_baseline is None):
        parser.error("Укажите либо ZIP, либо --from-baseline с папкой эксперимента")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Таймаут должен быть положительным")
    logging.basicConfig(format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for module in ("app.modules.evaluator", "app.modules.orchestrator", "app.common.llm"):
        logging.getLogger(module).setLevel(logging.INFO)
    try:
        config = ExperimentConfig.from_json(args.config, PROJECT_ROOT)
        config = replace(
            config,
            batch_size=config.batch_size if args.batch_size is None else args.batch_size,
            max_workers=config.max_workers if args.max_workers is None else args.max_workers,
        )
    except ValueError as exc:
        parser.error(str(exc))
    agent = args.from_baseline / "baseline/agent" if args.from_baseline else config.agent_path
    for path in (agent / "agent_search/__init__.py", config.skim_python):
        if path is not None and not path.is_file():
            parser.error(f"Уточните путь в конфигурации: {path}")
    root = PROJECT_ROOT / "runs" / f"pilot_{uuid4().hex[:12]}"
    with LLMService(model=args.model, base_url=args.base_url, api_key=api_key, request_timeout=args.timeout) as llm:
        if args.archive is not None:
            corpus, questions = prepare_pilot(args.archive, root / "data", args.num_questions)
            config = replace(config, corpus_path=corpus, evaluation_dataset_path=questions, sample_size=args.num_questions)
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
