from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import asdict, is_dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from app.modules.optimizer.skim import SKIM_PROMPT


TEXT_FILE_SUFFIXES = {
    ".py",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".jsonl",
    ".md",
    ".txt",
}

SKIPPED_DIRECTORIES = {
    "__pycache__",
    ".git",
    ".venv",
    "venv",
}

COPY_IGNORE_PATTERNS = (
    "__pycache__",
    ".git",
    ".venv",
    "venv",
    "*.pyc",
    "*.pyo",
)

FULL_ANSWER_RULE = (
    "Inside the tags, give a concise answer in English with the final answer and "
    "all necessary intermediate facts supported by the retrieved documents. "
    "Name the entities and make their relationships explicit."
)


def prepare_skim_prompt(baseline: Path) -> None:
    """Set the shared answer format once, on the experiment's baseline copy."""
    path = baseline / SKIM_PROMPT
    prompt = path.read_text(encoding="utf-8")
    short_rule = (
        "Put only the short answer span inside the tags (the entity, number or date), "
        "not a sentence and not an explanation."
    )
    if FULL_ANSWER_RULE in prompt:
        return
    if prompt.count(short_rule) != 1:
        raise ValueError(f"Проверьте инструкцию ответа в {path} для SkimSearchAgent 0.3.0")
    path.write_text(prompt.replace(short_rule, FULL_ANSWER_RULE), encoding="utf-8")


def _contains_runtime_data(directory: Path, inside_example: bool = False) -> bool:
    entries = list(directory.iterdir())
    if not entries:
        return not inside_example

    for entry in entries:
        entry_inside_example = inside_example or entry.name == "example"
        if entry.is_dir():
            if _contains_runtime_data(entry, entry_inside_example):
                return True
        elif not entry_inside_example:
            return True

    return False


def prepare_outputs(output_dir: str | Path) -> Path:
    path = Path(output_dir)
    if path.exists():
        if not path.is_dir():
            raise NotADirectoryError(path)
        if any(path.iterdir()) and _contains_runtime_data(path):
            raise FileExistsError(
                f"Папка outputs уже содержит результаты прошлого запуска: {path}"
            )
    else:
        path.mkdir(parents=True)
    return path.resolve()


def check_source_agent(agent_path: str | Path) -> Path:
    path = Path(agent_path)
    if not path.is_dir():
        raise FileNotFoundError(f"Папка агента не найдена: {path}")
    if not any(path.iterdir()):
        raise ValueError(f"Папка агента пустая: {path}")
    return path.resolve()


def check_final_agent_dir(final_agent_dir: str | Path) -> Path:
    path = Path(final_agent_dir)
    if path.exists():
        raise FileExistsError(f"Папка для финального агента уже существует: {path}")
    return path.resolve()


def copy_agent(source: str | Path, destination: str | Path) -> Path:
    source_path = check_source_agent(source)
    destination_path = Path(destination)
    if destination_path.exists():
        raise FileExistsError(destination_path)

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copytree(
            source_path,
            destination_path,
            ignore=shutil.ignore_patterns(*COPY_IGNORE_PATTERNS),
        )
    except Exception:
        if destination_path.exists():
            shutil.rmtree(destination_path, ignore_errors=True)
        raise

    return destination_path.resolve()


def check_candidate_agent(agent_path: str | Path) -> Path:
    path = Path(agent_path)
    if not path.is_dir() or not any(path.iterdir()):
        raise ValueError(f"Новая версия агента не создана или папка пустая: {path}")
    return path.resolve()


def _visible_entries(directory: Path) -> list[Path]:
    return sorted(
        (
            entry
            for entry in directory.iterdir()
            if entry.name not in SKIPPED_DIRECTORIES
        ),
        key=lambda entry: (not entry.is_dir(), entry.name.lower()),
    )


def _build_tree(root: Path) -> str:
    lines = [root.name + "/"]

    def walk(directory: Path, prefix: str) -> None:
        entries = _visible_entries(directory)
        for entry in entries:
            suffix = "/" if entry.is_dir() else ""
            lines.append(f"{prefix}|-- {entry.name}{suffix}")
            if entry.is_dir():
                walk(entry, prefix + "|   ")

    walk(root, "")
    return "\n".join(lines)


def build_agent_code(agent_path: str | Path) -> str:
    root = check_source_agent(agent_path)
    parts = ["Структура проекта:", "", _build_tree(root)]

    # L1 needs the project layout and the actual research task, not the corpus
    # or thousands of examples bundled with a Skim checkout.
    if (root / SKIM_PROMPT).is_file():
        prompt = (root / SKIM_PROMPT).read_text(encoding="utf-8")
        parts.extend(["", "", f"===== FILE: {SKIM_PROMPT.as_posix()} =====", "", prompt])
        return "\n".join(parts)

    files = sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file()
            and path.suffix.lower() in TEXT_FILE_SUFFIXES
            and not any(
                part in SKIPPED_DIRECTORIES
                for part in path.relative_to(root).parts
            )
        ),
        key=lambda path: path.relative_to(root).as_posix(),
    )

    for path in files:
        relative_path = path.relative_to(root).as_posix()
        content = path.read_text(encoding="utf-8", errors="replace")
        parts.extend(["", "", f"===== FILE: {relative_path} =====", "", content])

    return "\n".join(parts)


def apply_patch(agent_path: str | Path, patch_path: str | Path) -> None:
    root = check_candidate_agent(agent_path)
    patch = Path(patch_path).resolve()
    if not patch.is_file():
        raise FileNotFoundError(patch)

    # The experiment may live inside another Git repository. Keep Git rooted
    # at this copy so a parent worktree cannot cause a silently skipped patch.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CEILING_DIRECTORIES"] = str(root.parent)
    payload = patch.read_bytes()
    for flags in (["--check"], []):
        result = subprocess.run(
            ["git", "apply", *flags, f"--include={SKIM_PROMPT.as_posix()}", "-"],
            input=payload, cwd=root, env=env, capture_output=True, check=False,
        )
        if result.returncode:
            message = result.stderr.decode(errors="replace").strip()
            raise RuntimeError(f"Не удалось применить файл .patch: {message}")


def _relative_path(path: Path, project_root: Path) -> str:
    return os.path.relpath(path.absolute(), project_root.resolve())


def _json_value(value: Any, project_root: Path) -> Any:
    if is_dataclass(value):
        return _json_value(asdict(value), project_root)
    if isinstance(value, Path):
        return _relative_path(value, project_root)
    if isinstance(value, dict):
        return {key: _json_value(item, project_root) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_value(item, project_root) for item in value]
    if isinstance(value, tuple):
        return [_json_value(item, project_root) for item in value]
    return value


def write_experiment_state(
    state: Any,
    path: str | Path,
    project_root: str | Path,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = _json_value(state, Path(project_root))

    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=destination.parent,
        delete=False,
    ) as temporary:
        json.dump(payload, temporary, ensure_ascii=False, indent=2, allow_nan=False)
        temporary.write("\n")
        temporary_path = Path(temporary.name)

    temporary_path.replace(destination)
