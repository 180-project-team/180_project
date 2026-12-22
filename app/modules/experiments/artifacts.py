"""Read published artifacts and package a saved SkimSearchAgent export."""

import json
import stat
from collections.abc import Iterator
from dataclasses import dataclass
from math import isfinite
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile, gettempdir
from zipfile import ZIP_DEFLATED, ZipFile

from app.common.metrics import METRIC_NAMES
from app.modules.experiments.entities import (
    ArtifactIntegrityError,
    ExperimentUnavailable,
    MetricSummary,
    ResultNotPublished,
    StoredVersion,
)
from app.modules.optimizer.skim import SKIM_PROMPT


def _relative_parts(reference: str) -> tuple[str, ...]:
    parts = tuple(reference.split("/"))
    if any(
        not part
        or part in (".", "..")
        or part.endswith((".", " "))
        or not part.isprintable()
        or any(char in part for char in '\\:<>"|?*')
        for part in parts
    ):
        raise ArtifactIntegrityError
    return parts


def _reject_link(path: Path) -> None:
    info = path.lstat()
    if (
        stat.S_ISLNK(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ArtifactIntegrityError


def _walk_error(exc: OSError) -> None:
    raise exc


def check_artifact_tree(directory: Path) -> None:
    """Check all entries before a worker traverses an already resolved directory."""
    try:
        for root, dirs, files in directory.walk(on_error=_walk_error):
            for name in (*dirs, *files):
                _reject_link(root / name)
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise ArtifactIntegrityError from exc
    except OSError as exc:
        raise ExperimentUnavailable from exc


def resolve_artifact(
    root: Path, work_dir: str, reference: str, *, directory: bool = False
) -> Path:
    """Resolve canonical POSIX references below the root and their experiment directory."""
    scope = _relative_parts(work_dir)
    parts = _relative_parts(reference)
    if len(parts) <= len(scope) or parts[: len(scope)] != scope:
        raise ArtifactIntegrityError
    path = root
    try:
        for part in parts:
            path = path / part
            _reject_link(path)
        path = path.resolve(strict=True)
        experiment_root = root.joinpath(*scope)
        if not path.is_relative_to(experiment_root) or path == experiment_root:
            raise ArtifactIntegrityError
        if not (path.is_dir() if directory else path.is_file()):
            raise ArtifactIntegrityError
    except (FileNotFoundError, NotADirectoryError, ValueError, RuntimeError) as exc:
        raise ArtifactIntegrityError from exc
    except OSError as exc:
        raise ExperimentUnavailable from exc
    return path


def read_artifact_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (
        FileNotFoundError,
        NotADirectoryError,
        IsADirectoryError,
        UnicodeError,
    ) as exc:
        raise ArtifactIntegrityError from exc
    except OSError as exc:
        raise ExperimentUnavailable from exc


def read_artifact_object(path: Path) -> dict:
    try:
        value = json.loads(read_artifact_text(path))
    except ValueError as exc:
        raise ArtifactIntegrityError from exc
    if not isinstance(value, dict):
        raise ArtifactIntegrityError
    return value


@dataclass(frozen=True)
class EvaluationSummary:
    total_questions: int
    successful_questions: int
    failed_questions: int
    metrics: dict[str, MetricSummary]


def read_evaluation_summary(path: Path) -> EvaluationSummary:
    summary = read_artifact_object(path)
    total = summary.get("total_questions")
    successful = summary.get("successful_questions")
    failed = summary.get("failed_questions")
    if (
        type(total) is not int
        or type(successful) is not int
        or type(failed) is not int
        or successful < 0
        or failed < 0
        or successful + failed != total
    ):
        raise ArtifactIntegrityError
    metrics = {}
    for metric in METRIC_NAMES:
        value = summary.get(metric)
        if not isinstance(value, dict) or "mean" not in value:
            raise ArtifactIntegrityError
        mean, count = value["mean"], value.get("count")
        if (
            type(count) is not int
            or not 0 <= count <= total
            or (count == 0 and mean is not None)
            or (
                count > 0
                and (
                    type(mean) not in (int, float)
                    or not 0 <= mean <= 1
                    or not isfinite(mean)
                )
            )
        ):
            raise ArtifactIntegrityError
        metrics[metric] = MetricSummary(mean, count)
    return EvaluationSummary(total, successful, failed, metrics)


@dataclass(frozen=True)
class VersionEvaluation:
    version: StoredVersion
    summary: EvaluationSummary


def read_version_evaluation(
    root: Path, work_dir: str, version: StoredVersion
) -> VersionEvaluation:
    reference = version.result.evaluation_summary_path
    if reference is None:
        raise ResultNotPublished
    return VersionEvaluation(
        version, read_evaluation_summary(resolve_artifact(root, work_dir, reference))
    )


_PACKAGE_FILES = ("LICENSE", "README.md", "pyproject.toml")
_EXCLUDED = {
    "venv",
    "env",
    "virtualenv",
    "__pycache__",
    "build",
    "dist",
    "cache",
    "caches",
    "indexes",
    "skim_indexes",
    "outputs",
    "runs",
    "data",
    "secrets",
    "credentials",
    "local_settings",
    "settings_local",
    "local_config",
    "config_local",
    "local_env",
    "env_local",
    "api_key",
    "api_keys",
    "private_key",
    "private",
}


def _excluded(name: str) -> bool:
    stem = Path(name).stem.casefold().replace("-", "_")
    return (
        name.startswith(".")
        or stem in _EXCLUDED
        or "credential" in stem
        or "secret" in stem
    )


def _package_paths(export: Path) -> Iterator[PurePosixPath]:
    for name in _PACKAGE_FILES:
        yield PurePosixPath(name)
    package = export / "agent_search"
    _reject_link(package)
    if not package.is_dir():
        raise ArtifactIntegrityError

    for path, directories, files in package.walk(on_error=_walk_error):
        directories[:] = sorted(name for name in directories if not _excluded(name))
        for name in directories:
            _reject_link(path / name)
        for name in sorted(files):
            if _excluded(name):
                continue
            entry = path / name
            _reject_link(entry)
            relative = PurePosixPath(entry.relative_to(export).as_posix())
            if entry.suffix == ".py" or any(
                relative.match(pattern)
                for pattern in (
                    "agent_search/tasks/*/prompt.md",
                    "agent_search/tools/*/*.md",
                    "agent_search/training/patches/*.patch",
                )
            ):
                yield relative


def build_agent_archive(root: Path, work_dir: str, export_reference: str) -> Path:
    if export_reference != f"{work_dir}/final_agent":
        raise ArtifactIntegrityError
    export = resolve_artifact(root, work_dir, export_reference, directory=True)
    try:
        temp_root = Path(gettempdir()).resolve(strict=True)
    except (OSError, ValueError, RuntimeError) as exc:
        raise ExperimentUnavailable from exc
    if temp_root.is_relative_to(root):
        raise ExperimentUnavailable

    archive_path = None
    ready = False
    try:
        members = tuple(_package_paths(export))
        if (
            PurePosixPath("agent_search/__init__.py") not in members
            or PurePosixPath(SKIM_PROMPT.as_posix()) not in members
        ):
            raise ArtifactIntegrityError
        with NamedTemporaryFile(
            dir=temp_root, prefix="skim-agent-", suffix=".zip", delete=False
        ) as temporary:
            archive_path = Path(temporary.name)
        with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
            for member in members:
                file = resolve_artifact(
                    root, work_dir, f"{export_reference}/{member.as_posix()}"
                )
                archive.write(file, arcname=member.as_posix())
        ready = True
        return archive_path
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError) as exc:
        if archive_path is None and not temp_root.is_dir():
            raise ExperimentUnavailable from exc
        raise ArtifactIntegrityError from exc
    except OSError as exc:
        raise ExperimentUnavailable from exc
    finally:
        if not ready and archive_path is not None:
            archive_path.unlink(missing_ok=True)
