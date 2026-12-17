"""Dependencies for deployment metadata, database health and authentication."""

import os
from typing import Annotated

from fastapi import Depends, Request

from app.modules.auth.service import AuthService, UserStore
from app.modules.experiments.config import load_question_count
from app.modules.experiments.entities import ExperimentStore
from app.modules.inference.entities import ForwardStore


def get_available_questions(request: Request) -> int | None:
    data_root = getattr(request.app.state, "data_root", None)
    return load_question_count(data_root) if data_root is not None else None


def check_database_health() -> bool:
    """Report unavailability until a bounded database probe is connected."""
    return False


def get_jwt_secret() -> str | None:
    secret = os.environ.get("JWT_SECRET")
    return secret if secret and secret.strip() else None


def get_user_store() -> UserStore | None:
    """Supply the user lookup adapter when database integration is available."""
    return None


def create_experiment_store() -> ExperimentStore | None:
    """Create the application-scoped adapter once the PostgreSQL adapter is integrated."""
    return None


def get_experiment_store(request: Request) -> ExperimentStore | None:
    return getattr(request.app.state, "experiment_store", None)


def get_forward_store() -> ForwardStore | None:
    """Supply the PostgreSQL forward_history adapter when integrated."""
    return None


def get_auth_service(
    users: Annotated[UserStore | None, Depends(get_user_store)],
) -> AuthService:
    return AuthService(users=users, secret=get_jwt_secret())
