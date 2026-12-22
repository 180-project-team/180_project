"""Dependencies for deployment metadata, database health and authentication."""

import os
from typing import Annotated, cast

from fastapi import Depends, Request
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.db.repositories.experiments import SQLAlchemyExperimentStore
from app.db.repositories.forward import SQLAlchemyForwardStore
from app.db.repositories.users import SQLAlchemyUserStore
from app.modules.auth.service import AuthService, UserStore
from app.modules.experiments.config import load_question_count
from app.modules.experiments.entities import ExperimentStore
from app.modules.inference.entities import ForwardStore


def get_available_questions(request: Request) -> int | None:
    data_root = getattr(request.app.state, "data_root", None)
    return load_question_count(data_root) if data_root is not None else None


def get_session_factory(request: Request) -> sessionmaker[Session] | None:
    return cast(
        sessionmaker[Session] | None,
        getattr(request.app.state, "session_factory", None),
    )


def check_database_health(request: Request) -> bool:
    engine: Engine | None = getattr(request.app.state, "db_engine", None)
    if engine is None:
        return False
    try:
        with engine.connect() as connection:
            return connection.execute(text("SELECT 1")).scalar_one() == 1
    except SQLAlchemyError:
        return False


def get_jwt_secret() -> str | None:
    secret = os.environ.get("JWT_SECRET")
    return secret if secret and secret.strip() else None


def get_user_store(
    sessions: Annotated[sessionmaker[Session] | None, Depends(get_session_factory)],
) -> UserStore | None:
    return SQLAlchemyUserStore(sessions) if sessions is not None else None


def create_experiment_store(
    sessions: sessionmaker[Session] | None,
) -> ExperimentStore | None:
    return SQLAlchemyExperimentStore(sessions) if sessions is not None else None


def get_experiment_store(request: Request) -> ExperimentStore | None:
    return getattr(request.app.state, "experiment_store", None)


def get_forward_store(
    sessions: Annotated[sessionmaker[Session] | None, Depends(get_session_factory)],
) -> ForwardStore | None:
    return SQLAlchemyForwardStore(sessions) if sessions is not None else None


def get_auth_service(
    users: Annotated[UserStore | None, Depends(get_user_store)],
) -> AuthService:
    return AuthService(users=users, secret=get_jwt_secret())
