from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import User
from app.modules.auth.service import AuthenticationUnavailable, UserAccount


def to_account(user: User) -> UserAccount:
    return UserAccount(
        id=str(user.id),
        username=user.username,
        password_hash=user.password_hash,
        is_active=user.is_active,
    )


class SQLAlchemyUserStore:
    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self.sessions = sessions

    def find_by_username(self, username: str) -> UserAccount | None:
        try:
            with self.sessions() as session:
                user = session.scalar(select(User).where(User.username == username))
                return to_account(user) if user is not None else None
        except SQLAlchemyError as exc:
            raise AuthenticationUnavailable from exc

    def find_by_subject(self, subject: str) -> UserAccount | None:
        try:
            user_id = UUID(subject)
        except ValueError:
            return None

        try:
            with self.sessions() as session:
                user = session.get(User, user_id)
                return to_account(user) if user is not None else None
        except SQLAlchemyError as exc:
            raise AuthenticationUnavailable from exc

    def create_user(self, username: str, password_hash: str) -> UserAccount | None:
        statement = (
            insert(User)
            .values(username=username, password_hash=password_hash)
            .on_conflict_do_nothing(index_elements=[User.username])
            .returning(User)
        )
        try:
            with self.sessions.begin() as session:
                user = session.scalars(statement).one_or_none()
                return to_account(user) if user is not None else None
        except SQLAlchemyError as exc:
            raise AuthenticationUnavailable from exc
