import os

from sqlalchemy.orm import sessionmaker

from app.db.repositories.users import SQLAlchemyUserStore
from app.db.session import create_database_engine
from app.modules.auth.service import (
    AuthenticationUnavailable,
    AuthService,
    UserAlreadyExists,
)


def main() -> None:
    username = os.environ.get("DEMO_USERNAME")
    password = os.environ.get("DEMO_PASSWORD")
    if not username or not username.strip() or not password or not password.strip():
        raise SystemExit("Set DEMO_USERNAME and DEMO_PASSWORD")

    engine = create_database_engine()
    if engine is None:
        raise SystemExit("DATABASE_URL is required")

    try:
        service = AuthService(
            users=SQLAlchemyUserStore(sessionmaker(bind=engine)),
            secret=None,
        )
        try:
            service.register(username, password)
            print("Demo user created.")
        except UserAlreadyExists:
            print("Demo user already exists.")
        except AuthenticationUnavailable:
            raise SystemExit("Could not initialize demo user") from None
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
