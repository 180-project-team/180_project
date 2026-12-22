from alembic import context
from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from sqlalchemy.pool import NullPool

from app.db.models import Base
from app.db.session import get_database_url


database_url = get_database_url()
if database_url is None:
    raise RuntimeError("DATABASE_URL is required for migrations")


def run_migrations_offline(database_url: URL) -> None:
    context.configure(
        url=database_url,
        target_metadata=Base.metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online(database_url: URL) -> None:
    engine = create_engine(
        database_url,
        poolclass=NullPool,
        connect_args={"connect_timeout": 3},
    )
    try:
        with engine.connect() as connection:
            context.configure(connection=connection, target_metadata=Base.metadata)
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


if context.is_offline_mode():
    run_migrations_offline(database_url)
else:
    run_migrations_online(database_url)
