import os

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine, URL, make_url


def get_database_url() -> URL | None:
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        return None

    url = make_url(database_url)
    if url.drivername == "postgresql":
        url = url.set(drivername="postgresql+psycopg")
    return url


def create_database_engine() -> Engine | None:
    url = get_database_url()
    if url is None:
        return None

    return create_engine(
        url,
        pool_pre_ping=True,
        pool_timeout=3,
        connect_args={
            "connect_timeout": 3,
            "options": "-c statement_timeout=3000",
        },
    )
