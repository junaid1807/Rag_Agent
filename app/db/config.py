import os

from sqlalchemy.engine import URL, make_url


def database_url_from_environment() -> str:
    database_url = os.getenv("DATABASE_URL")
    if database_url:
        return database_url

    password = os.getenv("POSTGRES_PASSWORD")
    if not password:
        raise RuntimeError(
            "Set DATABASE_URL or POSTGRES_PASSWORD in the environment or .env file."
        )

    return URL.create(
        "postgresql+psycopg",
        username=os.getenv("POSTGRES_USER", "rag_agent"),
        password=password,
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5433")),
        database=os.getenv("POSTGRES_DB", "rag_agent"),
    ).render_as_string(hide_password=False)


def checkpoint_connection_string(database_url: str) -> str:
    return make_url(database_url).set(drivername="postgresql").render_as_string(
        hide_password=False
    )
