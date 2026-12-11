from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


def to_psycopg_conninfo(database_url: str) -> str:
    """Adapt the SQLAlchemy/asyncpg URL for psycopg and LangGraph checkpoints."""
    normalized = database_url.replace("postgresql+asyncpg://", "postgresql://", 1)
    parts = urlsplit(normalized)
    query = parse_qsl(parts.query, keep_blank_values=True)
    ssl_values = [value for key, value in query if key == "ssl"]
    if ssl_values:
        query = [(key, value) for key, value in query if key != "ssl"]
        if not any(key == "sslmode" for key, _ in query):
            query.append(("sslmode", ssl_values[-1]))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))
