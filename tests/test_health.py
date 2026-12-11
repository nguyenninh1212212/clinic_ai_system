import asyncio

from httpx import ASGITransport, AsyncClient

from app import main


class FakeConnection:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None

    async def execute(self, _statement):
        return 1


class FakeEngine:
    def connect(self):
        return FakeConnection()

    async def dispose(self):
        return None


def test_health_reports_ready_when_database_is_reachable(monkeypatch):
    monkeypatch.setattr(main, "engine", FakeEngine())
    monkeypatch.setattr(main.settings, "workflow_checkpoint_enabled", False)

    async def request_health():
        async with main.app.router.lifespan_context(main.app):
            async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
                return await client.get("/api/v1/health")

    response = asyncio.run(request_health())

    assert response.status_code == 200
    assert response.json() == {"success": True, "data": {"status": "ok"}, "metadata": {}}


def test_openapi_exposes_versioned_health_endpoint():
    schema = main.app.openapi()

    assert "/api/v1/health" in schema["paths"]
    assert "/api/v1/vision/analyze/{document_id}" in schema["paths"]
    assert "/api/v1/rag/query" in schema["paths"]
    assert "/api/v1/appointments" in schema["paths"]
    assert "/api/v1/ai/clinical/analyze" in schema["paths"]


def test_lifespan_initializes_postgres_checkpoint_store(monkeypatch):
    calls = []

    class FakePool:
        def __init__(self, **kwargs):
            calls.append(("pool", kwargs))

        async def open(self):
            calls.append(("open", None))

        async def close(self):
            calls.append(("close", None))

    class FakeSaver:
        def __init__(self, pool, serde):
            self.pool = pool
            self.serde = serde

        async def setup(self):
            calls.append(("setup", None))

    monkeypatch.setattr(main, "AsyncConnectionPool", FakePool)
    monkeypatch.setattr(main, "AsyncPostgresSaver", FakeSaver)
    monkeypatch.setattr(main, "engine", FakeEngine())
    monkeypatch.setattr(main.settings, "workflow_checkpoint_enabled", True)

    async def enter_lifespan():
        async with main.app.router.lifespan_context(main.app):
            assert isinstance(main.app.state.workflow_checkpointer, FakeSaver)

    asyncio.run(enter_lifespan())

    assert [name for name, _ in calls] == ["pool", "open", "setup", "close"]
