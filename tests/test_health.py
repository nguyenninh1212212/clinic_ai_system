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
