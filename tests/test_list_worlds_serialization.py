import asyncio
import json
from datetime import UTC, datetime

import httpx

from worldlabs_api import AsyncWorldLabsClient, WorldLabsClient
from worldlabs_api.models import ListWorldsRequest

AFTER = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
BEFORE = datetime(2026, 2, 3, 4, 5, 6, tzinfo=UTC)


def _request() -> ListWorldsRequest:
    return ListWorldsRequest(
        created_after=AFTER, created_before=BEFORE, page_size=10, status="SUCCEEDED"
    )


def _handler(captured: list[dict]):
    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"worlds": []})

    return handler


def _assert_payload(captured: list[dict]) -> None:
    assert captured == [
        {
            "status": "SUCCEEDED",
            "created_after": "2026-01-02T03:04:05Z",
            "created_before": "2026-02-03T04:05:06Z",
            "page_size": 10,
        }
    ]


def test_list_worlds_serializes_datetime_filters() -> None:
    captured: list[dict] = []
    client = WorldLabsClient(api_key="test")
    client._client = httpx.Client(transport=httpx.MockTransport(_handler(captured)))
    with client:
        assert client.list_worlds(_request()).worlds == []
    _assert_payload(captured)


def test_async_list_worlds_serializes_datetime_filters() -> None:
    captured: list[dict] = []

    async def run() -> None:
        client = AsyncWorldLabsClient(api_key="test")
        client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(_handler(captured))
        )
        async with client:
            assert (await client.list_worlds(_request())).worlds == []

    asyncio.run(run())
    _assert_payload(captured)
