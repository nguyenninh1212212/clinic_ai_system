import asyncio
import json
from uuid import UUID

import aio_pika

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.modules.documents import process_document
from app.modules.job_queue import QUEUE_NAME


async def main() -> None:
    settings = get_settings()
    if not settings.rabbitmq_url:
        raise RuntimeError("RABBITMQ_URL is required for the document worker")
    configure_logging(settings.log_level)
    connection = await aio_pika.connect_robust(settings.rabbitmq_url)
    channel = await connection.channel()
    await channel.set_qos(prefetch_count=2)
    queue = await channel.declare_queue(QUEUE_NAME, durable=True)
    async with queue.iterator() as iterator:
        async for message in iterator:
            async with message.process(requeue=True):
                payload = json.loads(message.body)
                await process_document(UUID(payload["document_id"]))


if __name__ == "__main__":
    asyncio.run(main())
