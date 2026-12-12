import asyncio
import json
from uuid import UUID

import aio_pika
import structlog

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.modules.documents import process_document
from app.modules.job_queue import QUEUE_NAME

logger = structlog.get_logger(__name__)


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
                document_id = UUID(payload["document_id"])
                logger.info("document_queue_message_received", document_id=str(document_id),
                            redelivered=message.redelivered)
                await process_document(document_id)
                logger.info("document_queue_message_processed", document_id=str(document_id))


if __name__ == "__main__":
    asyncio.run(main())
