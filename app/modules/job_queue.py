import json
from uuid import UUID

import aio_pika

from app.core.config import get_settings

QUEUE_NAME = "document-processing"


async def enqueue_document(document_id: UUID) -> None:
    url = get_settings().rabbitmq_url
    if not url:
        raise RuntimeError("RabbitMQ is not configured")
    connection = await aio_pika.connect_robust(url)
    try:
        channel = await connection.channel()
        await channel.declare_queue(QUEUE_NAME, durable=True)
        await channel.default_exchange.publish(
            aio_pika.Message(body=json.dumps({"document_id": str(document_id)}).encode(),
                              delivery_mode=aio_pika.DeliveryMode.PERSISTENT),
            routing_key=QUEUE_NAME,
        )
    finally:
        await connection.close()
