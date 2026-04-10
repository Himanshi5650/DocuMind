from celery import Celery
from kombu import Queue
from app.core.config import get_settings

settings = get_settings()

# ── Celery App ────────────────────────────────────────────────────────────────
# broker: where tasks are SENT to (Redis queue)
# backend: where task RESULTS are stored (so we can check status)
celery_app = Celery(
    "documind",
    broker=settings.REDIS_URL,
    backend=settings.REDIS_URL,
    include=["app.workers.tasks"],   # where to find task definitions
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="Asia/Kolkata",
    enable_utc=True,
    broker_connection_retry_on_startup=True,
    worker_send_task_events=True,
    task_send_sent_event=True,
    task_default_queue=settings.CELERY_QUEUE,
    task_default_exchange=settings.CELERY_QUEUE,
    task_default_routing_key=settings.CELERY_QUEUE,
    task_queues=(
        Queue(settings.CELERY_QUEUE),
    ),
    # Retry failed tasks up to 3 times with exponential backoff
    task_acks_late=True,             # acknowledge AFTER task completes (safer)
    task_reject_on_worker_lost=True, # re-queue if worker crashes mid-task
)