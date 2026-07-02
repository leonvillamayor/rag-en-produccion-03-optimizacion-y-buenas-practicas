import logging, uuid, time
from contextlib import contextmanager

logger = logging.getLogger("rag")

@contextmanager
def trace(stage: str, query: str, **meta):
    span_id = str(uuid.uuid4())
    t0 = time.perf_counter()
    logger.info("span.start", extra={
        "trace_id": meta.get("trace_id"),
        "span_id": span_id,
        "stage": stage,
        "query": query,
        **meta,
    })
    try:
        yield span_id
    finally:
        logger.info("span.end", extra={
            "trace_id": meta.get("trace_id"),
            "span_id": span_id,
            "stage": stage,
            "latency_ms": (time.perf_counter() - t0) * 1000,
        })