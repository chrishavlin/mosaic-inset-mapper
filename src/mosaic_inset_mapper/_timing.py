from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def timed(logger: logging.Logger, stage: str, **fields: object) -> Iterator[None]:
    """Log the wall-clock time of the block at INFO when it exits."""
    start = time.perf_counter()
    try:
        yield
    finally:
        seconds = time.perf_counter() - start
        if logger.isEnabledFor(logging.INFO):
            text = "".join(f" {key}={value}" for key, value in fields.items())
            logger.info(
                "timing stage=%s seconds=%.3f%s",
                stage,
                seconds,
                text,
                extra={"stage": stage, "seconds": seconds, **fields},
            )
