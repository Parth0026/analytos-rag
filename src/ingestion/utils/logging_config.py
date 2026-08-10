"""Central logging setup so every module logs consistently."""

from __future__ import annotations

import logging
import sys


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """
    Return a configured logger.

    Idempotent: calling this repeatedly for the same name will not attach
    duplicate handlers (important since parsers/pipeline construct loggers
    per-instance).

    Args:
        name: Usually ``__name__`` of the calling module.
        level: Standard logging level name, e.g. "INFO", "DEBUG".

    Returns:
        A configured ``logging.Logger``.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger
