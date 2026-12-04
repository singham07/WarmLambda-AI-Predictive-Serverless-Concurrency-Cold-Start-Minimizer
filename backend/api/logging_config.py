"""
api.logging_config
==================
Structured console logging configuration for WarmLambda AI deployments.
"""

from __future__ import annotations

import logging
import os
import sys


LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def configure_logging(level_name: str | None = None) -> logging.Logger:
    """Configure stdout logging for the FastAPI service and simulator.

    Respects the ``LOG_LEVEL`` environment variable (default: ``INFO``) and
    falls back cleanly to ``INFO`` if an unrecognized level name is given.
    """
    raw_level = (level_name or os.getenv("LOG_LEVEL", "INFO")).strip().upper()
    resolved_level = getattr(logging, raw_level, None)
    invalid_level = not isinstance(resolved_level, int)
    if invalid_level:
        resolved_level = logging.INFO

    root_logger = logging.getLogger()
    root_logger.setLevel(resolved_level)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(resolved_level)
    handler.setFormatter(logging.Formatter(LOG_FORMAT))

    # Replace existing root handlers so logs appear once on container stdout.
    root_logger.handlers.clear()
    root_logger.addHandler(handler)

    for logger_name in ("uvicorn", "uvicorn.error", "fastapi"):
        pkg_logger = logging.getLogger(logger_name)
        pkg_logger.setLevel(resolved_level)

    app_logger = logging.getLogger("warmlambda")
    app_logger.setLevel(resolved_level)

    if invalid_level:
        app_logger.warning(
            "Invalid LOG_LEVEL=%r; defaulting to INFO.",
            raw_level,
        )

    return app_logger
