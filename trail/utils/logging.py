"""Centralised logging utilities for the TRAIL library."""

from __future__ import annotations

import logging
import sys
from typing import Optional

from rich.logging import RichHandler

_LOGGERS: dict[str, logging.Logger] = {}
_DEFAULT_LEVEL = logging.INFO


def get_logger(name: str, level: Optional[int] = None) -> logging.Logger:
    """Return a module-level logger with Rich formatting.

    All ``trail.*`` loggers share a single RichHandler attached to stderr.
    Subsequent calls with the same ``name`` return the cached logger.

    Args:
        name: Logger name, typically ``__name__`` of the calling module.
        level: Logging level. Defaults to ``INFO``.

    Returns:
        A configured :class:`logging.Logger` instance.

    Example::
        logger = get_logger(__name__)
        logger.info("Training step %d complete.", step)
    """
    if name in _LOGGERS:
        return _LOGGERS[name]

    logger = logging.getLogger(name)
    logger.setLevel(level or _DEFAULT_LEVEL)

    if not logger.handlers:
        from rich.console import Console
        handler = RichHandler(
            console=Console(stderr=True),
            rich_tracebacks=True,
            show_path=False,
            markup=True,
        )
        handler.setLevel(level or _DEFAULT_LEVEL)
        logger.addHandler(handler)
        logger.propagate = False

    _LOGGERS[name] = logger
    return logger


def set_global_level(level: int) -> None:
    """Set the logging level for all registered TRAIL loggers.

    Args:
        level: A :mod:`logging` level constant, e.g. ``logging.DEBUG``.
    """
    global _DEFAULT_LEVEL
    _DEFAULT_LEVEL = level
    for logger in _LOGGERS.values():
        logger.setLevel(level)
        for handler in logger.handlers:
            handler.setLevel(level)
