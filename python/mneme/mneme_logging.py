import logging
from typing import Union

_LEVELS = {
    "critical": logging.CRITICAL,
    "warn": logging.WARNING,  # accept 'warn' per your spec
    "info": logging.INFO,
    "debug": logging.DEBUG,
}


# Library logger: silent until a process configures it
logger = logging.getLogger("mneme.replay")
logger.addHandler(logging.NullHandler())  # avoids "No handler" warnings
logger.propagate = False  # don't bubble up to root logger


def configure_replay_logging(level_name: Union[str, None]) -> None:
    """Log errors to stderr, or every message at ``level_name`` when -v is provided."""
    # Avoid double-adding if called twice
    if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
        h = logging.StreamHandler()  # stderr by default
        h.setFormatter(logging.Formatter("[mneme:%(levelname).1s] %(message)s"))
        logger.addHandler(h)

    logger.setLevel(_LEVELS[level_name.lower()] if level_name else logging.ERROR)
