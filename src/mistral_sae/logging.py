"""
@author Concordance / Remy SIAHAAN

Provides a singleton logger instance with a fixed prefix and read-only protection
to ensure consistent log formatting across the library.
"""

import logging
import shutil
import sys
from types import ModuleType

from rich.console import Console
from rich.highlighter import RegexHighlighter
from rich.logging import RichHandler
from rich.theme import Theme
from typing_extensions import Any

from mistral_sae.common import ImmutableAttributeError

_MSAE_THEME = Theme(
        {
            "msae.prefix"      : "bold cyan",
            "msae.level"       : "bold",
            "msae.metric_key"  : "bold bright_blue",
            "msae.metric_value": "bold bright_green",
            "msae.metric_sep"  : "bright_black",
            }
        )
_MSAE_CONSOLE_WIDTH = max(120, int(shutil.get_terminal_size(fallback=(120, 30)).columns))


class _MSAEHighlighter(RegexHighlighter):
    base_style = "msae."
    highlights = [
        r"(?P<prefix>\bMistralSAE\b)",
        r"(?P<level>\b(?:DEBUG|INFO|WARNING|ERROR|CRITICAL)\b)",
        r"(?P<metric_key>\b[a-zA-Z_][\w/]*)(?P<metric_sep>=)(?P<metric_value>[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?%?)",
        ]


class _MSAEPrefixFilter(logging.Filter):
    def __init__(self, prefix: str):
        super().__init__()
        self._prefix = prefix

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "msae_prefix"):
            record.msae_prefix = self._prefix
        return True


class MSAELogger:
    def __init__(self, name: str = "mistral_sae", prefix: str = "MistralSAE"):
        self._logger = logging.getLogger(name)
        self._prefix = prefix

        if not self._logger.handlers:
            console = Console(
                    file=sys.stdout,
                    soft_wrap=True,
                    width=_MSAE_CONSOLE_WIDTH,
                    theme=_MSAE_THEME,
                    )
            handler = RichHandler(
                    console=console,
                    show_time=False,
                    show_level=False,
                    show_path=False,
                    rich_tracebacks=True,
                    markup=False,
                    highlighter=_MSAEHighlighter(),
                    keywords=[],
                    )
            format_str = "%(msae_prefix)s %(asctime)s %(levelname)s> %(message)s"
            date_format = "%H:%M:%S"

            formatter = logging.Formatter(format_str, datefmt=date_format)
            handler.setFormatter(formatter)
            handler.addFilter(_MSAEPrefixFilter(prefix))

            self._logger.addHandler(handler)
            self._logger.setLevel(logging.INFO)
            self._logger.propagate = False

        self._initialized = True

    def info(self, msg: str, *args, **kwargs):
        self._logger.info(msg, *args, **kwargs)

    def warning(self, msg: str, *args, **kwargs):
        self._logger.warning(msg, *args, **kwargs)

    def error(self, msg: str, *args, **kwargs):
        self._logger.error(msg, *args, **kwargs)

    def debug(self, msg: str, *args, **kwargs):
        self._logger.debug(msg, *args, **kwargs)

    def exception(self, msg: str, *args, **kwargs):
        self._logger.exception(msg, *args, **kwargs)

    def rebind_stdout(self) -> None:
        for handler in self._logger.handlers:
            if isinstance(handler, RichHandler):
                old_console = handler.console
                handler.console = Console(
                        file=sys.stdout,
                        soft_wrap=True,
                        width=_MSAE_CONSOLE_WIDTH,
                        theme=_MSAE_THEME,
                        )
                continue
            if isinstance(handler, logging.StreamHandler):
                try:
                    handler.setStream(sys.stdout)
                except Exception:  # noqa: BLE001
                    continue

    def __setattr__(self, name: str, value: Any):
        if getattr(self, "_initialized", False):
            raise ImmutableAttributeError(name)
        super().__setattr__(name, value)


logger = MSAELogger()


class _LoggingSubModule(ModuleType):
    def __setattr__(self, name, value):
        if name == "logger":
            raise ImmutableAttributeError(name)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _LoggingSubModule

__all__ = ["logger", "MSAELogger"]
