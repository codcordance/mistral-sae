"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

import os
from pathlib import Path

from rich.console import Console

from mistral_sae.common import ENV_CONFIG_ENABLE_LOGGING, ENV_CONFIG_PATH, get_env_str, resolve_config_path

console = Console()


def resolved_config_path(path: Path | None = None) -> Path:
    if path is not None:
        return resolve_config_path(path)
    return resolve_config_path(None)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_repo_config_path() -> Path:
    return repo_root() / "msae-config.toml"


def set_default_config_env_if_missing() -> None:
    if get_env_str(ENV_CONFIG_PATH) is None:
        os.environ[ENV_CONFIG_PATH.name] = str(default_repo_config_path())


def configure_cli_logging(*, quiet_config_logging: bool = True) -> None:
    if quiet_config_logging:
        os.environ[ENV_CONFIG_ENABLE_LOGGING.name] = "false"
