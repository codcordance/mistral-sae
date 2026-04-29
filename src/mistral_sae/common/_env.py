"""
@author Concordance / Rémy SIAHAAN
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from typing_extensions import Any


@dataclass(frozen=True)
class EnvVar:
    name: str
    default: Any = None


# Config
ENV_CONFIG_PATH = EnvVar("MSAE_CONFIG_PATH", None)
ENV_CONFIG_ENABLE_LOGGING = EnvVar("MSAE_ENABLE_CONFIG_LOGGING", True)
ENV_CONFIG_CREATE_IF_MISSING = EnvVar("MSAE_CREATE_CONFIG_IF_MISSING", False)

# Checkpoints/HuggingFace
ENV_HF_SAE_REPO = EnvVar(
        "MSAE_HF_SAE_REPO",
        "Codcordance/Mistral-Small-3.2-24B-Instruct-2506-SAE-tied",
        )

PROJECT_ENV_VARS: tuple[EnvVar, ...] = (
    ENV_CONFIG_PATH,
    ENV_CONFIG_ENABLE_LOGGING,
    ENV_CONFIG_CREATE_IF_MISSING,
    ENV_HF_SAE_REPO,
    )


def _resolve_default(var: EnvVar, fallback: Any = None) -> Any:
    value = var.default if fallback is None else fallback
    if callable(value):
        return value()
    return value


def _resolve_name(var: EnvVar | str) -> str:
    return var.name if isinstance(var, EnvVar) else str(var)


def get_env_raw(var: EnvVar | str) -> str | None:
    return os.getenv(_resolve_name(var))


def get_env_str(var: EnvVar | str, *, default: str | None = None) -> str | None:
    if isinstance(var, EnvVar):
        resolved_default = _resolve_default(var, default)
    else:
        resolved_default = default
    raw = os.getenv(_resolve_name(var))
    if raw is None:
        return None if resolved_default is None else str(resolved_default)
    return raw


def get_env_bool(var: EnvVar | str, *, default: bool = False) -> bool:
    if isinstance(var, EnvVar):
        resolved_default = bool(_resolve_default(var, default))
    else:
        resolved_default = bool(default)
    raw = os.getenv(_resolve_name(var))
    if raw is None:
        return resolved_default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def get_env_int(var: EnvVar | str, *, default: int = 0) -> int:
    if isinstance(var, EnvVar):
        resolved_default = int(_resolve_default(var, default))
    else:
        resolved_default = int(default)
    raw = os.getenv(_resolve_name(var))
    if raw is None:
        return resolved_default
    return int(raw.strip())


def get_env_float(var: EnvVar | str, *, default: float = 0.0) -> float:
    if isinstance(var, EnvVar):
        resolved_default = float(_resolve_default(var, default))
    else:
        resolved_default = float(default)
    raw = os.getenv(_resolve_name(var))
    if raw is None:
        return resolved_default
    return float(raw.strip())


def env_defaults() -> dict[str, Any]:
    return {var.name: _resolve_default(var) for var in PROJECT_ENV_VARS}


def resolve_config_path(explicit_path: str | Path | None = None) -> Path:
    if explicit_path is not None:
        return Path(explicit_path)
    env_path = get_env_str(ENV_CONFIG_PATH)
    if env_path:
        return Path(env_path)
    return Path.cwd() / "msae-config.toml"
