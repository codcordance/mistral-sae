"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

from typing_extensions import Any, Callable

from mistral_sae.common import Device
from mistral_sae.coverage._benchmarking import (
    DEFAULT_BENCH_CLEANUP_MEMORY,
    log_runtime_memory_state,
    prepare_runtime_for_model_load,
    release_runtime_memory,
    )
from mistral_sae.logging import logger

TableFormatter = Callable[[Any], str]


def log_workload_start(title: str, /, **fields: Any) -> None:
    payload = ", ".join(f"{name}={value}" for name, value in fields.items())
    logger.info("%s: %s", title, payload)


def prepare_workload_runtime(
        device: Device | str,
        *,
        label: str | None = None,
        cleanup_memory: bool = DEFAULT_BENCH_CLEANUP_MEMORY,
        ) -> dict[str, float]:
    return prepare_runtime_for_model_load(
            device,
            label=label or "Memory before load",
            pause_seconds=0.0,
            cleanup_memory=cleanup_memory,
            )


def release_workload_runtime(
        device: Device | str,
        *,
        label: str | None = None,
        cleanup_memory: bool = DEFAULT_BENCH_CLEANUP_MEMORY,
        ) -> dict[str, float]:
    state = release_runtime_memory(device, cleanup_memory=cleanup_memory)
    log_runtime_memory_state(device, label or "Memory after cleanup")
    return state


def log_table(title: str, *, columns: list[dict[str, Any]], rows: list[dict[str, Any]]) -> None:
    header = " | ".join(
            f"{column['label']:{column.get('align', '<')}{column['width']}}" for column in columns
            )
    divider = "-+-".join("-" * column["width"] for column in columns)
    rendered_rows: list[str] = []
    for row in rows:
        parts = []
        for column in columns:
            formatter: TableFormatter = column.get("formatter", str)
            value = formatter(row[column["key"]])
            parts.append(f"{value:{column.get('align', '<')}{column['width']}}")
        rendered_rows.append(" | ".join(parts))
    logger.info("%s:\n%s", title, "\n".join([header, divider, *rendered_rows]))
