"""
@author Concordance / Rémy SIAHAAN
"""

from __future__ import annotations

from contextlib import AbstractContextManager

import typer
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TaskID, TaskProgressColumn, TextColumn, TimeElapsedColumn

from mistral_sae.cli._common import configure_cli_logging, console
from mistral_sae.common import resolve_config_path
from mistral_sae.config import CONFIG, load_toml


class _RichTrainReporter(AbstractContextManager):
    def __init__(self) -> None:
        self._progress = Progress(
                TextColumn("[bold cyan]SAE Training[/bold cyan]"),
                BarColumn(bar_width=None),
                TaskProgressColumn(),
                TimeElapsedColumn(),
                console=console,
                refresh_per_second=2,
                transient=False,
                redirect_stdout=False,
                redirect_stderr=False,
                )
        self._task_id: TaskID | None = None
        self._update_every = 1
        self._last_step = -1
        self._resume_step = 0

    def __enter__(self) -> _RichTrainReporter:
        self._progress.start()
        return self

    def __exit__(self, exc_type, exc, exc_tb) -> None:
        self._progress.stop()

    def on_loaded(self, *, step: int = 0, **_kwargs) -> None:  # noqa: ANN003
        self._resume_step = max(0, int(step))

    def on_train_start(self, *, step: int, num_steps: int) -> None:
        resumed_step = max(int(step), int(self._resume_step))
        total = max(1, int(num_steps), resumed_step)
        completed = min(max(0, resumed_step), total)
        self._update_every = max(1, int(CONFIG.sae.log_every))
        self._task_id = self._progress.add_task("train", total=total, completed=completed)
        self._last_step = completed

    def on_step(self, *, step: int, metrics) -> None:  # noqa: ANN001
        if self._task_id is None:
            return
        completed = int(step) + 1
        should_refresh = (completed - self._last_step) >= self._update_every
        if not should_refresh and completed < int(self._progress.tasks[self._task_id].total):
            return
        self._progress.update(self._task_id, completed=completed)
        self._last_step = completed

    def on_train_end(self, *, step: int) -> None:
        if self._task_id is None:
            return
        self._progress.update(self._task_id, completed=int(step))


def register_train_command(app: typer.Typer) -> None:
    @app.command("train", help="Run SAE training with the current configuration.")
    def train_cmd() -> None:
        configure_cli_logging()
        load_toml(resolve_config_path())
        console.print(
                Panel.fit(
                        f"Starting training with model={CONFIG.llm.model_id}, layer={CONFIG.llm.sae_layer}",
                        border_style="cyan",
                        )
                )
        from mistral_sae.train import run_training

        with _RichTrainReporter() as reporter:
            run_training(reporter=reporter)
