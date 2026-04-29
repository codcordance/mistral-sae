"""
@author Concordance / Rémy SIAHAAN
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import typer
import uvicorn
from rich.panel import Panel
from rich.table import Table

from mistral_sae.cli._common import configure_cli_logging, console
from mistral_sae.common import SAEArtifact, discover_sae_artifacts, resolve_config_path
from mistral_sae.config import CONFIG, load_toml


def _render_artifact_table(artifacts: list[SAEArtifact], *, root: Path) -> None:
    table = Table(title="Available SAE artifacts")
    table.add_column("Index", justify="right")
    table.add_column("Name")
    table.add_column("Type")
    table.add_column("Modified")
    for idx, artifact in enumerate(artifacts):
        table.add_row(
                str(idx),
                artifact.display_relative_to(root),
                artifact.kind_label,
                datetime.fromtimestamp(artifact.mtime).strftime("%Y-%m-%d %H:%M:%S"),
                )
    console.print(table)


def _choose_latest_artifact() -> Path:
    root = Path(CONFIG.sae.checkpoint_directory)
    artifacts = discover_sae_artifacts(root)
    if not artifacts:
        console.print(
                Panel.fit(
                        f"No checkpoint found in {root}.\n"
                        "Add a .pt checkpoint or an SAE model directory (model.safetensors + config.json).",
                        border_style="red",
                        )
                )
        raise typer.Exit(code=1)
    return artifacts[0].path


def _choose_artifact_interactive() -> Path:
    root = Path(CONFIG.sae.checkpoint_directory)
    artifacts = discover_sae_artifacts(root)
    if not artifacts:
        console.print(
                Panel.fit(
                        f"No checkpoint found in {root}.\n"
                        "Add a .pt checkpoint or an SAE model directory (model.safetensors + config.json).",
                        border_style="red",
                        )
                )
        raise typer.Exit(code=1)
    _render_artifact_table(artifacts, root=root)
    choice = int(typer.prompt("Select artifact index", default="0"))
    if choice < 0 or choice >= len(artifacts):
        raise typer.BadParameter("Invalid checkpoint index.")
    return artifacts[choice].path


def register_app_command(app: typer.Typer) -> None:
    @app.command("app", help="Start the steering web app (FastAPI + Uvicorn).")
    def app_cmd(
            mockup: bool = typer.Option(
                    False,
                    "--mockup",
                    help="Run UI with mocked streaming responses (no model or SAE checkpoint loading).",
                    ),
            checkpoint: Path | None = typer.Option(
                    None,
                    "--checkpoint",
                    "-c",
                    help="Path to an SAE source (.pt, SAE directory, or model.safetensors).",
                    ),
            select_checkpoint: bool = typer.Option(
                    False,
                    "--select-checkpoint",
                    help="Interactively select checkpoint instead of using latest by modified time.",
                    ),
            ) -> None:
        configure_cli_logging()
        load_toml(resolve_config_path())
        if mockup:
            checkpoint_path = None
            checkpoint_selection = "not required"
        elif checkpoint is not None:
            if not checkpoint.exists():
                raise typer.BadParameter(f"Checkpoint path not found: {checkpoint}")
            checkpoint_path = checkpoint
            checkpoint_selection = "explicit --checkpoint"
        elif select_checkpoint:
            checkpoint_path = _choose_artifact_interactive()
            checkpoint_selection = "interactive --select-checkpoint"
        else:
            checkpoint_path = _choose_latest_artifact()
            checkpoint_selection = "latest artifact by modified time"
        runtime_label = "mockup" if mockup else "real"
        checkpoint_label = "not required (mockup mode)" if checkpoint_path is None else str(checkpoint_path)
        console.print(
                Panel.fit(
                        f"Starting app server\n"
                        f"mode={runtime_label}\n"
                        f"model={CONFIG.llm.model_id}\n"
                        f"layer={CONFIG.llm.sae_layer}, default_feature={CONFIG.app.default_feature_id}\n"
                        f"checkpoint={checkpoint_label}\n"
                        f"selection={checkpoint_selection}\n"
                        f"host={CONFIG.app.host}, port={CONFIG.app.port}\n"
                        f"runtime loading: lazy (first websocket request)",
                        border_style="cyan",
                        )
                )
        from mistral_sae.webapp import create_app

        app_instance = create_app(checkpoint_path=checkpoint_path, mockup=mockup)
        uvicorn.run(app_instance, host=CONFIG.app.host, port=CONFIG.app.port, log_level="info")
