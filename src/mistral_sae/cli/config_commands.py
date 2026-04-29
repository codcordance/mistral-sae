"""
@author Concordance / RÃ©my SIAHAAN
"""

from __future__ import annotations

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:
    import tomli as tomllib  # Python 3.10
from pathlib import Path

import typer
import tomli_w
from rich.panel import Panel
from rich.syntax import Syntax

from mistral_sae.cli._common import configure_cli_logging, console, resolved_config_path
from mistral_sae.config import MSAEConfig, dump_toml

config_app = typer.Typer(
        no_args_is_help=True,
        help="View and create MistralSAE TOML configuration files.",
        )


@config_app.command("view", help="Show the resolved configuration path and configuration content.")
def config_view(
        section: str | None = typer.Option(
                None,
                "--section",
                "-s",
                help="Top-level TOML section to show (for example: llm).",
                ),
        path: Path | None = typer.Option(
                None,
                "--path",
                "-p",
                help="Path to the configuration file. Defaults to MSAE_CONFIG_PATH or ./msae-config.toml.",
                ),
        ) -> None:
    configure_cli_logging()
    target = resolved_config_path(path)
    console.print(f"[bold]Config path:[/bold] {target}")
    if not target.exists():
        console.print(Panel.fit("Configuration file not found.", border_style="yellow"))
        return

    raw = target.read_text(encoding="utf-8")
    if section is None:
        console.print(Syntax(raw, "toml", line_numbers=True))
        return

    parsed = tomllib.loads(raw)
    if section not in parsed:
        console.print(Panel.fit(f"Section [{section}] not found.", border_style="red"))
        raise typer.Exit(code=1)
    section_raw = parsed[section]
    section_toml = tomli_w.dumps({section: section_raw})
    # Keep deterministic plain text output for section mode (stable for tests and scripting).
    typer.echo(section_toml.rstrip())


@config_app.command("create", help="Create a configuration file from defaults.")
def config_create(
        path: Path | None = typer.Option(
                None,
                "--path",
                "-p",
                help="Path to the configuration file. Defaults to MSAE_CONFIG_PATH or ./msae-config.toml.",
                ),
        reset: bool = typer.Option(
                False,
                "--reset",
                help="Overwrite the file if it already exists (with confirmation).",
                ),
        ) -> None:
    configure_cli_logging()
    target = resolved_config_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and not reset:
        console.print(
                Panel.fit(
                        "Configuration file already exists. Use --reset to overwrite it.",
                        border_style="red",
                        )
                )
        raise typer.Exit(code=1)

    if target.exists() and reset:
        confirmed = typer.confirm(f"Overwrite existing config at {target}?", default=False)
        if not confirmed:
            console.print("[yellow]Canceled.[/yellow]")
            raise typer.Exit(code=1)

    dump_toml(path=target, cfg=MSAEConfig())
    console.print(Panel.fit(f"Configuration created at:\n{target}", border_style="green"))


def register_config_command(app: typer.Typer) -> None:
    app.add_typer(config_app, name="config")
