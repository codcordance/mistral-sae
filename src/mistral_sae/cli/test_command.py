"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import typer
from rich.panel import Panel

from mistral_sae.cli._common import configure_cli_logging, console, repo_root
from mistral_sae.common import ENV_CONFIG_PATH, resolve_config_path
from mistral_sae.config import MSAEConfig, dump_toml, load_toml


def run_tests_command(
        pattern: str = "test_*.py",
        verbosity: int = 2,
        failfast: bool = False,
        force_config: bool = False,
        ) -> int:
    root = repo_root()
    env = os.environ.copy()
    resolved_cfg_path = resolve_config_path(env.get(ENV_CONFIG_PATH.name))
    env.setdefault(ENV_CONFIG_PATH.name, str(resolved_cfg_path))
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    temp_cfg_file: Path | None = None
    if force_config:
        base_path = resolve_config_path(env.get(ENV_CONFIG_PATH.name))
        base_cfg = load_toml(base_path, apply=False) if base_path.exists() else MSAEConfig()
        cfg_data = base_cfg.model_dump()
        cfg_data.setdefault("coverage", {})
        cfg_data["coverage"]["force_config"] = True
        forced_cfg = MSAEConfig.model_validate(cfg_data)
        with tempfile.NamedTemporaryFile(suffix=".toml", delete=False) as tmp:
            temp_cfg_file = Path(tmp.name)
        dump_toml(path=temp_cfg_file, cfg=forced_cfg)
        env[ENV_CONFIG_PATH.name] = str(temp_cfg_file)

    command = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        "test",
        "-p",
        pattern,
        "-t",
        str(root),
        ]
    if verbosity >= 2:
        command.append("-v")
    if failfast:
        command.append("-f")

    console.print(
            Panel.fit(
                    f"Running tests from {root}\npattern={pattern}, verbosity={verbosity}, "
                    f"failfast={failfast}, force_config={force_config}\n"
                    f"config_path={env.get(ENV_CONFIG_PATH.name)}",
                    border_style="cyan",
                    )
            )
    try:
        completed = subprocess.run(command, cwd=str(root), env=env, check=False)
        return int(completed.returncode)
    finally:
        if temp_cfg_file is not None:
            temp_cfg_file.unlink(missing_ok=True)


def register_test_command(app: typer.Typer) -> None:
    @app.command("test", help="Run unittest discovery (unit + integration by default).")
    def test_cmd(
            pattern: str = typer.Option(
                    "test_*.py",
                    "--pattern",
                    help="unittest discovery pattern (for example: test_*.py).",
                    ),
            verbosity: int = typer.Option(
                    2,
                    "--verbosity",
                    help="unittest verbosity level (1 or 2).",
                    ),
            failfast: bool = typer.Option(False, "--failfast", help="Stop at first failure."),
            force_config: bool = typer.Option(
                    False,
                    "--force-config",
                    help="Force coverage workloads to use config values only (ignore test overrides).",
                    ),
            ) -> None:
        configure_cli_logging()
        code = run_tests_command(
                pattern=pattern,
                verbosity=verbosity,
                failfast=failfast,
                force_config=force_config,
                )
        raise typer.Exit(code=code)
