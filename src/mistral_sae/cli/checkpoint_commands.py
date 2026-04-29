"""
@author Concordance / RÃ©my SIAHAAN
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import torch
import typer
from rich.panel import Panel
from rich.table import Table

from mistral_sae.cli._common import configure_cli_logging, console
from mistral_sae.common import ENV_HF_SAE_REPO, SAEArtifact, discover_sae_artifacts, get_env_str, parse_dtype, \
    resolve_config_path
from mistral_sae.config import CONFIG, load_toml
from mistral_sae.sae import SAE, infer_sae_dimensions_from_checkpoint, load_sae_checkpoint, load_sae_checkpoint_payload

checkpoint_app = typer.Typer(
        no_args_is_help=True,
        help="List, clean, delete, download, and upload SAE artifacts.",
        )


def _artifact_rows(artifacts: list[SAEArtifact], *, root: Path) -> list[dict]:
    rows: list[dict] = []
    for idx, artifact in enumerate(artifacts):
        rows.append(
                {
                    "index"  : idx,
                    "name"   : artifact.display_relative_to(root),
                    "kind"   : artifact.kind_label,
                    "size_mb": f"{artifact.size_bytes / (1024 * 1024):.2f}",
                    "mtime"  : datetime.fromtimestamp(artifact.mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "path"   : artifact.path,
                    }
                )
    return rows


def _render_checkpoint_table(rows: list[dict]) -> None:
    table = Table(title="SAE checkpoints")
    table.add_column("Index", justify="right")
    table.add_column("Name")
    table.add_column("Type")
    table.add_column("Size (MB)", justify="right")
    table.add_column("Modified")
    for row in rows:
        table.add_row(
                str(row["index"]),
                row["name"],
                row["kind"],
                row["size_mb"],
                row["mtime"],
                )
    console.print(table)


def _clean_payload(payload: dict) -> dict:
    if "weights" not in payload:
        raise ValueError("Checkpoint does not contain 'weights'.")
    return {
        "version"    : int(payload.get("version", 1)),
        "step"       : int(payload.get("step", 0)),
        "tokens_seen": int(payload.get("tokens_seen", 0)),
        "weights"    : payload["weights"],
        }


def _select_checkpoint_interactive(artifacts: list[SAEArtifact], prompt: str, *, root: Path) -> SAEArtifact:
    rows = _artifact_rows(artifacts, root=root)
    _render_checkpoint_table(rows)
    choice = typer.prompt(prompt, default="0")
    idx = int(choice.strip())
    if idx < 0 or idx >= len(artifacts):
        raise typer.BadParameter("Invalid checkpoint index.")
    return artifacts[idx]


def _checkpoint_dir() -> Path:
    load_toml(resolve_config_path())
    return Path(CONFIG.sae.checkpoint_directory)


def _repo_id_default() -> str:
    return str(get_env_str(ENV_HF_SAE_REPO))


def _artifact_path_to_sae_source(path: Path) -> Path:
    if path.is_dir():
        return path
    if path.suffix == ".safetensors":
        return path.parent
    return path


def _build_sae_from_checkpoint(checkpoint_path: Path) -> SAE:
    latent_dim, d_in = infer_sae_dimensions_from_checkpoint(checkpoint_path, map_location="cpu")
    sae = SAE(
            dimension=d_in,
            latent_dimension=latent_dim,
            encoder_type=CONFIG.sae.encoder_type,
            encoder_implementation=CONFIG.sae.encoder_implementation,
            decoder_implementation=CONFIG.sae.decoder_implementation,
            topk=CONFIG.sae.topk,
            topk_aux=CONFIG.sae.topk_aux,
            topk_apply_relu=CONFIG.sae.topk_apply_relu,
            tied_init=CONFIG.sae.tied_init,
            device="cpu",
            dtype=parse_dtype(CONFIG.mixed_precision.master_weights_dtype),
            )
    sae.eval()
    load_sae_checkpoint(
            checkpoint_path,
            sae=sae,
            optimizer=None,
            load_optimizer_state=False,
            strict_shapes=True,
            map_location="cpu",
            )
    return sae


@checkpoint_app.command("list", help="Show SAE artifacts in the checkpoint directory (config).")
def checkpoint_list() -> None:
    configure_cli_logging()
    directory = _checkpoint_dir()
    artifacts = discover_sae_artifacts(directory)
    if not artifacts:
        console.print(Panel.fit(f"No checkpoint found in: {directory}", border_style="yellow"))
        return
    _render_checkpoint_table(_artifact_rows(artifacts, root=directory))


@checkpoint_app.command("delete", help="Delete one or more SAE artifacts from the checkpoint directory (config).")
def checkpoint_delete() -> None:
    configure_cli_logging()
    directory = _checkpoint_dir()
    artifacts = discover_sae_artifacts(directory)
    if not artifacts:
        console.print(Panel.fit(f"No checkpoint found in: {directory}", border_style="yellow"))
        return
    rows = _artifact_rows(artifacts, root=directory)
    _render_checkpoint_table(rows)
    raw = typer.prompt("Checkpoint indexes to delete (comma-separated, for example: 0,2)")
    indexes: set[int] = set()
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        idx = int(token)
        if idx < 0 or idx >= len(artifacts):
            raise typer.BadParameter(f"Invalid index: {idx}")
        indexes.add(idx)
    if not indexes:
        console.print("[yellow]No checkpoint selected.[/yellow]")
        return
    selected = [artifacts[idx] for idx in sorted(indexes)]
    if not typer.confirm(f"Delete {len(selected)} checkpoint(s)?", default=False):
        console.print("[yellow]Canceled.[/yellow]")
        return
    for artifact in selected:
        if artifact.path.is_dir():
            shutil.rmtree(artifact.path, ignore_errors=True)
        else:
            artifact.path.unlink(missing_ok=True)
    console.print(Panel.fit(f"Deleted {len(selected)} checkpoint(s).", border_style="green"))


@checkpoint_app.command("clean", help="Create a clean checkpoint file (weights + metadata only).")
def checkpoint_clean(
        input_path: Path | None = typer.Option(
                None,
                "--input",
                "-i",
                help="Path to the input checkpoint file. If omitted, select interactively.",
                ),
        output_path: Path | None = typer.Option(
                None,
                "--output",
                "-o",
                help="Path to the output clean checkpoint file. Defaults to '<input>_clean.pt'.",
                ),
        ) -> None:
    configure_cli_logging()
    if input_path is None:
        directory = _checkpoint_dir()
        artifacts = discover_sae_artifacts(directory)
        if not artifacts:
            console.print(Panel.fit(f"No checkpoint found in: {directory}", border_style="yellow"))
            raise typer.Exit(code=1)
        input_path = _select_checkpoint_interactive(artifacts, "Select checkpoint index to clean", root=directory).path
    _, payload = load_sae_checkpoint_payload(input_path, map_location="cpu")
    cleaned = _clean_payload(payload)

    if output_path is None:
        stem = input_path.stem if input_path.is_file() else input_path.name
        output_path = input_path.parent / f"{stem}_clean.pt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cleaned, output_path)
    console.print(Panel.fit(f"Clean checkpoint written to:\n{output_path}", border_style="green"))


@checkpoint_app.command("download", help="Download SAE model artifacts from a Hugging Face repository.")
def checkpoint_download(
        repo_id: str | None = typer.Option(
                None,
                "--repo-id",
                help="Hugging Face model repository ID. Defaults to MSAE_HF_SAE_REPO.",
                ),
        output_dir: Path | None = typer.Option(
                None,
                "--output-dir",
                help="Directory where SAE model artifacts are saved.",
                ),
        ) -> None:
    configure_cli_logging()
    load_toml(resolve_config_path())
    resolved_repo = repo_id or _repo_id_default()
    resolved_root = output_dir or Path(CONFIG.sae.checkpoint_directory)
    resolved_root.mkdir(parents=True, exist_ok=True)
    repo_name = resolved_repo.split("/")[-1]
    target_dir = resolved_root / repo_name
    if target_dir.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target_dir = resolved_root / f"{repo_name}_{stamp}"
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        sae = SAE.from_pretrained(resolved_repo)
        sae.save_pretrained(str(target_dir))
    except Exception as exc:  # noqa: BLE001
        message = str(exc)
        if "401" in message or "Unauthorized" in message:
            console.print(
                    Panel.fit(
                            "Authentication failed. Please login with `hf auth login` or set HF_TOKEN.",
                            border_style="red",
                            )
                    )
        else:
            console.print(Panel.fit(f"Download failed: {exc}", border_style="red"))
        raise typer.Exit(code=1) from exc
    console.print(
            Panel.fit(
                    "Downloaded SAE model artifacts to:\n"
                    f"{target_dir}\n"
                    "Only SAE model format is used (safetensors + config).",
                    border_style="green",
                    )
            )


@checkpoint_app.command("upload", help="Upload SAE weights to a Hugging Face model repository.")
def checkpoint_upload(
        repo_id: str | None = typer.Option(
                None,
                "--repo-id",
                help="Hugging Face model repository ID. If omitted, you will be prompted.",
                ),
        input_path: Path | None = typer.Option(
                None,
                "--input",
                "-i",
                help="Path to a local SAE artifact (.pt, SAE directory, or model.safetensors).",
                ),
        ) -> None:
    configure_cli_logging()
    load_toml(resolve_config_path())
    if input_path is None:
        directory = _checkpoint_dir()
        artifacts = discover_sae_artifacts(directory)
        if not artifacts:
            console.print(Panel.fit(f"No checkpoint found in: {directory}", border_style="yellow"))
            raise typer.Exit(code=1)
        input_path = _select_checkpoint_interactive(artifacts, "Select checkpoint index to upload", root=directory).path
    resolved_repo = repo_id or typer.prompt("Hugging Face model repository ID")
    if not input_path.exists():
        raise typer.BadParameter(f"Input checkpoint not found: {input_path}")
    try:
        if input_path.suffix == ".pt":
            sae = _build_sae_from_checkpoint(input_path)
        else:
            sae = SAE.from_pretrained(str(_artifact_path_to_sae_source(input_path)))
        sae.push_to_hub(
                resolved_repo,
                commit_message=f"Upload SAE from checkpoint {input_path.name}",
                )
    except Exception as exc:  # noqa: BLE001
        message = str(exc)
        if "401" in message or "Unauthorized" in message:
            console.print(
                    Panel.fit(
                            "Authentication failed. Please login with `hf auth login` or set HF_TOKEN.",
                            border_style="red",
                            )
                    )
        else:
            console.print(Panel.fit(f"Upload failed: {exc}", border_style="red"))
        raise typer.Exit(code=1) from exc
    console.print(
            Panel.fit(
                    f"Uploaded SAE model to Hugging Face repository:\n{resolved_repo}\n"
                    "Artifacts are pushed in Hugging Face model format (including safetensors).",
                    border_style="green",
                    )
            )


def register_checkpoint_command(app: typer.Typer) -> None:
    app.add_typer(checkpoint_app, name="checkpoint")
