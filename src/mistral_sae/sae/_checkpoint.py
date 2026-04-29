"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from typing_extensions import Any, Mapping

from mistral_sae.logging import logger


def _clone_cpu_optional(x: torch.Tensor | None) -> torch.Tensor | None:
    if x is None:
        return None
    return x.detach().cpu().clone()


@dataclass(frozen=True)
class SAECheckpointState:
    path: str
    step: int
    tokens_seen: int
    trainer_state: dict[str, Any]
    has_optimizer_state: bool


def _is_sae_pretrained_dir(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    return (path / "model.safetensors").is_file() and (path / "config.json").is_file()


def _collect_sae_pretrained_dirs_recursive(root: Path) -> list[Path]:
    found: set[Path] = set()
    for model_file in root.rglob("model.safetensors"):
        parent = model_file.parent
        if _is_sae_pretrained_dir(parent):
            found.add(parent)
    return sorted(found, key=lambda p: (p / "model.safetensors").stat().st_mtime)


def _resolve_checkpoint_source(path: str | Path) -> tuple[str, Path]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Checkpoint source not found: {source}")

    if source.is_file():
        if source.suffix == ".pt":
            return "pt", source
        if source.suffix == ".safetensors":
            parent = source.parent
            if _is_sae_pretrained_dir(parent):
                return "sae_pretrained_dir", parent
            raise ValueError(
                    f"{source} is a safetensors file but its parent does not look like a SAE pretrained directory "
                    "(missing model.safetensors/config.json)."
                    )
        raise ValueError(f"Unsupported checkpoint file format: {source.suffix}")

    # Directory source: support nested artifacts.
    pt_files = [p for p in source.rglob("*.pt") if p.is_file()]
    sae_dirs = _collect_sae_pretrained_dirs_recursive(source)
    candidates: list[tuple[str, Path, float]] = []
    candidates.extend(("pt", p, p.stat().st_mtime) for p in pt_files)
    candidates.extend(
            ("sae_pretrained_dir", d, (d / "model.safetensors").stat().st_mtime)
            for d in sae_dirs
            )
    if not candidates:
        raise FileNotFoundError(
                f"No checkpoint artifact found under directory: {source}. "
                "Expected .pt files or SAE pretrained directories with model.safetensors + config.json."
                )
    kind, resolved, _ = max(candidates, key=lambda x: x[2])
    return kind, resolved


def _payload_from_sae_pretrained_dir(directory: Path) -> dict[str, Any]:
    # local import to avoid circular import at module load time
    from mistral_sae.sae._sae import SAE

    loaded = SAE.from_pretrained(str(directory))
    return {
        "version"      : 1,
        "step"         : 0,
        "tokens_seen"  : 0,
        "weights"      : export_sae_weights_torch_layout(loaded),
        "trainer_state": {},
        }


def load_sae_checkpoint_payload(
        path: str | Path,
        *,
        map_location: str | torch.device = "cpu",
        ) -> tuple[Path, dict[str, Any]]:
    source_kind, source = _resolve_checkpoint_source(path)
    if source_kind == "pt":
        payload = torch.load(source, map_location=map_location, weights_only=False)
    else:
        payload = _payload_from_sae_pretrained_dir(source)
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported checkpoint payload type: {type(payload)}")
    return source, payload


def infer_sae_dimensions_from_checkpoint(
        path: str | Path,
        *,
        map_location: str | torch.device = "cpu",
        ) -> tuple[int, int]:
    _, payload = load_sae_checkpoint_payload(path, map_location=map_location)
    weights = payload.get("weights")
    if not isinstance(weights, Mapping):
        raise ValueError("Checkpoint payload is missing 'weights'.")
    encoder_weight = weights.get("encoder_weight")
    if encoder_weight is None:
        raise ValueError("Checkpoint payload is missing 'weights.encoder_weight'.")
    if not hasattr(encoder_weight, "shape") or len(tuple(encoder_weight.shape)) != 2:
        raise ValueError("weights.encoder_weight must be a 2D tensor.")
    latent_dim, d_in = int(encoder_weight.shape[0]), int(encoder_weight.shape[1])
    return latent_dim, d_in


def list_sae_checkpoints(directory: str | Path) -> list[Path]:
    root = Path(directory)
    if not root.exists() or not root.is_dir():
        return []
    return sorted(
            [p for p in root.iterdir() if p.suffix == ".pt" and p.is_file()],
            key=lambda p: p.stat().st_mtime,
            )


def latest_sae_checkpoint_path(directory: str | Path) -> Path | None:
    # Keep training-resume semantics stable: prefer classic .pt checkpoints when available.
    checkpoints = list_sae_checkpoints(directory)
    if checkpoints:
        return checkpoints[-1]

    root = Path(directory)
    if not root.exists() or not root.is_dir():
        return None

    sae_dirs = _collect_sae_pretrained_dirs_recursive(root)
    if not sae_dirs:
        return None
    return sae_dirs[-1]


def export_sae_weights_torch_layout(sae) -> dict[str, torch.Tensor | None]:
    decoder_weight = sae.decoder_weight.detach()
    if sae.decoder.stores_weight_as_transpose:
        decoder_weight_torch = decoder_weight.transpose(0, 1)
    else:
        decoder_weight_torch = decoder_weight
    return {
        "encoder_weight"             : _clone_cpu_optional(sae.encoder_weight),
        "encoder_bias"               : _clone_cpu_optional(sae.encoder_bias),
        "decoder_weight_torch_layout": _clone_cpu_optional(decoder_weight_torch),
        "decoder_bias"               : _clone_cpu_optional(sae.decoder_bias),
        }


def load_sae_weights_torch_layout(
        sae,
        *,
        weights: Mapping[str, Any],
        strict_shapes: bool = True,
        ) -> None:
    expected_encoder_weight_shape = tuple(sae.encoder_weight.shape)
    expected_decoder_weight_torch_shape = (
        sae.dimension,
        sae.latent_dimension,
        )

    encoder_weight = weights.get("encoder_weight")
    decoder_weight_torch = weights.get("decoder_weight_torch_layout")
    if encoder_weight is None or decoder_weight_torch is None:
        raise ValueError("Checkpoint is missing required SAE weights.")

    if strict_shapes:
        if tuple(encoder_weight.shape) != expected_encoder_weight_shape:
            raise ValueError(
                    f"Invalid encoder_weight shape {tuple(encoder_weight.shape)}; expected "
                    f"{expected_encoder_weight_shape}."
                    )
        if tuple(decoder_weight_torch.shape) != expected_decoder_weight_torch_shape:
            raise ValueError(
                    "Invalid decoder_weight_torch_layout shape "
                    f"{tuple(decoder_weight_torch.shape)}; expected {expected_decoder_weight_torch_shape}."
                    )

    with torch.no_grad():
        sae.encoder_weight.copy_(encoder_weight.to(device=sae.encoder_weight.device, dtype=sae.encoder_weight.dtype))
        encoder_bias = weights.get("encoder_bias")
        if sae.encoder_bias is not None and encoder_bias is not None:
            sae.encoder_bias.copy_(encoder_bias.to(device=sae.encoder_bias.device, dtype=sae.encoder_bias.dtype))

        if sae.decoder.stores_weight_as_transpose:
            source_decoder_weight = decoder_weight_torch.transpose(0, 1)
        else:
            source_decoder_weight = decoder_weight_torch
        sae.decoder_weight.copy_(
                source_decoder_weight.to(device=sae.decoder_weight.device, dtype=sae.decoder_weight.dtype))

        decoder_bias = weights.get("decoder_bias")
        if sae.decoder_bias is not None and decoder_bias is not None:
            sae.decoder_bias.copy_(decoder_bias.to(device=sae.decoder_bias.device, dtype=sae.decoder_bias.dtype))


def save_sae_checkpoint(
        path: str | Path,
        *,
        sae,
        step: int,
        tokens_seen: int,
        optimizer: torch.optim.Optimizer | None = None,
        trainer_state: Mapping[str, Any] | None = None,
        save_optimizer_state: bool = True,
        ) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "version"      : 1,
        "step"         : int(step),
        "tokens_seen"  : int(tokens_seen),
        "weights"      : export_sae_weights_torch_layout(sae),
        "trainer_state": dict(trainer_state or {}),
        }
    if save_optimizer_state and optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()

    torch.save(payload, destination)
    logger.info("Saved SAE checkpoint: %s", str(destination))
    return destination


def load_sae_checkpoint(
        path: str | Path,
        *,
        sae,
        optimizer: torch.optim.Optimizer | None = None,
        load_optimizer_state: bool = True,
        strict_shapes: bool = True,
        map_location: str | torch.device = "cpu",
        ) -> SAECheckpointState:
    source, payload = load_sae_checkpoint_payload(path, map_location=map_location)

    load_sae_weights_torch_layout(
            sae,
            weights=payload["weights"],
            strict_shapes=strict_shapes,
            )

    has_optimizer_state = bool("optimizer_state" in payload)
    if load_optimizer_state and optimizer is not None and has_optimizer_state:
        try:
            optimizer.load_state_dict(payload["optimizer_state"])
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                    "Could not load optimizer state from %s: %s.",
                    str(source),
                    str(exc),
                    )

    step = int(payload.get("step", 0))
    tokens_seen = int(payload.get("tokens_seen", 0))
    trainer_state = dict(payload.get("trainer_state", {}))
    logger.info(
            "Loaded SAE checkpoint: %s (step=%d, tokens_seen=%d)",
            str(source),
            step,
            tokens_seen,
            )
    return SAECheckpointState(
            path=str(source),
            step=step,
            tokens_seen=tokens_seen,
            trainer_state=trainer_state,
            has_optimizer_state=has_optimizer_state,
            )
