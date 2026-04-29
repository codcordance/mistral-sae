"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from typing_extensions import Literal

ArtifactKind = Literal["pt", "sae_dir", "safetensors"]


@dataclass(frozen=True)
class SAEArtifact:
    path: Path
    kind: ArtifactKind
    mtime: float
    size_bytes: int
    display_path: Path | None = None

    @property
    def name(self) -> str:
        target = self.display_path if self.display_path is not None else self.path
        return target.name

    @property
    def kind_label(self) -> str:
        if self.kind == "pt":
            return "checkpoint .pt"
        return "model.safetensors"

    @property
    def load_path(self) -> Path:
        if self.kind == "safetensors":
            return self.path.parent
        return self.path

    def display_relative_to(self, root: Path) -> str:
        target = self.display_path if self.display_path is not None else self.path
        try:
            return str(target.relative_to(root))
        except Exception:
            return str(target)


def is_sae_pretrained_dir(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    return (path / "model.safetensors").exists() and (path / "config.json").exists()


def discover_sae_artifacts(directory: str | Path) -> list[SAEArtifact]:
    root = Path(directory)
    if not root.exists() or not root.is_dir():
        return []

    artifacts: list[SAEArtifact] = []
    root_is_sae_dir = is_sae_pretrained_dir(root)
    if root_is_sae_dir:
        model_file = root / "model.safetensors"
        artifacts.append(
                SAEArtifact(
                        path=root,
                        kind="sae_dir",
                        mtime=model_file.stat().st_mtime,
                        size_bytes=int(model_file.stat().st_size),
                        display_path=model_file,
                        )
                )

    for child in root.iterdir():
        if child.is_file() and child.suffix == ".pt":
            artifacts.append(
                    SAEArtifact(
                            path=child,
                            kind="pt",
                            mtime=child.stat().st_mtime,
                            size_bytes=int(child.stat().st_size),
                            )
                    )
            continue

        if child.is_dir() and is_sae_pretrained_dir(child):
            model_file = child / "model.safetensors"
            artifacts.append(
                    SAEArtifact(
                            path=child,
                            kind="sae_dir",
                            mtime=model_file.stat().st_mtime,
                            size_bytes=int(model_file.stat().st_size),
                            display_path=model_file,
                            )
                    )
            continue

        if (
                not root_is_sae_dir
                and child.is_file()
                and child.suffix == ".safetensors"
                and (child.parent / "config.json").exists()
        ):
            artifacts.append(
                    SAEArtifact(
                            path=child,
                            kind="safetensors",
                            mtime=child.stat().st_mtime,
                            size_bytes=int(child.stat().st_size),
                            )
                    )

    return sorted(artifacts, key=lambda a: a.mtime, reverse=True)
