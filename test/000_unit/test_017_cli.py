from __future__ import annotations

import os
import tempfile

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:
    import tomli as tomllib  # Python 3.10

import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import typer
from typer.testing import CliRunner

from mistral_sae.cli.app_command import _choose_latest_artifact
from mistral_sae.main import app
from mistral_sae.common import ENV_CONFIG_PATH
from mistral_sae.config import MSAEConfig, configuration, dump_toml


def _minimal_weights() -> dict:
    return {
        "encoder_weight"             : torch.zeros((4, 3), dtype=torch.float32),
        "encoder_bias"               : torch.zeros((4,), dtype=torch.float32),
        "decoder_weight_torch_layout": torch.zeros((3, 4), dtype=torch.float32),
        "decoder_bias"               : torch.zeros((3,), dtype=torch.float32),
        }


class TestCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.runner = CliRunner()

    def _write_config(self, root: Path, *, checkpoint_dir: Path | None = None) -> Path:
        cfg = MSAEConfig()
        if checkpoint_dir is not None:
            payload = cfg.model_dump()
            payload["sae"]["checkpoint_directory"] = str(checkpoint_dir)
            payload["sae"]["checkpoint_resume_path"] = None
            cfg = MSAEConfig.model_validate(payload)
        cfg_path = root / "cfg.toml"
        dump_toml(path=cfg_path, cfg=cfg)
        return cfg_path

    def test_config_view_missing_file(self):
        with tempfile.TemporaryDirectory(prefix="msae_cli_") as tmpdir:
            missing = Path(tmpdir) / "missing.toml"
            result = self.runner.invoke(app, ["config", "view", "--path", str(missing)])
            self.assertEqual(result.exit_code, 0)
            self.assertIn("not found", result.output.lower())

    def test_config_create_and_reset(self):
        with tempfile.TemporaryDirectory(prefix="msae_cli_") as tmpdir:
            target = Path(tmpdir) / "config.toml"
            target.write_text("dummy=true\n", encoding="utf-8")
            result_no_reset = self.runner.invoke(app, ["config", "create", "--path", str(target)])
            self.assertEqual(result_no_reset.exit_code, 1)

            result_reset = self.runner.invoke(
                    app,
                    ["config", "create", "--path", str(target), "--reset"],
                    input="y\n",
                    )
            self.assertEqual(result_reset.exit_code, 0)
            self.assertIn("[llm]", target.read_text(encoding="utf-8"))

    def test_config_view_section(self):
        with tempfile.TemporaryDirectory(prefix="msae_cli_") as tmpdir:
            target = Path(tmpdir) / "config.toml"
            self.runner.invoke(app, ["config", "create", "--path", str(target)])
            ok = self.runner.invoke(app, ["config", "view", "--path", str(target), "--section", "llm"])
            self.assertEqual(ok.exit_code, 0)
            self.assertIn("[llm]", ok.output)
            bad = self.runner.invoke(app, ["config", "view", "--path", str(target), "--section", "unknown"])
            self.assertEqual(bad.exit_code, 1)

    def test_checkpoint_list_outputs_files(self):
        with tempfile.TemporaryDirectory(prefix="msae_cli_") as tmpdir:
            root = Path(tmpdir)
            ckpt_dir = root / "ckpts"
            ckpt_dir.mkdir()
            clean_payload = {"version": 1, "step": 1, "tokens_seen": 16, "weights": _minimal_weights()}
            full_payload = {
                "version"        : 1,
                "step"           : 2,
                "tokens_seen"    : 32,
                "weights"        : _minimal_weights(),
                "trainer_state"  : {"foo": 1},
                "optimizer_state": {"state": {}, "param_groups": []},
                }
            torch.save(clean_payload, ckpt_dir / "a_clean.pt")
            torch.save(full_payload, ckpt_dir / "b_full.pt")
            cfg_path = self._write_config(root, checkpoint_dir=ckpt_dir)
            with patch.dict(os.environ, {ENV_CONFIG_PATH.name: str(cfg_path)}, clear=False):
                result = self.runner.invoke(app, ["checkpoint", "list"])
            self.assertEqual(result.exit_code, 0)
            self.assertIn("a_clean.pt", result.output)
            self.assertIn("b_full.pt", result.output)

    def test_checkpoint_clean_removes_states(self):
        with tempfile.TemporaryDirectory(prefix="msae_cli_") as tmpdir:
            root = Path(tmpdir)
            src = root / "source.pt"
            out = root / "out.pt"
            payload = {
                "version"        : 1,
                "step"           : 2,
                "tokens_seen"    : 40,
                "weights"        : _minimal_weights(),
                "trainer_state"  : {"foo": 1},
                "optimizer_state": {"state": {}, "param_groups": []},
                }
            torch.save(payload, src)
            result = self.runner.invoke(app, ["checkpoint", "clean", "--input", str(src), "--output", str(out)])
            self.assertEqual(result.exit_code, 0)
            cleaned = torch.load(out, map_location="cpu", weights_only=False)
            self.assertNotIn("optimizer_state", cleaned)
            self.assertNotIn("trainer_state", cleaned)

    def test_checkpoint_delete_prompt_selection(self):
        with tempfile.TemporaryDirectory(prefix="msae_cli_") as tmpdir:
            root = Path(tmpdir)
            ckpt_dir = root / "ckpts"
            ckpt_dir.mkdir()
            torch.save({"version": 1, "step": 1, "tokens_seen": 1, "weights": _minimal_weights()}, ckpt_dir / "a.pt")
            torch.save({"version": 1, "step": 2, "tokens_seen": 2, "weights": _minimal_weights()}, ckpt_dir / "b.pt")
            cfg_path = self._write_config(root, checkpoint_dir=ckpt_dir)
            with patch.dict(os.environ, {ENV_CONFIG_PATH.name: str(cfg_path)}, clear=False):
                result = self.runner.invoke(app, ["checkpoint", "delete"], input="0,1\ny\n")
            self.assertEqual(result.exit_code, 0)
            self.assertFalse((ckpt_dir / "a.pt").exists())
            self.assertFalse((ckpt_dir / "b.pt").exists())

    def test_test_command_mapping(self):
        with patch("subprocess.run") as run_mock:
            run_mock.return_value.returncode = 0
            result = self.runner.invoke(
                    app,
                    ["test", "--pattern", "abc.py", "--verbosity", "1", "--failfast"],
                    )
            self.assertEqual(result.exit_code, 0)
            command = run_mock.call_args.args[0]
            self.assertIn("discover", command)
            self.assertIn("abc.py", command)
            self.assertIn("-f", command)
            self.assertNotIn("-v", command)

    def test_test_command_force_config(self):
        with tempfile.TemporaryDirectory(prefix="msae_cli_") as tmpdir:
            root = Path(tmpdir)
            cfg_path = self._write_config(root)
            observed = {}

            def _fake_run(command, cwd, env, check):  # noqa: ANN001
                _ = command, cwd, check
                effective_cfg = Path(env[ENV_CONFIG_PATH.name])
                observed["path"] = str(effective_cfg)
                data = tomllib.loads(effective_cfg.read_text(encoding="utf-8"))
                observed["force"] = bool(data["coverage"]["force_config"])

                class _Completed:
                    returncode = 0

                return _Completed()

            with patch.dict(os.environ, {ENV_CONFIG_PATH.name: str(cfg_path)}, clear=False), patch(
                    "subprocess.run",
                    side_effect=_fake_run,
                    ):
                result = self.runner.invoke(app, ["test", "--force-config"])
            self.assertEqual(result.exit_code, 0)
            self.assertTrue(observed["force"])
            self.assertNotEqual(observed["path"], str(cfg_path))

    def test_choose_checkpoint_zero_and_single(self):
        with tempfile.TemporaryDirectory(prefix="msae_cli_") as tmpdir:
            ckpt_dir = Path(tmpdir)
            with configuration(sae={"checkpoint_directory": str(ckpt_dir), "checkpoint_resume_path": None}):
                with self.assertRaises(typer.Exit):
                    _choose_latest_artifact()
                single = ckpt_dir / "single.pt"
                torch.save({"version": 1, "step": 1, "tokens_seen": 1, "weights": _minimal_weights()}, single)
                chosen = _choose_latest_artifact()
                self.assertEqual(chosen, single)


if __name__ == "__main__":
    unittest.main()
