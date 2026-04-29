"""
@author Concordance / Remy SIAHAAN
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:
    import tomli as tomllib  # Python 3.10

from typing_extensions import Any

from mistral_sae.common import (
    ENV_CONFIG_ENABLE_LOGGING,
    ENV_CONFIG_PATH,
    resolve_config_path,
    )
from mistral_sae.config import CONFIG
from mistral_sae.logging import logger

_SUBPROCESS_RESULT_PREFIX = "MSAE_SUBPROCESS_RESULT="
_RUNNER_MODULE = "mistral_sae.coverage._subprocess_runner"
_REPO_ROOT = Path(__file__).resolve().parents[3]
_SUBPROCESS_CHILD_ENV = "MSAE_COVERAGE_SUBPROCESS_CHILD"


def skip_unless_cuda(test_case) -> None:
    import torch

    if not torch.cuda.is_available():
        test_case.skipTest("CUDA is required for this integration test.")


def skip_unless_cuda_and_triton(test_case) -> None:
    skip_unless_cuda(test_case)
    try:
        import triton  # noqa: F401
    except Exception as exc:
        test_case.skipTest(f"Triton is required for this integration test: {exc}")


def _query_gpu_compute_processes() -> dict[int, int]:
    if shutil.which("nvidia-smi") is None:
        return {}
    completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
                ],
            capture_output=True,
            text=True,
            check=True,
            )
    processes: dict[int, int] = {}
    for raw_line in completed.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        pid_str, mem_str = [chunk.strip() for chunk in line.split(",", maxsplit=1)]
        if pid_str in {"[N/A]", "N/A"}:
            continue
        used_mem_mb = 0 if mem_str in {"[N/A]", "N/A"} else int(mem_str)
        processes[int(pid_str)] = used_mem_mb
    return processes


def _decode_output(raw: bytes) -> str:
    return raw.decode("utf-8", errors="replace")


def _strip_payload_line(stdout: str) -> str:
    lines = [line for line in stdout.splitlines() if not line.startswith(_SUBPROCESS_RESULT_PREFIX)]
    return "\n".join(lines).strip()


def _log_child_output(*, workload: str, stream_name: str, text: str) -> None:
    cleaned = text.strip()
    if cleaned:
        logger.info("Child %s for %s:\n%s", stream_name, workload, cleaned)


def _extract_payload(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        if line.startswith(_SUBPROCESS_RESULT_PREFIX):
            return json.loads(line.split("=", maxsplit=1)[1])
    raise AssertionError(f"Missing subprocess payload marker in stdout:\n{stdout}")


def _assert_gpu_cleanup(
        *,
        workload: str,
        child_pid: int,
        baseline_processes: dict[int, int],
        after_processes: dict[int, int],
        ) -> None:
    if not baseline_processes and not after_processes:
        return
    if child_pid in after_processes:
        raise AssertionError(f"Child process {child_pid} survived after workload {workload}.")
    baseline_total_mb = sum(baseline_processes.values())
    after_total_mb = sum(after_processes.values())
    if baseline_total_mb != after_total_mb:
        logger.warning(
                "GPU total used memory changed across workload %s. "
                "Before_total_mb=%d, After_total_mb=%d, Before=%s, After=%s",
                workload,
                baseline_total_mb,
                after_total_mb,
                baseline_processes,
                after_processes,
                )


def _run_child_process(*, workload: str, kwargs: dict[str, Any]) -> tuple[
    subprocess.CompletedProcess[bytes], dict[str, Any], dict[int, int], dict[int, int]]:
    command = [
        sys.executable,
        "-m",
        _RUNNER_MODULE,
        "--workload",
        workload,
        "--kwargs-json",
        json.dumps(kwargs),
        ]
    env = os.environ.copy()
    env[ENV_CONFIG_ENABLE_LOGGING.name] = "false"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault(ENV_CONFIG_PATH.name, str(_REPO_ROOT / "msae-config.toml"))
    env[_SUBPROCESS_CHILD_ENV] = "1"

    baseline_processes = _query_gpu_compute_processes()
    completed = subprocess.run(
            command,
            capture_output=True,
            text=False,
            check=False,
            cwd=str(_REPO_ROOT),
            env=env,
            )
    stdout = _decode_output(completed.stdout)
    stderr = _decode_output(completed.stderr)
    payload: dict[str, Any] | None = None
    try:
        payload = _extract_payload(stdout)
    except Exception:
        payload = None
    if completed.returncode != 0:
        result = payload.get("result") if isinstance(payload, dict) else None
        status = result.get("status") if isinstance(result, dict) else None
        if status == "ok":
            logger.warning(
                    "Isolated workload %s exited with code %d after producing an ok payload. Treating as "
                    "success.\nSTDERR:\n%s",
                    workload,
                    completed.returncode,
                    stderr.strip(),
                    )
        else:
            raise AssertionError(
                    f"Isolated workload {workload} failed with exit code {completed.returncode}.\n"
                    f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
                    )
    if payload is None:
        raise AssertionError(f"Missing subprocess payload marker in stdout:\n{stdout}")
    after_processes = _query_gpu_compute_processes()
    _assert_gpu_cleanup(
            workload=workload,
            child_pid=int(payload["pid"]),
            baseline_processes=baseline_processes,
            after_processes=after_processes,
            )
    return completed, payload, baseline_processes, after_processes


def coverage_force_config_enabled() -> bool:
    # Read force_config from the resolved config file to avoid depending on
    # import/order side effects of CONFIG state in test processes.
    try:
        cfg_path = resolve_config_path(os.getenv(ENV_CONFIG_PATH.name))
        if cfg_path.exists():
            raw = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
            return bool(raw.get("coverage", {}).get("force_config", False))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not evaluate coverage.force_config from config file: %s", str(exc))
    return bool(CONFIG.coverage.force_config)


def _apply_test_overrides(*, kwargs: dict[str, Any]) -> dict[str, Any]:
    # Only strip test-provided kwargs in the parent test process.
    # In subprocess workloads, kwargs are often generated internally by workload logic
    # (compile matrix, seq/batch sweeps, etc.) and must be preserved.
    if os.getenv(_SUBPROCESS_CHILD_ENV, "").strip().lower() in {"1", "true", "yes", "on"}:
        return dict(kwargs)
    if coverage_force_config_enabled():
        return {}
    return dict(kwargs)


def run_isolated_workload(
        *,
        workload: str,
        kwargs: dict[str, Any],
        stream_child_output: bool = False,
        ) -> dict[str, Any]:
    resolved_kwargs = _apply_test_overrides(kwargs=kwargs)
    completed, payload, _, _ = _run_child_process(workload=workload, kwargs=resolved_kwargs)
    stdout = _strip_payload_line(_decode_output(completed.stdout))
    if stdout:
        _log_child_output(workload=workload, stream_name="stdout", text=stdout)
        if stream_child_output:
            print(stdout, flush=True)
    return payload["result"]
