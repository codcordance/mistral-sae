# Command Line Interface

## Table of Contents
- [Overview](#overview)
- [Global Behavior](#global-behavior)
- [Command Tree](#command-tree)
- [Config Commands](#config-commands)
- [Checkpoint Commands](#checkpoint-commands)
- [Train Command](#train-command)
- [App Command](#app-command)
- [Test Command](#test-command)
- [Shell Completion](#shell-completion)
- [Environment Variables Used by the CLI](#environment-variables-used-by-the-cli)

## Overview
`mistralsae` is the Typer + Rich command-line interface for configuration, checkpoint lifecycle, training, app launch,
and test execution.

## Global Behavior
- The root command and command groups use `no_args_is_help=true`; running a command without required subcommands shows help.
- Root help includes Typer completion support (`--install-completion`, `--show-completion`).
- CLI output is formatted with Rich panels and tables.
- Config path resolution follows: explicit `--path` > `MSAE_CONFIG_PATH` > `./msae-config.toml`.

## Command Tree
```text
mistralsae
  config
    view
    create
  checkpoint
    list
    delete
    clean
    download
    upload
  train
  app
  test
```

## Config Commands

### `mistralsae config view`
Show the resolved config path and config content.

| Option | Values | Default | Description |
|---|---|---:|---|
| `--section`, `-s` | `str \| null` | `null` | Show only one top-level TOML section. |
| `--path`, `-p` | `path \| null` | `null` | Config file path override. |

Behavior:
- If the target file does not exist, the command prints the resolved path and a clear "not found" message.
- Without `--section`, it renders full TOML with syntax highlighting.
- With `--section`, it prints only that section as plain TOML text (stable output for scripts/tests).

### `mistralsae config create`
Create a new config file from `MSAEConfig` defaults.

| Option | Values | Default | Description |
|---|---|---:|---|
| `--path`, `-p` | `path \| null` | `null` | Config file path override. |
| `--reset` | `bool` | `false` | Overwrite existing file (with confirmation prompt). |

Behavior:
- If file exists and `--reset` is not set, command refuses to overwrite.
- If `--reset` is set, Typer asks for confirmation before overwrite.

## Checkpoint Commands
All checkpoint commands resolve the checkpoint root from `CONFIG.sae.checkpoint_directory`.

Supported local SAE artifacts:
- `.pt` checkpoint files
- `.safetensors` files
- SAE model directories containing Hugging Face SAE artifacts

### `mistralsae checkpoint list`
List discovered SAE artifacts in the checkpoint directory (config).

Displayed columns:
- Index
- Name (relative to checkpoint directory)
- Type
- Size (MB)
- Last modified timestamp

Notes:
- The listing is metadata-based and does not load full checkpoint payloads.

### `mistralsae checkpoint delete`
Delete one or more artifacts by interactive index selection.

Workflow:
1. Show artifact table.
2. Prompt for comma-separated indexes.
3. Ask for confirmation.
4. Delete selected files/directories.

### `mistralsae checkpoint clean`
Create a clean `.pt` checkpoint (weights + minimal metadata only).

| Option | Values | Default | Description |
|---|---|---:|---|
| `--input`, `-i` | `path \| null` | `null` | Input `.pt` checkpoint. If omitted, interactive selection is used. |
| `--output`, `-o` | `path \| null` | `null` | Output path. Defaults to `<input>_clean.pt`. |

### `mistralsae checkpoint download`
Download SAE model artifacts from a Hugging Face model repository.

| Option | Values | Default | Description |
|---|---|---:|---|
| `--repo-id` | `str \| null` | `MSAE_HF_SAE_REPO` | Source Hugging Face model repository. |
| `--output-dir` | `path \| null` | `CONFIG.sae.checkpoint_directory` | Destination root directory. |

Behavior:
- Downloads SAE artifacts in Hugging Face model format (`safetensors` + config files).
- Creates a repository-named directory under the output directory; if it already exists, appends a timestamp.
- Uses standard HF auth (`hf auth login` or `HF_TOKEN`) for private repositories.

### `mistralsae checkpoint upload`
Upload local SAE artifacts to a Hugging Face model repository.

| Option | Values | Default | Description |
|---|---|---:|---|
| `--repo-id` | `str \| null` | `null` | Target Hugging Face model repository. Prompted if omitted. |
| `--input`, `-i` | `path \| null` | `null` | Local artifact to upload. Prompted if omitted. |

Behavior:
- `.pt` inputs are converted to an SAE object and then pushed.
- Directory/`safetensors` inputs are loaded through SAE pretrained format and pushed.
- Upload path always goes through SAE model format on the hub.

## Train Command

### `mistralsae train`
Run SAE training using the current configuration.

Behavior:
- Loads config from resolved config path.
- Calls `mistral_sae.train.run_training(...)`.
- Displays Rich progress for step, elapsed time, loss, and nnz summary.
&
## App Command

### `mistralsae app`
Start the steering web app (FastAPI + Uvicorn).

| Option | Values | Default | Description |
|---|---|---:|---|
| `--mockup` | `bool` | `false` | Run UI with mocked responses; no model/checkpoint loading. |
| `--checkpoint`, `-c` | `path \| null` | `null` | Explicit SAE source (`.pt`, `.safetensors`, or SAE directory). |
| `--select-checkpoint` | `bool` | `false` | Prompt for artifact selection instead of using latest artifact. |

Checkpoint selection order in real mode:
1. Explicit `--checkpoint`
2. Interactive selection when `--select-checkpoint`
3. Latest discovered artifact by modified time

Server binding uses `[app].host` and `[app].port` from config.

## Test Command

### `mistralsae test`
Run unittest discovery from `test/`.

| Option | Values | Default | Description |
|---|---|---:|---|
| `--pattern` | `str` | `"test_*.py"` | Discovery file pattern. |
| `--verbosity` | `int` | `2` | unittest verbosity (`1` or `2`). |
| `--failfast` | `bool` | `false` | Stop at first failure. |
| `--force-config` | `bool` | `false` | Force coverage workloads to use config values only. |

Behavior:
- Executes `python -m unittest discover -s test -p <pattern> -t <repo_root>`.
- Sets `PYTHONDONTWRITEBYTECODE=1` for the test subprocess.
- With `--force-config`, creates a temporary config with `coverage.force_config=true` and passes it via `MSAE_CONFIG_PATH`.

## Shell Completion
Typer completion is enabled at root level.

Common commands:
```bash
mistralsae --install-completion
 --show-completion
```

## Environment Variables Used by the CLI

| Variable | Default | Description |
|---|---:|---|
| `MSAE_CONFIG_PATH` | `null` | Configuration file path used by CLI config resolution. |
| `MSAE_ENABLE_CONFIG_LOGGING` | `true` | Enables/disables config loader logs (CLI commands typically force it to `false` for cleaner output). |
| `MSAE_HF_SAE_REPO` | `"Codcordance/Mistral-Small-3.2-24B-Instruct-2506-SAE-tied"` | Fallback repo id for `checkpoint download` when `--repo-id` is omitted. |
| `HF_TOKEN` | `null` | Hugging Face authentication token (standard hub auth). |
