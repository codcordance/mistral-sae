from __future__ import annotations

import typer

from mistral_sae.cli import (
    register_app_command,
    register_checkpoint_command,
    register_config_command,
    register_test_command,
    register_train_command,
    )

app = typer.Typer(
        add_completion=True,
        pretty_exceptions_show_locals=False,
        no_args_is_help=True,
        help=(
            "MistralSAE command-line interface.\n\n"
            "Use --install-completion to enable shell completion, or --show-completion to inspect completion output."
        ),
        )

register_config_command(app)
register_checkpoint_command(app)
register_train_command(app)
register_app_command(app)
register_test_command(app)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
