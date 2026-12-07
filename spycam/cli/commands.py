
"""
SpyCam - Command Line Interface

Defines the commands and entry points for SpyCam.
"""

import typer

app = typer.Typer(
    name="spycam",
    help="SpyCam - Linux webcam monitoring and security tool.",
    add_completion=True,
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """
    SpyCam: Webcam monitoring, recording and person detection.
    """
    pass


@app.command()
def version() -> None:
    """Display SpyCam version information."""
    typer.echo("SpyCam v0.1.0")


@app.command()
def status() -> None:
    """Display the current application status."""
    typer.echo("SpyCam status: Application initialized.")
    typer.echo("Camera: Not initialized")
    typer.echo("Recording: Inactive")
    typer.echo("Person detection: Inactive")
    typer.echo("Streaming: Inactive")


if __name__ == "__main__":
    app()
