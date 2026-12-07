
"""
SpyCam - Main Application Entry Point

Initializes and launches the SpyCam CLI application.
"""

from spycam.cli.commands import app


def main() -> None:
    """Launch the SpyCam command-line interface."""
    app()


if __name__ == "__main__":
    main()
