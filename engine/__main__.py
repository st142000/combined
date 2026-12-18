"""
engine/__main__.py
Antigravity Video & Animation Engine CLI entrypoint.
"""

from engine._scaffold import LANDSCAPE_TEMPLATE, SHORTS_TEMPLATE, cmd_clean, cmd_new
from engine.cli import main as cli_main

__all__ = [
    "LANDSCAPE_TEMPLATE",
    "SHORTS_TEMPLATE",
    "cmd_clean",
    "cmd_new",
    "main",
]


def main() -> None:
    """Delegate execution to the main CLI dispatcher."""
    cli_main()


if __name__ == "__main__":
    main()
