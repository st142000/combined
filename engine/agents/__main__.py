"""
Google Skia Agent CLI Entry Point.
Allows running:
    python -m engine.agents spec.json -o output.pdf
    python -m engine.agents spec.json --validate-only
"""

from engine.agents.validator import main

__all__ = []

if __name__ == "__main__":
    main()

