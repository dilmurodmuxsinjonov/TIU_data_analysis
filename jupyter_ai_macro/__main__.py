"""Module entrypoint for `python -m jupyter_ai_macro`."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
