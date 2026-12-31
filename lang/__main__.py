"""Module entrypoint: `python -m lang compile ...` or `python -m lang run ...`."""

from __future__ import annotations

from lang.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
