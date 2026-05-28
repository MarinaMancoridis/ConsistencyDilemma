"""Build every main-paper artifact. Invoked by `make all`."""

from __future__ import annotations

from src.main_paper import build_all as main_paper_build


def main() -> int:
    return main_paper_build.main() or 0


if __name__ == "__main__":
    raise SystemExit(main())
