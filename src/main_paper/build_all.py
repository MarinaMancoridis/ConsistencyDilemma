"""Build every main-paper artifact in order. Invoked by `make main`."""

from __future__ import annotations

from src.main_paper.figures import figure_03
from src.main_paper.figures import figure_04_tradeoff
from src.main_paper.regressions import regression_01
from src.main_paper.tables import table_01


def main() -> int:
    rc = 0
    rc |= table_01.main() or 0
    rc |= figure_03.main() or 0
    rc |= figure_04_tradeoff.main() or 0
    rc |= regression_01.main() or 0
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
