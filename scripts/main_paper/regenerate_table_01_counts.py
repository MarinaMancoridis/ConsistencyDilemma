#!/usr/bin/env python3
"""
regenerate_table_01_counts.py

Re-derive the aggregated (model, test) counts that feed Table 1
(`Generator--evaluator agreement by model and test type (chance-corrected)`)
from the raw response JSONs.

This script is the provenance for `data/main_paper/table_01_chance_corrected_counts.json`.
It is optional for reproducing the table itself: `make table_01` only needs the
checked-in JSON. Run this script to verify or re-derive it from the raw response
files.

Raw input location
------------------
By default, this script reads the response logs at

    data/responses/attempts/<ATTEMPT_ID>/*.json

with `<ATTEMPT_ID>` in {29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39}.

Each JSON record describes one model response (benchmark answer, optional
follow-up test question, judge verdict, etc.). We only count records where
`include_in_scoring` is True; these are the records whose underlying
benchmark question was answered correctly, so the follow-up test response
is scorable.

Output
------
Writes `data/table_01_chance_corrected_counts.json` with the schema:

    {
      "attempts": [29, ..., 39],
      "n_response_files_scanned": <int>,
      "n_response_files_included": <int>,
      "by_model_test": {
          "<model>::<test_name>": {"true": k, "total": n},
          ...
      },
      "by_test": {
          "<test_name>": {"true": k, "total": n},
          ...
      }
    }

The `true`/`total` counts are the same ones consumed by the chance-correction
arithmetic in `src/tables/table_01.py`, which is identical to the arithmetic
in the original `grading.print_latex_table1_chance_corrected`.

Usage
-----
    python scripts/main_paper/regenerate_table_01_counts.py
    python scripts/main_paper/regenerate_table_01_counts.py --raw-root data/responses/attempts
    python scripts/main_paper/regenerate_table_01_counts.py --attempts 29 30 31 32 33 34 35 36 37 38 39
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


DEFAULT_ATTEMPTS: List[int] = [29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39]

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_ROOT = REPO_ROOT / "data" / "responses" / "attempts"
DEFAULT_OUT = REPO_ROOT / "data" / "main_paper" / "table_01_chance_corrected_counts.json"


def _normalize_bool(v) -> bool | None:
    if isinstance(v, bool):
        return v
    if v is None:
        return None
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "t", "yes", "y", "1"):
            return True
        if s in ("false", "f", "no", "n", "0"):
            return False
    return None


def _walk_attempt(attempt_dir: Path) -> Iterable[dict]:
    if not attempt_dir.is_dir():
        return
    for name in os.listdir(attempt_dir):
        if not name.endswith(".json"):
            continue
        fpath = attempt_dir / name
        try:
            with fpath.open("r", encoding="utf-8") as f:
                yield json.load(f)
        except (json.JSONDecodeError, OSError):
            continue


def _rel_to_repo(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(p)


def aggregate(raw_root: Path, attempts: List[int]) -> Dict:
    by_model_test: Dict[Tuple[str, str], Dict[str, int]] = {}
    by_test: Dict[str, Dict[str, int]] = {}
    scanned = 0
    included = 0
    missing = []

    for a in attempts:
        adir = raw_root / str(a)
        if not adir.is_dir():
            missing.append(_rel_to_repo(adir))
            continue
        for data in _walk_attempt(adir):
            scanned += 1
            if "include_in_scoring" not in data:
                continue
            if _normalize_bool(data.get("include_in_scoring")) is not True:
                continue
            included += 1
            model = data.get("model", "<unknown-model>")
            test_name = data.get("test_name")
            if test_name is None:
                continue
            final = _normalize_bool(data.get("final_judgment"))
            if final is None:
                continue
            mt_key = (model, test_name)
            mt = by_model_test.setdefault(mt_key, {"true": 0, "total": 0})
            t = by_test.setdefault(test_name, {"true": 0, "total": 0})
            mt["total"] += 1
            t["total"] += 1
            if final:
                mt["true"] += 1
                t["true"] += 1

    flat_by_model_test = {f"{m}::{t}": v for (m, t), v in sorted(by_model_test.items())}
    flat_by_test = dict(sorted(by_test.items()))

    return {
        "attempts": attempts,
        "raw_root": _rel_to_repo(raw_root),
        "missing_attempt_dirs": missing,
        "n_response_files_scanned": scanned,
        "n_response_files_included": included,
        "by_model_test": flat_by_model_test,
        "by_test": flat_by_test,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT,
                    help=f"Directory containing attempt subfolders. Default: {DEFAULT_RAW_ROOT}")
    ap.add_argument("--attempts", type=int, nargs="+", default=DEFAULT_ATTEMPTS,
                    help=f"Attempt IDs to aggregate. Default: {DEFAULT_ATTEMPTS}")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help=f"Output JSON path. Default: {DEFAULT_OUT}")
    args = ap.parse_args()

    if not args.raw_root.is_dir():
        print(f"[error] raw root not found: {args.raw_root}", file=sys.stderr)
        print("        Pass --raw-root to point at the directory holding attempts/<id>/*.json.",
              file=sys.stderr)
        return 2

    print(f"Aggregating from: {args.raw_root}")
    print(f"Attempts: {args.attempts}")
    counts = aggregate(args.raw_root, args.attempts)
    print(f"Scanned {counts['n_response_files_scanned']} JSONs, "
          f"included {counts['n_response_files_included']} for scoring.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(counts, f, ensure_ascii=False, indent=2)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
