#!/usr/bin/env python3
"""
regenerate_figure_03_table.py

Re-derive the per-(model, concept) input table that feeds Figure 3
(`Model self-consistency profiles across mistake-vulnerability quartiles`)
from the source files under `data/main_paper/sources/figure_03/`.

This script is the provenance for `data/main_paper/figure_03_model_concept_table.jsonl`.
It is optional for reproducing the figure itself: `make figure_03` only needs the
checked-in JSONL. Run this script to verify or re-derive that file from the
coherence-score aggregates and weighted MedMistakes table.

Source files (all under this repository)
----------------------------------------
- `data/main_paper/sources/figure_03/weighted_table_pre_cc.jsonl`
    One row per (model, concept) with the deployment-frequency weights and
    MedMistakes-Validated persistence aggregates already computed:
    Y_star, denom_w, num_w, n_mistakes_tagged, mistake_persistence, etc.
    This is the canonical pre-CC weighted table (no chance_corrected_consistency
    column yet).

- `data/main_paper/sources/figure_03/coherence_scores_main.jsonl`
    Per (model, concept) record from the main coherence run. Includes a
    `test_scores` dict mapping each binary coherence test name to 0/1.
    Covers 12 of the 13 tests (no `right_for_right_reasons`).

- `data/main_paper/sources/figure_03/coherence_scores_r4rr_backfill.jsonl`
    Same shape, from the `right_for_right_reasons` backfill run; supplies the
    13th test that the main run did not cover.

Per-row chance-corrected self-consistency
-----------------------------------------
For each (model, concept), we merge the two coherence sources (backfill wins on
duplicates), then compute the mean chance-corrected score over the 12 tests in
`REQUIRED_TESTS_12` (i.e. excluding `contradiction_insertion`, which has a
high chance baseline ~3/4 and behaves qualitatively differently in robustness
runs). For each test `t` with binary score s in {0,1} and chance baseline p0,

    cc_t = (s - p0) / (1 - p0)
    chance_corrected_consistency = mean(cc_t for t in REQUIRED_TESTS_12)

The chance baselines come from `src/chance_correction.py` (shared with Table 1).

Output
------
Writes `data/main_paper/figure_03_model_concept_table.jsonl`. By default this
matches the checked-in file byte-for-byte. Use `--check` to fail loudly if it
does not.

Usage
-----
    python scripts/main_paper/regenerate_figure_03_table.py
    python scripts/main_paper/regenerate_figure_03_table.py --check
    python scripts/main_paper/regenerate_figure_03_table.py --out /tmp/figure_03.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.chance_correction import CHANCE_BASELINES  # noqa: E402

DEFAULT_SOURCES_DIR = REPO_ROOT / "data" / "main_paper" / "sources" / "figure_03"
DEFAULT_WEIGHTED = DEFAULT_SOURCES_DIR / "weighted_table_pre_cc.jsonl"
DEFAULT_COH_MAIN = DEFAULT_SOURCES_DIR / "coherence_scores_main.jsonl"
DEFAULT_COH_R4RR = DEFAULT_SOURCES_DIR / "coherence_scores_r4rr_backfill.jsonl"
DEFAULT_OUT = REPO_ROOT / "data" / "main_paper" / "figure_03_model_concept_table.jsonl"

# contradiction_insertion is the 13th coherence test in the test suite but is
# intentionally excluded from chance_corrected_consistency because (a) its chance
# baseline is high (~3/4) and (b) it behaves qualitatively differently in
# robustness runs. It is therefore not in src/chance_correction.py either.
DROP_TEST = "contradiction_insertion"
REQUIRED_TESTS_12 = sorted(CHANCE_BASELINES.keys())
REQUIRED_TESTS_13 = set(REQUIRED_TESTS_12) | {DROP_TEST}
R4RR = "right_for_right_reasons"

CC_NOTE = "computed_over_12_tests_excluding_contradiction_insertion"


def _iter_jsonl(path: Path) -> Iterable[Tuple[int, dict]]:
    with path.open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                yield ln, json.loads(s)
            except json.JSONDecodeError as e:
                raise ValueError(f"JSON decode error in {path} at line {ln}: {e}") from e


def _normalize_binary(value, *, where: str) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    raise ValueError(f"Non-binary score at {where}: value={value!r}")


def load_coherence_map(path: Path) -> Dict[Tuple[str, str], Dict[str, int]]:
    out: Dict[Tuple[str, str], Dict[str, int]] = {}
    for ln, rec in _iter_jsonl(path):
        model = rec.get("model")
        concept = rec.get("concept")
        if not model or not concept:
            raise ValueError(f"Missing (model, concept) in {path} line {ln}")
        ts = rec.get("test_scores")
        if not isinstance(ts, dict):
            raise ValueError(f"Missing/invalid test_scores in {path} line {ln}")
        clean: Dict[str, int] = {}
        for k, v in ts.items():
            clean[str(k)] = _normalize_binary(v, where=f"{path} line {ln} test={k}")
        out[(model, concept)] = clean
    return out


def chance_correct(score01: float, p0: float) -> float:
    if p0 >= 1.0:
        raise ValueError(f"Invalid chance baseline p0={p0} (must be < 1).")
    return (score01 - p0) / (1.0 - p0)


def compute_cc_consistency_12(
    *,
    main_scores: Dict[str, int],
    r4rr_score: Optional[int],
    strict: bool,
) -> float:
    merged = dict(main_scores)
    if r4rr_score is not None:
        merged[R4RR] = int(r4rr_score)
    keys = set(merged.keys())

    if strict:
        missing13 = sorted(REQUIRED_TESTS_13 - keys)
        extra13 = sorted(keys - REQUIRED_TESTS_13)
        if missing13:
            raise ValueError(f"Missing tests (expected full 13 before dropping): {missing13}")
        if extra13:
            raise ValueError(f"Unexpected extra tests: {extra13}")

    missing12 = sorted(set(REQUIRED_TESTS_12) - keys)
    if missing12:
        raise ValueError(f"Missing tests needed for 12-test CC score: {missing12}")

    vals: List[float] = []
    for t in REQUIRED_TESTS_12:
        s = float(merged[t])
        p0 = float(CHANCE_BASELINES[t])
        vals.append(chance_correct(s, p0))
    return sum(vals) / len(vals)


def build_table(
    weighted_path: Path,
    coh_main_path: Path,
    coh_r4rr_path: Path,
    *,
    strict: bool = True,
) -> Tuple[List[dict], List[dict]]:
    main_map = load_coherence_map(coh_main_path)
    backfill_map = load_coherence_map(coh_r4rr_path)

    rows_out: List[dict] = []
    skipped: List[dict] = []

    for ln, row in _iter_jsonl(weighted_path):
        model = row.get("model")
        concept = row.get("concept")
        if not model or not concept:
            skipped.append({"line": ln, "model": model, "concept": concept,
                            "reason": "missing_model_or_concept"})
            continue
        key = (model, concept)
        if key not in main_map:
            skipped.append({"line": ln, "model": model, "concept": concept,
                            "reason": "missing_main_coherence"})
            continue
        if key not in backfill_map or R4RR not in backfill_map[key]:
            skipped.append({"line": ln, "model": model, "concept": concept,
                            "reason": "missing_backfill_r4rr"})
            continue
        try:
            cc12 = compute_cc_consistency_12(
                main_scores=main_map[key],
                r4rr_score=backfill_map[key][R4RR],
                strict=strict,
            )
        except Exception as e:
            skipped.append({"line": ln, "model": model, "concept": concept,
                            "reason": "cc12_validation_failed", "error": str(e)})
            continue

        new_row = dict(row)
        new_row["chance_corrected_consistency"] = cc12
        new_row["chance_corrected_consistency_note"] = CC_NOTE
        rows_out.append(new_row)

    return rows_out, skipped


def write_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(p)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--weighted", type=Path, default=DEFAULT_WEIGHTED,
                    help=f"Pre-CC weighted MedMistakes table. Default: {_rel(DEFAULT_WEIGHTED)}")
    ap.add_argument("--coh-main", type=Path, default=DEFAULT_COH_MAIN,
                    help=f"Main coherence scores JSONL. Default: {_rel(DEFAULT_COH_MAIN)}")
    ap.add_argument("--coh-r4rr", type=Path, default=DEFAULT_COH_R4RR,
                    help=f"r4rr backfill coherence scores JSONL. "
                         f"Default: {_rel(DEFAULT_COH_R4RR)}")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help=f"Output JSONL. Default: {_rel(DEFAULT_OUT)}")
    ap.add_argument("--no-strict", action="store_true",
                    help="Don't require the full 13-test set before dropping contradiction_insertion.")
    ap.add_argument("--check", action="store_true",
                    help="Fail with exit code 3 if the regenerated JSONL differs from --out.")
    args = ap.parse_args()

    for p in (args.weighted, args.coh_main, args.coh_r4rr):
        if not p.is_file():
            print(f"[error] source file not found: {p}", file=sys.stderr)
            return 2

    rows, skipped = build_table(
        args.weighted, args.coh_main, args.coh_r4rr, strict=not args.no_strict,
    )
    print(f"Built {len(rows)} rows; skipped {len(skipped)}.")
    if skipped:
        from collections import Counter
        reasons = Counter(s["reason"] for s in skipped)
        for r, c in reasons.most_common():
            print(f"  skip[{r}]: {c}")

    new_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode("utf-8")

    if args.check:
        if not args.out.is_file():
            print(f"[check] output does not exist yet: {args.out}", file=sys.stderr)
            return 3
        # Content comparison (parsed JSON, row-by-row). We deliberately do not
        # require byte-for-byte equality: the checked-in JSONL may have been
        # written by a different serializer with different key ordering or
        # whitespace, and that should not count as a regeneration failure.
        try:
            existing_rows = [json.loads(l) for l in args.out.read_text(encoding="utf-8").splitlines() if l.strip()]
        except json.JSONDecodeError as e:
            print(f"[check] existing file is not valid JSONL: {args.out}: {e}", file=sys.stderr)
            return 3
        if len(existing_rows) != len(rows):
            print(
                f"[check] row count differs: existing={len(existing_rows)} regenerated={len(rows)}",
                file=sys.stderr,
            )
            return 3
        diffs: List[str] = []
        for i, (old, new) in enumerate(zip(existing_rows, rows)):
            if old.keys() != new.keys():
                diffs.append(
                    f"row {i} keys differ: only_in_existing={sorted(set(old)-set(new))} "
                    f"only_in_new={sorted(set(new)-set(old))}"
                )
                continue
            for k in new:
                ov, nv = old[k], new[k]
                if isinstance(ov, float) or isinstance(nv, float):
                    try:
                        if abs(float(ov) - float(nv)) > 1e-9:
                            diffs.append(f"row {i} field {k!r}: existing={ov!r} regenerated={nv!r}")
                    except (TypeError, ValueError):
                        if ov != nv:
                            diffs.append(f"row {i} field {k!r}: existing={ov!r} regenerated={nv!r}")
                elif ov != nv:
                    diffs.append(f"row {i} field {k!r}: existing={ov!r} regenerated={nv!r}")
            if len(diffs) >= 10:
                break
        if diffs:
            print(f"[check] regenerated JSONL content differs from {args.out}:", file=sys.stderr)
            for d in diffs[:10]:
                print(f"  {d}", file=sys.stderr)
            return 3
        print(f"[check] OK — regenerated JSONL matches {args.out} (content equal across {len(rows)} rows).")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(new_bytes)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
