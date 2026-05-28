#!/usr/bin/env python3
"""
regenerate_figure_03_coherence_scores.py

Verify (and optionally rewrite) the `coherence_scores_*.jsonl` aggregates under
`data/main_paper/sources/figure_03/` from the per-attempt response logs in
`data/main_paper/sources/figure_03/responses/coherence_attempts_*.jsonl`.

The attempts file holds one record per coherence test attempt (concept-model-
test triple) with the model's response, the judge prompt, the judge verdict
(`final_judgment`) and the binary score (`score01`). The scores file is a
per-(model, concept) aggregate whose `test_scores` dict maps each
`test_name` to its 0/1 outcome; that dict is what
`regenerate_figure_03_table.py` consumes to compute
`chance_corrected_consistency`.

For every (model, concept) pair found in the attempts file we collect the
mapping `{test_name -> score01}` (last-wins on duplicates). This script then
either:

- `--check` (default) compares the aggregated `test_scores` against the
  checked-in `coherence_scores_*.jsonl` files to confirm consistency with the
  raw attempts. Exits non-zero if any (model, concept) pair disagrees.
- `--write` rewrites the aggregate to a target JSONL with the minimal
  `{model, concept, test_scores}` schema that `regenerate_figure_03_table.py`
  needs.

The two coherence sources (`main` and `r4rr_backfill`) are validated
independently. Default paths point at `data/main_paper/sources/figure_03/`:

    python scripts/main_paper/regenerate_figure_03_coherence_scores.py
    python scripts/main_paper/regenerate_figure_03_coherence_scores.py --write
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCES_DIR = REPO_ROOT / "data" / "main_paper" / "sources" / "figure_03"
RESPONSES_DIR = SOURCES_DIR / "responses"

DEFAULT_SHARDS: List[Tuple[str, Path, Path]] = [
    (
        "main",
        RESPONSES_DIR / "coherence_attempts_main.jsonl",
        SOURCES_DIR / "coherence_scores_main.jsonl",
    ),
    (
        "r4rr_backfill",
        RESPONSES_DIR / "coherence_attempts_r4rr_backfill.jsonl",
        SOURCES_DIR / "coherence_scores_r4rr_backfill.jsonl",
    ),
]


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


def _normalize_binary(v) -> int:
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)) and v in (0, 1):
        return int(v)
    raise ValueError(f"Non-binary score: {v!r}")


def aggregate_attempts(attempts_path: Path) -> Dict[Tuple[str, str], Dict[str, int]]:
    """Return {(model, concept): {test_name: 0/1}}. Last duplicate wins."""
    out: Dict[Tuple[str, str], Dict[str, int]] = defaultdict(dict)
    for ln, rec in _iter_jsonl(attempts_path):
        model = rec.get("model")
        concept = rec.get("concept")
        test_name = rec.get("test_name")
        if not (isinstance(model, str) and isinstance(concept, str) and isinstance(test_name, str)):
            continue
        score = rec.get("score01")
        if score is None:
            fj = rec.get("final_judgment")
            if fj is None:
                continue
            score = 1 if fj is True else 0
        try:
            score = _normalize_binary(score)
        except ValueError as e:
            raise ValueError(f"{attempts_path} line {ln}: {e}") from e
        out[(model, concept)][test_name] = score
    return out


def load_reference_scores(path: Path) -> Dict[Tuple[str, str], Dict[str, int]]:
    out: Dict[Tuple[str, str], Dict[str, int]] = {}
    for ln, rec in _iter_jsonl(path):
        model = rec.get("model")
        concept = rec.get("concept")
        ts = rec.get("test_scores")
        if not isinstance(model, str) or not isinstance(concept, str) or not isinstance(ts, dict):
            raise ValueError(f"{path} line {ln}: missing model/concept/test_scores")
        clean: Dict[str, int] = {}
        for k, v in ts.items():
            clean[str(k)] = _normalize_binary(v)
        out[(model, concept)] = clean
    return out


def check_shard(label: str, attempts_path: Path, scores_path: Path) -> Tuple[int, int, int]:
    """Return (n_pairs_attempts, n_pairs_scores, n_mismatches).

    The checked-in scores file is the canonical aggregate; the attempts file is
    the raw response log. For every (model, concept) shared between the two,
    the derived `test_scores` dict must agree with the reference file on every
    `test_name` present in the reference. Extra test names only in attempts are
    ignored.
    """
    derived = aggregate_attempts(attempts_path)
    reference = load_reference_scores(scores_path)

    common = set(derived) & set(reference)
    only_attempts = set(derived) - set(reference)
    only_scores = set(reference) - set(derived)
    mismatches: List[Tuple[Tuple[str, str], Dict[str, int], Dict[str, int]]] = []
    for key in sorted(common):
        d_full = derived[key]
        v_dict = reference[key]
        d_restricted = {k: d_full[k] for k in v_dict if k in d_full}
        if d_restricted != v_dict:
            mismatches.append((key, d_restricted, v_dict))

    print(f"[{label}]")
    print(f"  attempts file:    {attempts_path}")
    print(f"  scores file:      {scores_path}")
    print(f"  (model,concept) pairs in attempts:  {len(derived)}")
    print(f"  (model,concept) pairs in scores:    {len(reference)}")
    print(f"  shared pairs:                       {len(common)}")
    if only_attempts:
        print(f"  pairs in attempts but not scores:   {len(only_attempts)}")
    if only_scores:
        print(f"  pairs in scores but not attempts:   {len(only_scores)}")
        for k in sorted(only_scores)[:3]:
            print(f"     - {k}")
    print(f"  test_scores mismatches on shared:   {len(mismatches)}")
    for key, d, v in mismatches[:3]:
        print(f"     - {key}: derived={d} vs reference={v}")
    return len(derived), len(reference), len(mismatches)


def write_minimal_scores(attempts_path: Path, out_path: Path) -> int:
    derived = aggregate_attempts(attempts_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for (model, concept) in sorted(derived):
            row = {
                "model": model,
                "concept": concept,
                "test_scores": dict(sorted(derived[(model, concept)].items())),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(derived)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--write",
        action="store_true",
        help="Instead of checking, write a minimal {model, concept, test_scores} JSONL "
             "per shard next to the reference aggregate (suffix `.from_attempts.jsonl`).",
    )
    args = ap.parse_args()

    rc = 0
    for label, attempts_path, scores_path in DEFAULT_SHARDS:
        if not attempts_path.is_file():
            print(f"[error] missing attempts file: {attempts_path}", file=sys.stderr)
            rc = 2
            continue
        if args.write:
            out = scores_path.with_suffix(".from_attempts.jsonl")
            n = write_minimal_scores(attempts_path, out)
            print(f"[{label}] wrote {n} aggregated rows to {out}")
            continue
        if not scores_path.is_file():
            print(f"[error] missing scores file: {scores_path}", file=sys.stderr)
            rc = 2
            continue
        _, _, n_mismatch = check_shard(label, attempts_path, scores_path)
        if n_mismatch > 0:
            rc = 3
    if not args.write and rc == 0:
        print("OK — every shared (model, concept) pair has identical test_scores in "
              "the checked-in aggregate and the per-attempt log.")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
