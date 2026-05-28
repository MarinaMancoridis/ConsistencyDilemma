#!/usr/bin/env python3
"""
regenerate_figure_03_medqa_accuracy.py

Aggregate the MedQA per-question response log
(`data/main_paper/sources/figure_03/responses/medqa_with_choices_responses.jsonl`)
into the by-(model, concept) accuracy table
`data/main_paper/sources/figure_03/medqa_with_choices_accuracy_by_concept.json`.

Each attempt uses a multiple-choice prompt with options A–D and a single-letter
reply. 

Schema of `medqa_with_choices_responses.jsonl`
----------------------------------------------
One row per (model, MedQA question) attempt:

    question_text             prompt text (no options)
    question_with_options     prompt with the four MCQ options laid out
    options                   {"A": ..., "B": ..., "C": ..., "D": ...}
    model                     openrouter-style model id
    gold_answer_idx           "A" | "B" | "C" | "D"
    raw_model_output          model's raw completion
    parsed_answer_idx         parsed letter (may be null on parse failure)
    accuracy                  0 or 1 (1 iff parsed_answer_idx == gold_answer_idx)
    matched_concepts          list of concept ids this question is tagged with

Aggregation
-----------
For each row with `accuracy in {0, 1}` and a non-empty `matched_concepts`, we
add one trial under each (model, concept) bucket (one question can contribute
to multiple concepts, since one MedQA question is often tagged with several
clinical concepts). For each bucket we report

    accuracy = round(correct / total, 6)

Output rows are sorted by (`-total`, `-accuracy`, `model`, `concept`) and the
JSON is written with `indent=2` plus a trailing newline. With these settings
the script reproduces the checked-in aggregate byte-for-byte.

Usage
-----
    python scripts/main_paper/regenerate_figure_03_medqa_accuracy.py
    python scripts/main_paper/regenerate_figure_03_medqa_accuracy.py --check
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCES_DIR = REPO_ROOT / "data" / "main_paper" / "sources" / "figure_03"
DEFAULT_RESPONSES = SOURCES_DIR / "responses" / "medqa_with_choices_responses.jsonl"
DEFAULT_OUT = SOURCES_DIR / "medqa_with_choices_accuracy_by_concept.json"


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


def _coerce_acc01(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    try:
        vv = int(value)
        return vv if vv in (0, 1) else None
    except Exception:
        return None


def aggregate(responses_path: Path, *, verbose: bool = False) -> List[dict]:
    stats: Dict[Tuple[str, str], Dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})
    n_rows = 0
    n_no_concepts = 0
    n_bad = 0

    for ln, row in _iter_jsonl(responses_path):
        model = row.get("model")
        concepts = row.get("matched_concepts")
        acc01 = _coerce_acc01(row.get("accuracy"))
        if not isinstance(model, str) or not model.strip():
            n_bad += 1
            continue
        if acc01 is None:
            n_bad += 1
            continue
        if not isinstance(concepts, list) or len(concepts) == 0:
            n_no_concepts += 1
            continue
        n_rows += 1
        for concept in concepts:
            if not isinstance(concept, str) or not concept.strip():
                continue
            key = (model.strip(), concept.strip())
            stats[key]["total"] += 1
            stats[key]["correct"] += acc01

    results: List[dict] = []
    for (model, concept), ct in stats.items():
        total = ct["total"]
        correct = ct["correct"]
        results.append({
            "model": model,
            "concept": concept,
            "accuracy": round(correct / total, 6) if total else 0.0,
            "correct": correct,
            "total": total,
        })
    results.sort(key=lambda r: (-r["total"], -r["accuracy"], r["model"], r["concept"]))

    if verbose:
        print(f"Read {n_rows} usable rows from {responses_path}")
        print(f"Skipped {n_no_concepts} rows with no matched_concepts")
        print(f"Skipped {n_bad} bad rows")
        print(f"Aggregated to {len(results)} (model, concept) buckets")
    return results


def _serialize(results: List[dict]) -> bytes:
    return (json.dumps(results, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--responses", type=Path, default=DEFAULT_RESPONSES,
                    help=f"Input JSONL. Default: {DEFAULT_RESPONSES}")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help=f"Output JSON. Default: {DEFAULT_OUT}")
    ap.add_argument("--check", action="store_true",
                    help="Fail with exit code 3 if the regenerated JSON differs from --out.")
    args = ap.parse_args()

    if not args.responses.is_file():
        print(f"[error] responses file not found: {args.responses}", file=sys.stderr)
        return 2

    results = aggregate(args.responses, verbose=True)
    payload = _serialize(results)

    if args.check:
        if not args.out.is_file():
            print(f"[check] output does not exist yet: {args.out}", file=sys.stderr)
            return 3
        existing = args.out.read_bytes()
        if existing != payload:
            print(f"[check] regenerated JSON differs from {args.out}", file=sys.stderr)
            return 3
        print(f"[check] OK — regenerated JSON matches {args.out} byte-for-byte.")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(payload)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
