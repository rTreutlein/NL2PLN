"""Build disjoint phenomenon-stratified training and evaluation sets.

For every phenomenon in ``data/generated.json``, reserve a reproducible
sample for evaluation and write the remaining generated examples to
``data/train.json``. The generated holdout is combined with ``data/all.json``,
whose examples were created independently. Evaluation entries are tagged with
``source`` (``generated_holdout`` or ``held_out``) so reports keep the two
populations auditable.

The generated portion is only a valid holdout when optimizers train on the
corresponding ``data/train.json`` written by the same invocation.

Usage:
    python scripts/build_eval_set.py
    python scripts/build_eval_set.py --per-phenomenon 2
    python scripts/build_eval_set.py --output data/eval_strat.json --no-held-out
    python scripts/build_eval_set.py --seed 42
"""
import argparse
import json
import pathlib
import random
import sys
from collections import defaultdict

_PROJECT_ROOT = pathlib.Path(__file__).parent.parent


def parse_args():
    p = argparse.ArgumentParser(
        description="Build disjoint phenomenon-stratified train/eval sets"
    )
    p.add_argument(
        "--generated",
        default=str(_PROJECT_ROOT / "data" / "generated.json"),
        help="Path to generated dataset (with `phenomenon` tags)",
    )
    p.add_argument(
        "--held-out",
        default=str(_PROJECT_ROOT / "data" / "all.json"),
        help="Path to independently created held-out dataset",
    )
    p.add_argument(
        "--no-held-out",
        action="store_true",
        help="Skip the independent held-out portion",
    )
    p.add_argument(
        "--per-phenomenon",
        type=int,
        default=1,
        help="Generated holdout examples per phenomenon (default: 1)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=21,
        help="Random seed for reproducible sampling (default: 21)",
    )
    p.add_argument(
        "--output",
        default=str(_PROJECT_ROOT / "data" / "eval.json"),
        help="Evaluation output path (default: data/eval.json)",
    )
    p.add_argument(
        "--train-output",
        default=str(_PROJECT_ROOT / "data" / "train.json"),
        help="Training output path (default: data/train.json)",
    )
    args = p.parse_args()
    if args.per_phenomenon < 1:
        p.error("--per-phenomenon must be at least 1")
    return args


def _load(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        sys.exit(f"ERROR: {path} not found")
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        sys.exit(f"ERROR: {path} is not a JSON list")
    return data


def _split_generated(
    examples: list[dict], per_phenomenon: int, seed: int,
) -> tuple[list[dict], list[dict]]:
    """Return a phenomenon-stratified holdout and its disjoint remainder."""
    rng = random.Random(seed)
    by_phenomenon: dict[str, list[dict]] = defaultdict(list)
    phenomenon_order: list[str] = []
    untagged: list[dict] = []

    for ex in examples:
        ph = ex.get("phenomenon")
        if ph is None:
            untagged.append(ex)
            continue
        if ph not in by_phenomenon:
            phenomenon_order.append(ph)
        by_phenomenon[ph].append(ex)

    if untagged:
        print(
            f"  WARN: {len(untagged)} untagged examples remain in training.",
            file=sys.stderr,
        )

    holdout: list[dict] = []
    training: list[dict] = list(untagged)
    exhausted: list[tuple[str, int]] = []

    for ph in phenomenon_order:
        group = by_phenomenon[ph]
        count = min(per_phenomenon, len(group))
        selected = rng.sample(group, count)
        selected_ids = {id(ex) for ex in selected}
        holdout.extend(selected)
        training.extend(ex for ex in group if id(ex) not in selected_ids)
        if len(group) <= per_phenomenon:
            exhausted.append((ph, len(group)))

    if exhausted:
        print(
            f"  WARN: {len(exhausted)} phenomena have no training examples "
            "after holdout sampling:",
            file=sys.stderr,
        )
        for ph, n in exhausted:
            print(f"    {ph} ({n} available)", file=sys.stderr)

    print(
        f"  Generated holdout: {len(by_phenomenon)} phenomena × up to "
        f"{per_phenomenon} = {len(holdout)} examples"
    )
    print(f"  Generated training remainder: {len(training)} examples")
    return holdout, training


def main():
    args = parse_args()

    generated_path = pathlib.Path(args.generated)
    print(f"Loading generated set from {generated_path} ...")
    generated = _load(generated_path)
    print(f"  {len(generated)} examples")
    generated_holdout, training = _split_generated(
        generated, args.per_phenomenon, args.seed,
    )
    generated_holdout = [
        {**ex, "source": "generated_holdout"} for ex in generated_holdout
    ]

    held_out: list[dict] = []
    if not args.no_held_out:
        held_out_path = pathlib.Path(args.held_out)
        print(f"\nLoading independent held-out set from {held_out_path} ...")
        held_out = [
            {**ex, "source": "held_out"} for ex in _load(held_out_path)
        ]
        print(f"  {len(held_out)} held-out examples")

    eval_set = generated_holdout + held_out
    total_queries = sum(len(ex.get("queries", [])) for ex in eval_set)
    print(f"\nEval set: {len(eval_set)} examples, {total_queries} total queries")
    print(f"  generated_holdout: {len(generated_holdout)} examples")
    print(f"  held_out:           {len(held_out)} examples")
    print(f"Training set: {len(training)} examples")

    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(eval_set, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nSaved: {output_path} ({output_path.stat().st_size:,} bytes)")

    train_output_path = pathlib.Path(args.train_output)
    train_output_path.parent.mkdir(parents=True, exist_ok=True)
    train_output_path.write_text(
        json.dumps(training, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"Saved: {train_output_path} "
        f"({train_output_path.stat().st_size:,} bytes)"
    )

    print(
        f"\nReproducibility: re-run with --seed {args.seed} "
        f"--per-phenomenon {args.per_phenomenon}."
    )
    print(
        "Downstream: train on data/train.json and filter evaluation results "
        "by source to compare generated and independent holdouts."
    )


if __name__ == "__main__":
    main()
