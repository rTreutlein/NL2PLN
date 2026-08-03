import json
from pathlib import Path

from scripts.build_eval_set import _split_generated


def _fingerprint(example):
    example = {k: v for k, v in example.items() if k != "source"}
    return json.dumps(example, sort_keys=True, ensure_ascii=False)


def test_split_generated_is_disjoint_and_reproducible():
    examples = [
        {"phenomenon": phenomenon, "sentences": [f"{phenomenon}-{i}"], "queries": []}
        for phenomenon in ("a", "b")
        for i in range(3)
    ]

    holdout, training = _split_generated(examples, per_phenomenon=1, seed=21)
    holdout_again, training_again = _split_generated(
        examples, per_phenomenon=1, seed=21,
    )

    assert holdout == holdout_again
    assert training == training_again
    assert len(holdout) == 2
    assert len(training) == 4
    assert {id(ex) for ex in holdout}.isdisjoint(id(ex) for ex in training)


def test_committed_train_and_eval_artifacts_are_disjoint_and_complete():
    root = Path(__file__).parents[1]
    generated = json.loads((root / "data/generated.json").read_text())
    training = json.loads((root / "data/train.json").read_text())
    evaluation = json.loads((root / "data/eval.json").read_text())
    generated_holdout = [
        ex for ex in evaluation if ex.get("source") == "generated_holdout"
    ]

    generated_keys = {_fingerprint(ex) for ex in generated}
    training_keys = {_fingerprint(ex) for ex in training}
    holdout_keys = {_fingerprint(ex) for ex in generated_holdout}

    assert training_keys.isdisjoint(holdout_keys)
    assert training_keys | holdout_keys == generated_keys
    assert len(training) == 196
    assert len(generated_holdout) == 98
    assert sum(ex.get("source") == "held_out" for ex in evaluation) == 29
