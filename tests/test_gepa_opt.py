import os
import sys
from pathlib import Path

os.environ.pop("MLFLOW_TRACKING_URI", None)
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import gepa_opt
import nl2pln


def test_gepa_pilot_defaults_match_the_baseline(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["gepa_opt.py"])

    args = gepa_opt.parse_args()

    assert args.model == "deepseek/deepseek-v4-flash"
    assert args.dataset == "data/all.json"
    assert args.max_tokens == 32768
    assert args.max_metric_calls == 250
    assert args.reflection_minibatch_size == 8
    assert args.score_threshold == 0.85
    assert args.output == "programs/gepa_pilot.json"
    assert args.enable_mlflow is False


def test_gepa_proposer_rewrites_only_the_mutable_instruction(monkeypatch):
    module = nl2pln.NL2PLNModule()
    name, predictor = next(iter(module.named_predictors()))
    captured = {}

    def fake_run(*, lm, input_dict):
        captured.update(input_dict)
        return {"new_instruction": "Improved mutable task instruction."}

    monkeypatch.setattr(
        gepa_opt.InstructionProposalSignature,
        "run",
        fake_run,
    )
    proposer = gepa_opt.ProtectedPLNSpecInstructionProposer(
        reflection_lm=object()
    )

    updates = proposer(
        candidate={name: predictor.signature.instructions},
        reflective_dataset={name: [{"Feedback": "Improve semantics."}]},
        components_to_update=[name],
    )

    assert captured["current_instruction_doc"] == (
        nl2pln.NL2PLNModule._strip_pln_spec_section(
            predictor.signature.instructions
        )
    )
    assert nl2pln.pln_spec not in captured["current_instruction_doc"]
    assert captured["dataset_with_feedback"] == [
        {"Feedback": "Improve semantics."}
    ]

    updated = updates[name]
    assert updated.count(nl2pln.pln_spec) == 1
    assert updated.count(nl2pln._PLN_SPEC_BEGIN) == 1
    assert updated.count(nl2pln._PLN_SPEC_END) == 1
    assert nl2pln.NL2PLNModule._strip_pln_spec_section(updated) == (
        "Improved mutable task instruction."
    )
