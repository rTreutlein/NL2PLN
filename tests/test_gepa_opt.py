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
    assert args.output == "src/nl2pln_programs/gepa_pilot.json"
    assert args.enable_mlflow is False
    assert args.recover_state is False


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


def test_recover_gepa_program_saves_best_persisted_candidate(
    monkeypatch, tmp_path
):
    module = nl2pln.NL2PLNModule()
    name, _ = next(iter(module.named_predictors()))
    improved = nl2pln.NL2PLNModule._instruction_with_pln_spec(
        "Recovered task instruction."
    )

    class FakeResult:
        best_idx = 1
        best_candidate = {name: improved}
        val_aggregate_scores = [0.5, 0.9]
        total_metric_calls = 241

    monkeypatch.setattr(
        gepa_opt.GEPAState,
        "load",
        lambda log_dir: object(),
    )
    monkeypatch.setattr(
        gepa_opt.GEPAResult,
        "from_state",
        lambda state, run_dir: FakeResult(),
    )
    output = tmp_path / "recovered.json"

    result = gepa_opt.recover_gepa_program(
        module=module,
        log_dir=tmp_path,
        output_path=output,
    )

    assert result.best_idx == 1
    assert output.exists()
    restored = nl2pln.NL2PLNModule()
    restored.load(str(output))
    _, predictor = next(iter(restored.named_predictors()))
    instruction = predictor.signature.instructions
    assert instruction.count(nl2pln.pln_spec) == 1
    assert nl2pln.NL2PLNModule._strip_pln_spec_section(instruction) == (
        "Recovered task instruction."
    )
