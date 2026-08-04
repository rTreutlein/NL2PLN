import dspy

from nl2pln import NL2PLNSingature
from nl2pln_programs import chain_of_thought_state, gepa_pilot_state


def test_packaged_gepa_program_loads_into_direct_chain_of_thought():
    translator = dspy.ChainOfThought(NL2PLNSingature)
    translator.load_state(gepa_pilot_state())

    assert [name for name, _ in translator.named_parameters()] == ["predict"]
    assert "<!-- BEGIN_PLN_SPEC -->" in translator.predict.signature.instructions
    assert translator.predict.demos == []


def test_training_module_state_is_adapted_to_direct_predictor_state():
    predictor = {"signature": {"instructions": "trained"}}

    assert chain_of_thought_state({"nl2pln.predict": predictor}) == {
        "predict": predictor
    }


def test_missing_predictor_state_is_rejected():
    try:
        chain_of_thought_state({"metadata": {}})
    except ValueError as error:
        assert "no trained predictor" in str(error)
    else:
        raise AssertionError("missing predictor state was accepted")
