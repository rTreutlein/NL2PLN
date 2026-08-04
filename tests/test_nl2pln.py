import os
import sys
from pathlib import Path

os.environ.pop("MLFLOW_TRACKING_URI", None)
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import dspy
import nl2pln
from pettachainer import get_language_spec


class _FakeChainer:
    queries_run: list[str] = []

    def add_atom(self, statement):
        return None

    def query(self, query):
        self.queries_run.append(query)
        return [f"proof:{query}"]


class _FakeEvaluator:
    calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return dspy.Prediction(
            score=1.0,
            feedback="ok",
            improved_statements=[],
            improved_query=[],
        )


class _FakeTranslator:
    def __init__(self, responses):
        self.responses = iter(responses)

    def __call__(self, **kwargs):
        return next(self.responses)


def _gold(queries):
    return dspy.Example(sentences=["A fact."], queries=queries).with_inputs(
        "sentences", "queries"
    )


def test_difficulty_metric_rejects_missing_query_groups(monkeypatch):
    monkeypatch.setattr(nl2pln, "PeTTaChainer", _FakeChainer)
    monkeypatch.setattr(nl2pln, "ProofEvaluator", _FakeEvaluator)
    gold = _gold([
        {"question": "First?", "expected_answer": "First."},
        {"question": "Second?", "expected_answer": "Second."},
    ])
    pred = dspy.Prediction(statements=["statement"], queries=[["query-one"]])

    result = nl2pln.difficulty_metric(gold, pred)

    assert result.score == 0.0
    assert "expected 2, got 1" in result.feedback


def test_difficulty_metric_runs_every_query_in_group(monkeypatch):
    _FakeChainer.queries_run = []
    _FakeEvaluator.calls = []
    monkeypatch.setattr(nl2pln, "PeTTaChainer", _FakeChainer)
    monkeypatch.setattr(nl2pln, "ProofEvaluator", _FakeEvaluator)
    gold = _gold([{"question": "Both?", "expected_answer": "Yes."}])
    pred = dspy.Prediction(
        statements=["statement"],
        queries=[["query-one", "query-two"]],
    )

    result = nl2pln.difficulty_metric(gold, pred)

    assert result.score == 1.0
    assert _FakeChainer.queries_run == ["query-one", "query-two"]
    assert "proof:query-one" in _FakeEvaluator.calls[0]["proof"]
    assert "proof:query-two" in _FakeEvaluator.calls[0]["proof"]


def test_evidence_summary_is_domain_independent():
    summary = nl2pln._build_evidence_summary(["a", "a", "b"])
    assert summary == "Observed PLN statements: 3; unique statements: 2"


def test_default_pln_spec_comes_from_pinned_pettachainer_package():
    expected = get_language_spec(llm_focused=True)
    assert nl2pln.pln_spec == expected

    module = nl2pln.NL2PLNModule()
    instructions = [
        predictor.signature.instructions
        for _, predictor in module.named_predictors()
    ]
    assert instructions
    assert all(expected in instruction for instruction in instructions)


def test_import_has_no_mlflow_side_effects():
    assert "mlflow" not in nl2pln.__dict__


def test_normalize_pln_expression_repairs_recoverable_parentheses():
    assert nl2pln._normalize_pln_expression(": proof (Fact A) (STV 1.0 1.0)") == (
        "(: proof (Fact A) (STV 1.0 1.0))"
    )
    assert nl2pln._normalize_pln_expression("(: proof (Fact A) (STV 1.0 1.0)") == (
        "(: proof (Fact A) (STV 1.0 1.0))"
    )
    assert nl2pln._normalize_pln_expression("(: $prf (Fact A) $tv))") == (
        "(: $prf (Fact A) $tv)"
    )


def test_normalize_pln_expression_leaves_unsafe_input_untouched():
    assert nl2pln._normalize_pln_expression("a)b)c") == "a)b)c"
    quoted = '(: proof (Text "literal ) (") (STV 1.0 1.0))'
    assert nl2pln._normalize_pln_expression(quoted) == quoted


def test_module_normalizes_statements_context_and_queries():
    module = nl2pln.NL2PLNModule()
    module.nl2pln = _FakeTranslator([
        dspy.Prediction(
            statements=[": fact (Fact A) (STV 1.0 1.0)"],
            queries=[],
        ),
        dspy.Prediction(
            statements=["(: fact (Fact A) (STV 1.0 1.0))"],
            queries=[": $prf (Fact A) $tv"],
        ),
    ])

    prediction = module.forward(
        sentences=["A is a fact."],
        queries=[{"question": "Is A a fact?"}],
    )

    assert prediction.statements == ["(: fact (Fact A) (STV 1.0 1.0))"]
    assert prediction.queries == [["(: $prf (Fact A) $tv)"]]
