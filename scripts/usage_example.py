"""
End-to-end deployment example for an optimized NL2PLN program.

Loads the packaged GEPA pilot into a direct DSPy ChainOfThought predictor, runs
single-puzzle inference on a hand-coded example, and feeds the resulting
PLN statements/queries to PeTTaChainer to produce proofs.

This is a deployment-side demo — to evaluate a program against a dataset,
use scripts/eval_program.py instead.

Usage:
    python scripts/usage_example.py
    python scripts/usage_example.py --program programs/some_other.json
    python scripts/usage_example.py --model deepseek/deepseek-v4-flash
"""
import argparse
import json
import pathlib
import sys

# Allow `from nl2pln import ...` even when run from project root.
_PROJECT_ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))


def parse_args():
    p = argparse.ArgumentParser(
        description="Run a single-puzzle inference with a saved NL2PLN program"
    )
    p.add_argument("--program", default=None,
                   help="Optional path to an optimized training-module JSON; "
                        "defaults to the packaged GEPA pilot")
    p.add_argument("--model", default="deepseek/deepseek-v4-flash",
                   help="LiteLLM model id for the task LM "
                        "(should match the LM the program was optimized against)")
    p.add_argument("--reasoning-effort", default="high",
                   help="Reasoning effort for reasoning-capable models: "
                        "none, low, medium, high, xhigh")
    p.add_argument("--max-tokens", type=int, default=32768,
                   help="Output token cap for the task LM")
    return p.parse_args()


def main():
    args = parse_args()

    import dspy
    from pettachainer import PeTTaChainer
    from nl2pln import NL2PLNSingature
    from nl2pln_programs import chain_of_thought_state, gepa_pilot_state

    # Configure the LM the program was optimized against.
    lm_kwargs = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else {}
    lm_kwargs["max_tokens"] = args.max_tokens
    dspy.configure(lm=dspy.LM(args.model, **lm_kwargs))

    # Hand-coded single-puzzle example.
    sentences = [
        "Fido is a dog.",
        "Dogs are animals.",
    ]
    queries = [
        {"question": "What is Fido?", "expected_answer": "An animal"},
    ]

    # Load only the trained predictor state. NL2PLNModule is the
    # training/evaluation wrapper; deployment calls the signature directly.
    translator = dspy.ChainOfThought(NL2PLNSingature)
    if args.program:
        program = json.loads(pathlib.Path(args.program).read_text(encoding="utf-8"))
        state = chain_of_thought_state(program)
        print(f"Loading program from {args.program} ...")
    else:
        state = gepa_pilot_state()
        print("Loading packaged GEPA pilot ...")
    translator.load_state(state)

    print("\n=== Input ===")
    print("Sentences:")
    for s in sentences:
        print(f"  {s}")
    print("Question:")
    for q in queries:
        print(f"  {q['question']}")

    # Run inference: NL → PLN.
    pred = translator(
        sentences=sentences + [query["question"] for query in queries],
        context=[],
    )

    print("\n=== Generated PLN ===")
    print("Statements (added to the chainer's KB):")
    for stmt in pred.statements:
        print(f"  {stmt}")
    print("Queries:")
    for query in pred.queries:
        print(f"  {query}")

    # Apply: feed statements to a chainer instance, run each query.
    print("\n=== Chainer execution ===")
    chainer = PeTTaChainer()
    for stmt in pred.statements:
        chainer.add_atom(stmt)
    for query in pred.queries:
        print(f"  Query: {query}")
        print(f"  Proof: {chainer.query(query)}")


if __name__ == "__main__":
    main()
