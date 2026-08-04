"""
Optimize NL2PLNModule with GEPA — reflective evolution of the task instruction.

The PeTTaChainer language specification is fixed input to this optimization:
the custom proposer removes it before reflection and reattaches the exact
package-provided text to every candidate.  GEPA therefore rewrites only the
small NL2PLN task instruction and cannot drift the pinned PLN representation.

Comparison with the other optimizer scripts in this repo:
  - bootstrapfewshot.py: demos only, instruction unchanged.  Lightest.
  - simba.py:   SIMBA — appends rules, cannot delete or rewrite.  Heavier.
  - mipro.py:   MIPROv2 — instruction rewrites + demos via Bayesian search.
  - gepa_opt.py (this): reflective rewriting, highest iteration cost.

Usage:
    python src/gepa_opt.py                       # 250-call pilot
    python src/gepa_opt.py --max-metric-calls 1000 --output programs/gepa.json
    python src/gepa_opt.py --input programs/simba.json
"""
import argparse
import logging
import os
from pathlib import Path

import dspy
import mlflow
from dspy.teleprompt import GEPA
from gepa.core.result import GEPAResult
from gepa.core.state import GEPAState
from gepa.strategies.instruction_proposal import InstructionProposalSignature
from gepa.utils.stop_condition import MaxMetricCallsStopper, ScoreThresholdStopper

from logging_utils import setup_logging
import nl2pln
from nl2pln import NL2PLNModule, build_examples_from_file, difficulty_metric

# GEPA's internal logger — preserved from the original script so its
# reflection-step logs continue to flow through this configuration.
logger = logging.getLogger(dspy.teleprompt.gepa.gepa.__name__)


class ProtectedPLNSpecInstructionProposer:
    """Run GEPA reflection only on the mutable task-instruction section."""

    def __init__(self, reflection_lm):
        self.reflection_lm = reflection_lm

    def _call_lm(self, prompt: str) -> str:
        response = self.reflection_lm(prompt)[0]
        if isinstance(response, str):
            return response
        if isinstance(response, dict) and "text" in response:
            return response["text"]
        raise TypeError("GEPA reflection LM returned no text response")

    def __call__(self, candidate, reflective_dataset, components_to_update):
        updates = {}
        for name in components_to_update:
            mutable_instruction = NL2PLNModule._strip_pln_spec_section(
                candidate[name]
            )
            proposal = InstructionProposalSignature.run(
                lm=self._call_lm,
                input_dict={
                    "current_instruction_doc": mutable_instruction,
                    "dataset_with_feedback": reflective_dataset[name],
                },
            )["new_instruction"]
            updates[name] = NL2PLNModule._instruction_with_pln_spec(proposal)
        return updates


def _canonicalize_program_spec(module: NL2PLNModule) -> None:
    """Reattach and verify exactly one copy of the configured PLN spec."""
    for _, predictor in module.named_predictors():
        instruction = NL2PLNModule._instruction_with_pln_spec(
            predictor.signature.instructions
        )
        if nl2pln.pln_spec and instruction.count(nl2pln.pln_spec) != 1:
            raise RuntimeError(
                "GEPA candidate did not preserve exactly one packaged PLN spec"
            )
        predictor.signature = predictor.signature.with_instructions(instruction)


def recover_gepa_program(
    module: NL2PLNModule,
    log_dir: Path,
    output_path: Path,
):
    """Rebuild and save GEPA's best program from its persisted optimizer state."""
    state = GEPAState.load(str(log_dir))
    result = GEPAResult.from_state(state, run_dir=str(log_dir))
    candidate = result.best_candidate
    predictors = dict(module.named_predictors())

    if set(candidate) != set(predictors):
        raise RuntimeError(
            "GEPA state predictors do not match the current NL2PLN module: "
            f"state={sorted(candidate)}, module={sorted(predictors)}"
        )

    for name, instruction in candidate.items():
        predictor = predictors[name]
        predictor.signature = predictor.signature.with_instructions(instruction)

    _canonicalize_program_spec(module)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    module.save(str(output_path))
    print(
        f"  Recovered GEPA candidate {result.best_idx} with validation score "
        f"{result.val_aggregate_scores[result.best_idx]:.6f} after "
        f"{result.total_metric_calls} metric calls"
    )
    print(f"  Saved recovered program to {output_path}")
    return result


def parse_args():
    p = argparse.ArgumentParser(
        description="Run spec-protected GEPA optimization on NL2PLNModule"
    )
    # ---- LM config ----
    p.add_argument("--model", default="deepseek/deepseek-v4-flash",
                   help="LiteLLM model id used for the task LM")
    p.add_argument("--reflection-model", default=None,
                   help="LiteLLM model id for the REFLECTION LM (called to propose "
                        "instruction rewrites).  Recommended: a stronger model than "
                        "--model.  If unset, uses --model.")
    p.add_argument("--reasoning-effort", default="high",
                   help="Reasoning effort for reasoning-capable models: none, low, medium, high, xhigh")
    p.add_argument("--max-tokens", type=int, default=32768,
                   help="Output token cap for both task LM and reflection LM.  "
                        "DSPy/LiteLLM default is ~4k which routinely truncates "
                        "reasoning models at high effort (reasoning tokens count "
                        "against this budget).  Symptom of too-low: empty "
                        "pred.statements/pred.queries → puzzles land in hard_zero.")
    # ---- data ----
    p.add_argument("--dataset", default="data/all.json",
                   help="Training dataset path (default: data/all.json)")
    p.add_argument("--valset", default=None,
                   help="Optional separate validation set path.  If unset, the "
                        "trainset is deliberately reused for in-sample candidate "
                        "selection.")
    # ---- GEPA parameters ----
    p.add_argument("--num-threads", type=int, default=10,
                   help="Parallel LM calls during optimization")
    p.add_argument("--max-metric-calls", type=int, default=250,
                   help="GEPA evaluation budget (default: 250-call pilot; use "
                        "1000 for the extended run)")
    p.add_argument("--reflection-minibatch-size", type=int, default=8,
                   help="Minibatch size for GEPA reflective mutation")
    p.add_argument("--score-threshold", type=float, default=0.85,
                   help="Early-stop threshold: stop when a candidate scores >= this")
    p.add_argument("--seed", type=int, default=21,
                   help="Random seed for trainset shuffle (matches simba.py / bootstrapfewshot.py / mipro.py)")
    # ---- starting content ----
    p.add_argument("--instruction-file", default="",
                   help="File whose contents become the starting signature instruction "
                        "(empty string to use the baseline NL2PLNSignature instruction)")
    p.add_argument("--pln-spec-file", default="",
                   help="Optional pln_spec override file; by default use the "
                        "LLM spec shipped by the pinned PeTTaChainer package")
    p.add_argument("--input", default=None,
                   help="Optional checkpoint to continue from (for example the GEPA "
                        "pilot); ignored silently if the file does not exist.")
    p.add_argument("--output", default="src/nl2pln_programs/gepa_pilot.json",
                   help="Where to save the optimized program")
    # ---- logging ----
    p.add_argument("--log-dir", default="gepa_logs",
                   help="Directory for GEPA run logs (GEPA's own structured logs)")
    p.add_argument("--log-level", default="info",
                   choices=["debug", "info", "warning", "error"],
                   help="Logging verbosity (default: info)")
    p.add_argument("--log-file", default="/tmp/gepa.log",
                   help="Path to log file; mirrors stdout/stderr for Colab "
                        "where streaming cell output gets truncated.")
    p.add_argument("--enable-mlflow", action="store_true",
                   help="Enable MLflow using MLFLOW_TRACKING_URI. Disabled by "
                        "default so a stale environment URI cannot block training.")
    p.add_argument("--recover-state", action="store_true",
                   help="Recover and save the best candidate from LOG_DIR without "
                        "performing any LM or metric calls")
    return p.parse_args()


def main():
    args = parse_args()

    setup_logging(args.log_file, args.log_level)
    print(f"  Logging to {args.log_file} (level={args.log_level})")

    # Override pln_spec from file if requested. NL2PLNModule.forward() reads
    # `pln_spec` from the module-level constant in nl2pln.py, so monkey-patching
    # that attribute changes what every subsequent .forward() call sees.
    if args.pln_spec_file:
        pln_spec_path = Path(args.pln_spec_file)
        if pln_spec_path.exists():
            new_spec = pln_spec_path.read_text(encoding="utf-8")
            nl2pln.pln_spec = new_spec
            print(f"  Overrode pln_spec from {pln_spec_path} ({len(new_spec):,} chars)")
        else:
            logger.warning("pln_spec file %s not found; using default", pln_spec_path)

    if args.recover_state:
        module = NL2PLNModule()
        if args.input:
            module.load(args.input)
            print(f"  Loaded checkpoint from {args.input}")
        recover_gepa_program(
            module=module,
            log_dir=Path(args.log_dir),
            output_path=Path(args.output),
        )
        return

    lm_kwargs = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else {}
    lm_kwargs["max_tokens"] = args.max_tokens
    lm_kwargs["cache"] = False       # avoid SQLite contention under high concurrency
    lm_kwargs["num_retries"] = 5     # absorb transient API errors
    lm_kwargs["timeout"] = 120       # tolerate slower upstream responses
    task_lm = dspy.LM(args.model, **lm_kwargs)
    reflection_lm = dspy.LM(args.reflection_model, **lm_kwargs) if args.reflection_model else task_lm
    # Configure task_lm as the default so NL2PLNModule.forward() uses it
    dspy.configure(lm=task_lm)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if args.enable_mlflow:
        if not tracking_uri:
            raise ValueError(
                "--enable-mlflow requires MLFLOW_TRACKING_URI to be set"
            )
        mlflow.set_tracking_uri(uri=tracking_uri)
        mlflow.set_experiment("DSPy-Optimization")
        mlflow.dspy.autolog(
            log_compiles=True,    # Track optimization process
            log_evals=True,       # Track evaluation results
            log_traces_from_compile=True  # Track program traces during optimization
        )

    trainset = build_examples_from_file(args.dataset)
    print(f"  Loaded {len(trainset)} training examples from {args.dataset}")

    # Shuffle so GEPA's minibatch sampling sees phenomenon-diverse samples
    # rather than clustering on the first few phenomena from the dataset.
    import random
    random.Random(args.seed).shuffle(trainset)

    if args.valset:
        valset = build_examples_from_file(args.valset)
        print(f"  Loaded {len(valset)} validation examples from {args.valset}")
    else:
        # Deliberately optimize the coupled all.json set as a whole for now.
        valset = trainset
        print("  Reusing the training set for candidate selection (in-sample run)")

    module = NL2PLNModule()
    if args.input:
        input_path = Path(args.input)
        if input_path.exists():
            module.load(str(input_path))
            print(f"  Loaded checkpoint from {input_path}")
        else:
            logger.info("No checkpoint found at %s; starting from uninitialized module.", input_path)

    # Override the signature instruction from file if requested. DSPy 3.2's
    # ChainOfThought doesn't expose .signature directly; iterate via
    # named_predictors() to reach the underlying Predict objects that do.
    if args.instruction_file:
        instr_path = Path(args.instruction_file)
        if instr_path.exists():
            new_instruction = instr_path.read_text(encoding="utf-8")
            for _, predictor in module.named_predictors():
                predictor.signature = predictor.signature.with_instructions(new_instruction)
            # Manual instruction override wipes the auto-injected pln_spec
            # section.  Re-inject it so the LM still sees the spec.
            module._inject_pln_spec()
            print(f"  Overrode instruction from {instr_path} ({len(new_instruction):,} chars)")
        else:
            logger.warning("instruction file %s not found; using default", instr_path)

    teleprompter = GEPA(
        metric=difficulty_metric,
        reflection_lm=reflection_lm,
        instruction_proposer=ProtectedPLNSpecInstructionProposer(reflection_lm),
        num_threads=args.num_threads,
        max_metric_calls=args.max_metric_calls,
        reflection_minibatch_size=args.reflection_minibatch_size,
        use_merge=False,
        track_stats=True,
        track_best_outputs=True,
        log_dir=args.log_dir,
        seed=args.seed,
        gepa_kwargs={"stop_callbacks": [
            MaxMetricCallsStopper(args.max_metric_calls),
            ScoreThresholdStopper(args.score_threshold),
        ]},
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    module = teleprompter.compile(
        module,
        trainset=trainset,
        valset=valset,
    )
    _canonicalize_program_spec(module)
    module.save(str(output_path))
    print(f"  Saved optimized program to {output_path}")


if __name__ == "__main__":
    main()
