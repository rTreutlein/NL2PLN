# NL2PLN

An optimization pipeline that produces a semantic parser for converting
natural-language sentences into PLN expressions (statements and queries)
that work out-of-the-box with a given chainer (logical reasoner).  The
pipeline takes a chainer as input and produces an NL→PLN DSPy program
optimized against that chainer, a specific LM, and a training-data
distribution.

## Prerequisites

- Python 3.10.16 for the reproducible training environment
- SWI-Prolog ≥ 9.3 (required by PeTTa)
- uv 0.11.29

## Install

Clone this repo and sync its dependencies:

```bash
git clone https://github.com/rTreutlein/NL2PLN.git
cd NL2PLN
uv sync --locked
```

`uv sync` installs PeTTaChainer directly from its GitHub repository; no sibling
checkout is required. Direct dependencies, the PeTTaChainer Git revision, the
training Python version, and uv itself are pinned; `uv.lock` fixes the complete
transitive environment, including PeTTa.

## Training

Fresh optimization runs use `data/all.json` by default and take their PLN
surface-language specification directly from the exact pinned PeTTaChainer
package. No sibling checkout or bootstrap generation is required.

Four DSPy teleprompters are available:

```bash
python src/simba.py             # SIMBA — append rules to instruction
python src/gepa_opt.py          # GEPA — reflective instruction rewriting
python src/bootstrapfewshot.py  # BootstrapFewShot — demos only
python src/mipro.py             # MIPROv2 — instructions + demos jointly
```

Each accepts `--dataset` and `--pln-spec-file` for deliberate overrides. By
default, neither is necessary.

The recommended first run on the established 30-example set is a direct GEPA
pilot. GEPA may rewrite the NL2PLN task instruction, but the packaged
PeTTaChainer language specification is removed from reflection and reattached
unchanged to every candidate:

```bash
# 250 metric calls, DeepSeek V4 Flash, data/all.json
uv run python src/gepa_opt.py

# If the process exits after GEPA persisted its result but before saving the
# DSPy program, reconstruct the best candidate without new LM or metric calls
uv run python src/gepa_opt.py --recover-state

# Compare the pilot and a fresh baseline under the same evaluator
uv run python scripts/eval_program.py \
    src/nl2pln_programs/gepa_pilot.json --baseline \
    --dataset data/all.json \
    --output artifacts/gepa_pilot_eval.json

# Continue from a successful pilot with a larger budget
uv run python src/gepa_opt.py \
    --input src/nl2pln_programs/gepa_pilot.json \
    --max-metric-calls 1000 \
    --output programs/gepa.json
```

Until a separate split is introduced, GEPA deliberately uses `all.json` for
both training and candidate selection. Scores from this phase are in-sample;
the immediate target is finding an instruction that improves the coupled set
without trading one example's gain for regressions elsewhere.

Evaluate a saved program against the same established dataset:

```bash
python scripts/eval_program.py programs/simba.json --dataset data/all.json
```

## Optional bootstrap pipeline

The merged bootstrap and synthetic-data pipeline remains available for future
experiments. It can analyze a local chainer checkout, generate a linguistic
phenomenon mapping, synthesize examples, and build disjoint generated splits:

```bash
python src/bootstrap_chainer.py --chainer ../PeTTaChainer
python src/generate_data.py
python scripts/build_eval_set.py
```

These generated artifacts are not used by the default training commands.

## Deploying an optimized program

See `scripts/usage_example.py` for an end-to-end demo. Deployment instantiates
`dspy.ChainOfThought(NL2PLNSingature)` directly and loads the packaged GEPA
pilot predictor state from `nl2pln_programs`; `NL2PLNModule` remains the
training/evaluation wrapper. The direct predictor accepts the input sentences
and returns both PLN statements and queries in one call before the example
feeds them to PeTTaChainer.
