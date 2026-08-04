"""Packaged optimized predictor states for NL2PLN deployment."""

import json
from importlib.resources import files
from typing import Any


def chain_of_thought_state(program: dict[str, Any]) -> dict[str, Any]:
    """Extract state loadable by ``dspy.ChainOfThought``.

    Optimizers save the training module, whose predictor is named
    ``nl2pln.predict``. Deployment uses the predictor directly, so expose the
    same trained state under the direct module's ``predict`` parameter.
    """

    if "nl2pln.predict" in program:
        return {"predict": program["nl2pln.predict"]}
    if "predict" in program:
        return {"predict": program["predict"]}
    raise ValueError("NL2PLN program contains no trained predictor state")


def gepa_pilot_state() -> dict[str, Any]:
    """Return the packaged GEPA pilot as direct ChainOfThought state."""

    resource = files(__name__).joinpath("gepa_pilot.json")
    return chain_of_thought_state(json.loads(resource.read_text(encoding="utf-8")))
