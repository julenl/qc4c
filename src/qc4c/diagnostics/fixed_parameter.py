"""Framework-independent settings for fixed-parameter diagnostic campaigns."""

from __future__ import annotations

from math import sqrt

TREATMENTS = ("raw", "dd", "twirl", "trex", "zne")


def runtime_treatment_options(
    treatment: str,
    *,
    shots: int = 1024,
    randomizations: int = 32,
    zne_factors: tuple[float, ...] = (1, 3, 5),
) -> dict:
    """Resolve the intervention ladder used by fixed-parameter Runtime studies."""
    name = treatment.lower()
    if name not in TREATMENTS:
        raise ValueError(f"treatment must be one of {TREATMENTS}")
    if type(shots) is not int or shots <= 0:
        raise ValueError("shots must be a positive integer")
    if type(randomizations) is not int or randomizations <= 0 or shots % randomizations:
        raise ValueError("randomizations must be positive and divide shots exactly")
    if name == "zne" and (len(zne_factors) < 2 or any(factor < 1 for factor in zne_factors)):
        raise ValueError("ZNE requires at least two noise factors greater than or equal to one")
    dd = name != "raw"
    gate_twirling = name in {"twirl", "trex", "zne"}
    measure_mitigation = name in {"trex", "zne"}
    options = {
        "default_shots": shots,
        "resilience_level": 2 if name == "zne" else 1 if name == "trex" else 0,
        "dynamical_decoupling": {
            "enable": dd,
            "sequence_type": "XX",
            "scheduling_method": "alap",
            "extra_slack_distribution": "middle",
            "skip_reset_qubits": False,
        },
        "twirling": {
            "enable_gates": gate_twirling,
            "enable_measure": measure_mitigation,
            "num_randomizations": randomizations if gate_twirling else "auto",
            "shots_per_randomization": shots // randomizations if gate_twirling else "auto",
        },
        "resilience": {
            "measure_mitigation": measure_mitigation,
            "zne_mitigation": name == "zne",
            "pec_mitigation": False,
        },
    }
    if measure_mitigation:
        options["resilience"]["measure_noise_learning"] = {
            "num_randomizations": randomizations,
            "shots_per_randomization": "auto",
        }
    if name == "zne":
        options["resilience"]["zne"] = {
            "amplifier": "gate_folding",
            "noise_factors": list(zne_factors),
            "extrapolator": ["exponential", "linear"],
            "extrapolated_noise_factors": [0],
        }
    return options


def combine_independent_estimates(parts: list[dict], *, offset: float = 0.0) -> dict:
    """Sum independent observable partitions and combine their returned errors."""
    if not parts:
        raise ValueError("At least one partition is required")
    if any("estimate" not in part or "standard_error" not in part for part in parts):
        raise ValueError("Every partition requires estimate and standard_error")
    estimate = sum(float(part["estimate"]) for part in parts) + float(offset)
    standard_error = sqrt(sum(float(part["standard_error"]) ** 2 for part in parts))
    return {
        "estimate": estimate,
        "standard_error": standard_error,
        "offset": float(offset),
        "partitions": len(parts),
        "billed_seconds": sum(float(part.get("billed_seconds", 0.0)) for part in parts),
    }
