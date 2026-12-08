"""Fixed-parameter treatment options and independent recombination."""

import pytest

from qc4c.diagnostics import combine_independent_estimates, runtime_treatment_options


def test_treatment_ladder_resolves_each_increment():
    raw = runtime_treatment_options("raw")
    dd = runtime_treatment_options("dd")
    twirl = runtime_treatment_options("twirl")
    trex = runtime_treatment_options("trex")
    zne = runtime_treatment_options("zne")
    assert not raw["dynamical_decoupling"]["enable"]
    assert dd["dynamical_decoupling"]["enable"]
    assert twirl["twirling"]["enable_gates"]
    assert trex["resilience"]["measure_mitigation"]
    assert zne["resilience"]["zne"]["noise_factors"] == [1, 3, 5]
    with pytest.raises(ValueError, match="divide"):
        runtime_treatment_options("twirl", shots=1000)


def test_independent_partition_errors_add_in_quadrature():
    result = combine_independent_estimates(
        [
            {"estimate": -1.0, "standard_error": 0.03, "billed_seconds": 4},
            {"estimate": -0.5, "standard_error": 0.04, "billed_seconds": 6},
        ],
        offset=0.2,
    )
    assert result["estimate"] == pytest.approx(-1.3)
    assert result["standard_error"] == pytest.approx(0.05)
    assert result["billed_seconds"] == 10
