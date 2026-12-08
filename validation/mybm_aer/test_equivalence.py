"""Regression entry point for the external MyBM compatibility laboratory."""

import os
from pathlib import Path

import pytest

from validation.mybm_aer.compare import run

MYBM_ROOT = Path(os.environ["QC4C_MYBM_ROOT"]) if "QC4C_MYBM_ROOT" in os.environ else None

pytestmark = pytest.mark.compatibility


@pytest.mark.skipif(
    MYBM_ROOT is None or not (MYBM_ROOT / "myBM.py").is_file(),
    reason="Set QC4C_MYBM_ROOT to a MyBM checkout",
)
def test_noiseless_and_noisy_aer_workflows_are_equivalent(tmp_path):
    report = run(MYBM_ROOT, tmp_path)
    assert report["all_equivalent"]
    assert {case["mode"] for case in report["cases"]} == {"noiseless", "noisy"}
    for case in report["cases"]:
        assert all(case["checks"].values())
        assert case["results"]["absolute_difference"] < 1e-12
