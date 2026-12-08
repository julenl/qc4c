"""Opt-in comparison with the author's canonical ErrorBudgetQC checkout."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

from qc4c.adapters.qiskit.error_budget_qst import (
    qst_revision_schedule,
    verify_qst_revision_run,
)

pytestmark = pytest.mark.compatibility


def test_qst_profile_matches_canonical_acquisition_source(monkeypatch):
    root_value = os.environ.get("QC4C_ERROR_BUDGET_QST_ROOT")
    if not root_value:
        pytest.skip("set QC4C_ERROR_BUDGET_QST_ROOT to the canonical checkout")
    yaml = pytest.importorskip("yaml")
    pytest.importorskip("jsonschema")
    root = Path(root_value).resolve()
    monkeypatch.chdir(root)
    sys.path[:0] = [str(root), str(root / "Revision"), str(root / "src")]
    specification = importlib.util.spec_from_file_location(
        "run_aachen_window", root / "Revision" / "run_aachen_window.py"
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    base = yaml.safe_load((root / "configs" / "study_plan.yaml").read_text())["options"]
    molecules = {name: module._molecular("eu-de", name) for name in module.MOLECULES}
    expected = module.make_jobs()
    observed = qst_revision_schedule(molecules, base)
    assert len(expected) == len(observed) == 17
    for old, new in zip(expected, observed, strict=True):
        kind, molecule, arm, estimate, options, pubs = old
        assert (kind, molecule, arm, estimate, options) == (
            new["kind"],
            new["molecule"],
            new["arm"],
            new["estimated_billed_seconds"],
            new["options"],
        )
        assert len(pubs) == len(new["pubs"])
        for (circuit, observable, metadata), pub in zip(pubs, new["pubs"], strict=True):
            assert circuit == pub["circuit"]
            assert metadata == pub["metadata"]
            if observable is None:
                assert pub["observable"] is None
            else:
                assert dict(observable.to_list()) == dict(pub["observable"].to_list())
    report = verify_qst_revision_run(
        root / "Results" / "qst-revision-window1-2026-11-30-eu",
        base_options=base,
    )
    assert report["billed_qpu_seconds"] == 391
    assert report["completed_jobs"] == 23
    assert len(report["recombined_partition_results"]) == 3
