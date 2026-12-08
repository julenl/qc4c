import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from qc4c.adapters.qiskit.sampler_jobs import run_sampler_plan
from qc4c.io.sqd_samples import load_counts


def test_restart_and_retrieve_preserve_order(tmp_path, monkeypatch):
    runtime = pytest.importorskip("qiskit_ibm_runtime")
    from qiskit.primitives import BitArray

    data = b"frozen"
    (tmp_path / "isa").write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    request = dict(
        account="test",
        instance_name="Generic",
        isa_sha256=digest,
        layout=[0, 1],
        shots=3,
        options={"environment": {"job_tags": ["test-tag"]}},
    )
    dest = tmp_path / "block"
    dest.mkdir()
    (dest / "request.json").write_text(json.dumps(request))
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps([dict(request=request, isa="isa", sha256={"isa": digest}, destination="block")])
    )
    bits = BitArray.from_samples(["10", "01", "10"])
    pub = SimpleNamespace(data=SimpleNamespace(meas=bits), metadata={})

    class Result(list):
        metadata = {}

    job = SimpleNamespace(
        job_id=lambda: "old",
        result=lambda: Result([pub]),
        metrics=lambda: {},
        properties=lambda: None,
        status=lambda: "DONE",
    )

    def scoped_jobs(**kwargs):
        assert kwargs["instance"] == "second"
        return [job]

    service = SimpleNamespace(
        jobs=scoped_jobs,
        job=lambda job_id: job,
        instances=lambda: [
            {"name": "Default", "crn": "first"},
            {"name": "Generic", "crn": "second"},
        ],
    )
    monkeypatch.setattr(runtime, "QiskitRuntimeService", lambda **kwargs: service)
    assert run_sampler_plan(plan, "submit") == ["old"]
    assert run_sampler_plan(plan, "collect") == ["old"]
    assert load_counts(dest / "counts.json")[0] == {"10": 2, "01": 1}
    np.testing.assert_array_equal(np.load(dest / "ordered_uint8.npy"), bits.array)
    (tmp_path / "isa").write_bytes(b"changed")
    with pytest.raises(ValueError, match="mismatch"):
        run_sampler_plan(plan, "submit")
