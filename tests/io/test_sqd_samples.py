import pytest

from qc4c.io.sqd_samples import load_counts, save_counts


def test_counts_roundtrip(tmp_path):
    path = tmp_path / "samples.json"
    save_counts(path, {"0011": 12, "1100": 3}, {"backend": "local"})
    assert load_counts(path) == ({"0011": 12, "1100": 3}, {"backend": "local"})
    with pytest.raises(ValueError):
        save_counts(path, {"00": 1, "111": 2}, {})
