import pytest

from ehlastic import predict
from ehlastic.model import CHUNK_SIZE, DEFAULT_THRESHOLD, score


def test_predict_returns_row_per_input_in_order():
    out = predict(["KLGGALQAK", "KLGGALQA", "KLGGALQAK"])
    assert [r[0] for r in out] == ["KLGGALQAK", "KLGGALQA", "KLGGALQAK"]
    assert out[0] == out[2]


def test_unscorable_peptides_get_none_not_a_number():
    (_, prob, call), = predict(["KLGGALQAX"])
    assert prob is None and call is None


def test_probabilities_are_in_range_and_full_precision():
    (_, prob, _), = predict(["KLGGALQAK"])
    assert 0.0 <= prob <= 1.0
    assert prob != round(prob, 4)


def test_threshold_is_strict_greater_than():
    (_, prob, _), = predict(["KLGGALQAK"])
    assert predict(["KLGGALQAK"], threshold=prob)[0][2] is False
    assert predict(["KLGGALQAK"], threshold=prob - 1e-12)[0][2] is True


def test_default_threshold_matches_the_paper():
    assert DEFAULT_THRESHOLD == 0.98


def test_empty_input():
    assert predict([]) == []


def test_normalizes_before_scoring():
    assert predict(["klggalqak\r"])[0] == predict(["KLGGALQAK"])[0]


def test_chunking_does_not_change_results():
    peptides = ["KLGGALQAK", "AAAAAAAAA", "KLGGALQAX"] * 7
    assert score(peptides, chunk_size=4) == score(peptides, chunk_size=CHUNK_SIZE)


def test_chunk_boundary():
    peptides = ["KLGGALQAK"] * (CHUNK_SIZE + 1)
    out = score(peptides)
    assert len(out) == CHUNK_SIZE + 1
    assert len(set(out)) == 1
