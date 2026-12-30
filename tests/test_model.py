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


@pytest.mark.parametrize("size", [CHUNK_SIZE, CHUNK_SIZE + 1])
def test_chunk_boundary_matches_a_single_pass(size):
    # Distinct peptides, with unscorable rows on both sides of the split, so a
    # wrong index mapping cannot hide behind identical values.
    cycle = ["KLGGALQAK", "AAAAAAAAA", "VMAPRTLLL", "RFPPTPPLF"]
    peptides = [cycle[i % len(cycle)] for i in range(size)]
    for index in (0, CHUNK_SIZE - 1, CHUNK_SIZE % size, size - 1):
        peptides[index] = "KLGGALQAX"

    chunked = score(peptides)
    single_pass = score(peptides, chunk_size=size + 10)

    assert chunked == single_pass
    assert len(chunked) == size
    assert chunked.count(None) == len({0, CHUNK_SIZE - 1, CHUNK_SIZE % size, size - 1})
    assert len({p for p in chunked if p is not None}) == len(set(cycle))


def test_score_normalizes_so_a_lowercase_list_is_not_silently_na():
    assert score(["klggalqak"])[0] == score(["KLGGALQAK"])[0] is not None
