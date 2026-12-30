import numpy as np
import pytest

from ehlastic.encoding import N_FEATURES, encode, is_scorable, normalize


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("KLGGALQAK", "KLGGALQAK"),
        ("klggalqak", "KLGGALQAK"),
        ("KLGGALQAK\r", "KLGGALQAK"),
        ("\ufeffKLGGALQAK", "KLGGALQAK"),
        ("  KLGGALQAK  ", "KLGGALQAK"),
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize(
    "peptide,scorable",
    [
        ("KLGGALQAK", True),
        ("KLGGALQA", False),
        ("KLGGALQAKK", False),
        ("KLGGALQAX", False),
        ("KLGGALQA*", False),
        ("", False),
    ],
)
def test_is_scorable(peptide, scorable):
    assert is_scorable(peptide) is scorable


def test_encode_shape_and_values(coefficients):
    row = encode(["KLGGALQAK"], coefficients.blosum, coefficients.residues)
    assert row.shape == (1, N_FEATURES)
    k = list(coefficients.residues).index("K")
    assert np.array_equal(row[0, :24], coefficients.blosum[k])


def test_encode_is_row_concatenation_in_peptide_order(coefficients):
    rows = encode(["KLGGALQAK", "AAAAAAAAA"], coefficients.blosum, coefficients.residues)
    assert rows.shape == (2, N_FEATURES)
    a = list(coefficients.residues).index("A")
    assert np.array_equal(rows[1], np.tile(coefficients.blosum[a], 9))
