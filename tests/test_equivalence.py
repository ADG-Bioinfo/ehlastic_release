"""The CLI must keep reproducing the notebook's published predictions."""

import csv
import hashlib
from functools import reduce
from pathlib import Path

import numpy as np
import pytest

from ehlastic import predict
from ehlastic.encoding import encode
from ehlastic.model import load_coefficients

DATA = Path(__file__).parent / "data"
REPO = Path(__file__).resolve().parents[1]
JOBLIB = REPO / "data" / "EHLAstic_Coefs" / "ehlastic_final.joblib"
BLOSUM = (
    REPO / "data" / "ProteinAlignment-GapPenaltyTraceback-BLOSUM62Matrix" / "BLOSUM62.txt"
)

needs_released_data = pytest.mark.skipif(
    not JOBLIB.exists(), reason="data/ is not present in this checkout"
)


def peptides():
    return DATA.joinpath("jurkat_9mers.txt").read_text().split()


def test_golden_output_is_unchanged():
    with DATA.joinpath("jurkat_expected.csv").open() as handle:
        expected = list(csv.reader(handle))
    rows = [[s, f"{p:.4f}", str(c)] for s, p, c in predict(peptides())]
    assert rows == expected[1:]


def test_thirteen_binders_as_published():
    assert sum(c for _, _, c in predict(peptides())) == 13


@needs_released_data
def test_matches_scikit_learn():
    pytest.importorskip("sklearn")
    joblib = pytest.importorskip("joblib")

    coefficients = load_coefficients()
    features = encode(peptides(), coefficients.blosum, coefficients.residues)
    ensembles = joblib.load(JOBLIB)
    reference = np.maximum(
        *[
            reduce(lambda a, b: a + b, [e[k].predict_proba(features)[:, 1] for k in range(15)]) / 15
            for e in ensembles
        ]
    )
    ours = np.array([p for _, p, _ in predict(peptides())])
    assert np.abs(reference - ours).max() < 1e-12


@needs_released_data
def test_packaged_coefficients_came_from_the_released_joblib():
    expected = hashlib.sha256(JOBLIB.read_bytes()).hexdigest()
    assert load_coefficients().source_sha256 == expected


@needs_released_data
def test_packaged_blosum_matches_the_source_matrix():
    """The encoding half of the pipeline, which the sklearn test cannot see.

    test_matches_scikit_learn feeds one feature matrix to both paths, so a
    permuted residue order in the npz would pass it. BLOSUM62 files from other
    sources use a different residue order; a regenerated npz must not silently
    adopt one.
    """
    coefficients = load_coefficients()
    with BLOSUM.open(newline="") as handle:
        rows = list(csv.reader(handle))

    assert list(coefficients.residues) == rows[0][1:]
    expected = np.array([[float(v) for v in row[1:]] for row in rows[1:]], dtype=np.float64)
    assert np.array_equal(coefficients.blosum, expected)


@needs_released_data
def test_encoding_matches_the_notebook_idiom():
    """Reproduce the notebook's own embed_peptide on the released matrix."""
    pd = pytest.importorskip("pandas")

    factor_matrix = pd.read_csv(BLOSUM).set_index("amino.acid")
    expected = np.array(
        [np.concatenate([factor_matrix.loc[residue].to_numpy() for residue in peptide])
         for peptide in peptides()],
        dtype=np.float64,
    )
    coefficients = load_coefficients()
    assert np.array_equal(encode(peptides(), coefficients.blosum, coefficients.residues), expected)
